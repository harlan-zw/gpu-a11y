"""Stage 3 (v3): Narrow 5-class semantic student (m2v-char-mlp-int8-v2) with 24 shared features, no leaky v_url.

Deterministic rules (src/rules.ts) own filenames, duplicates, and WCAG 2.5.3 Label in Name.
ML focuses strictly on the 4 semantic defect classes:
  0: ok
  1: generic-placeholder   (including non-English generic boilerplate & vague labels)
  2: redundant-with-context (paraphrased or reordered image alt duplicating adjacent caption)
  3: visual-not-functional  (interactive icon/photo describing pixels instead of action/destination)
  4: ai-slop-verbose        (bloated AI marketing prompt fluff vs concise factual descriptions)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import GroupKFold

CLASSES = [
    "ok",
    "generic-placeholder",
    "redundant-with-context",
    "visual-not-functional",
    "ai-slop-verbose",
]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

WORD_RE = re.compile(r"[a-z0-9\u00c0-\u024f\u3040-\u9fff]+")
FILE_EXT_RE = re.compile(r"\.(?:jpe?g|png|gif|bmp|svg|webp|tiff?|ico|avif|heic|pdf)\b", re.I)
CAMERA_RE = re.compile(r"^(?:img|dsc|dscn|dcim|photo|image|pic|screenshot|screen\s*shot|capture|pxl|mvimg)[_\-\s]?\d{2,}", re.I)
RAW_URL_RE = re.compile(r"^(?:https?://|www\.)\S+$", re.I)
SNAKE_RE = re.compile(r"^[a-z0-9]+(?:[_-][a-z0-9]+)+$")
CAMEL_CODE_RE = re.compile(r"^(?:[a-z]+[A-Z][A-Za-z0-9]*|[A-Z][a-z]+[A-Z][A-Za-z0-9]*(?:Icon|Img|Image|Logo|Banner|Btn|Button))$")
INTERNAL_UPPER_BRAND_RE = re.compile(r"\b[A-Z][a-z]+[A-Z][a-z]+\b")
GENERIC_WORDS = {
    "image", "img", "photo", "picture", "pic", "graphic", "banner", "hero",
    "logo", "icon", "thumbnail", "thumb", "placeholder", "untitled", "blank",
    "spacer", "null", "undefined", "none", "alt", "click here", "read more",
    "learn more", "more", "here", "go", "link", "details", "continue",
}
STOPWORDS = {"a", "an", "the", "of", "in", "on", "at", "to", "for", "and", "or", "with", "by", "is", "are"}


def fnv1a_32(s: str) -> int:
    h = 0x811C9DC5
    for ch in s:
        h ^= ord(ch)
        h = (h * 0x01000193) & 0xFFFFFFFF
    return h


def tokenize_words(text: str) -> list[str]:
    return WORD_RE.findall((text or "").lower())


def extract_char_hashes(text: str, buckets: int) -> list[int]:
    s = f"^{(text or '').strip().lower()}$"
    out: list[int] = []
    for n in (3, 4):
        if len(s) >= n:
            for i in range(len(s) - n + 1):
                out.append(fnv1a_32(s[i : i + n]) % buckets)
    return out


def char_trigrams(text: str) -> set[str]:
    s = re.sub(r"\s+", "", text)
    return {s[i : i + 3] for i in range(max(0, len(s) - 2))}


def extract_rule_features(row: dict) -> list[float]:
    """Exact 24 deterministic features matching src/features.ts."""
    role = row.get("role", "img")
    name = re.sub(r"\s+", " ", (row.get("accName") or "")).strip()
    lower = name.lower()
    ctx = row.get("context") or {}
    adj = re.sub(r"\s+", " ", (ctx.get("adjacentVisibleTextNoSelf") or "")).strip()
    adj_lower = adj.lower()
    url = re.sub(r"\s+", " ", (ctx.get("urlHint") or "")).strip()
    visible = re.sub(r"\s+", " ", (ctx.get("visibleLabel") or "")).strip().lower()

    is_download = bool(ctx.get("isDownload"))
    is_filename = (not is_download) and bool(FILE_EXT_RE.search(name) or CAMERA_RE.match(name) or RAW_URL_RE.match(name))
    is_code_id = bool(SNAKE_RE.match(name) or CAMEL_CODE_RE.match(name))
    is_generic = lower in GENERIC_WORDS
    is_exact_redundant_img = (role == "img") and len(adj_lower) >= 4 and len(lower) >= 4 and (lower == adj_lower or lower in adj_lower)
    is_label_mismatch = bool(visible and len(visible) >= 2 and visible not in lower)

    raw_words = name.split(" ") if name else []
    cap_words = sum(1 for w in raw_words if w and "A" <= w[0] <= "Z")
    is_title_case_multi = 1.0 if (2 <= len(raw_words) <= 5 and cap_words >= 2) else 0.0
    has_internal_upper_brand = 1.0 if (INTERNAL_UPPER_BRAND_RE.search(name) and not CAMEL_CODE_RE.match(name)) else 0.0

    name_toks = {t for t in tokenize_words(lower) if t not in STOPWORDS}
    adj_toks = {t for t in tokenize_words(adj_lower) if t not in STOPWORDS}
    inter = len(name_toks & adj_toks)
    union = len(name_toks | adj_toks)
    tok_jacc = inter / union if union > 0 else 0.0
    tok_cont = inter / len(name_toks) if name_toks else 0.0

    n_tri = char_trigrams(lower)
    a_tri = char_trigrams(adj_lower)
    tri_cont = len(n_tri & a_tri) / len(n_tri) if n_tri else 0.0

    word_ratio_long = min(len(raw_words) / 25.0, 2.0)

    return [
        float(role == "img"),
        float(role == "link"),
        float(role == "button"),
        float(role == "heading"),
        float(role == "input"),
        float(bool(ctx.get("interactive"))),
        float(is_download),
        float(math.log1p(max(1, int(ctx.get("duplicateCount", 1))))),
        float(bool(visible)),
        float(math.log1p(len(name))),
        float(math.log1p(len(raw_words))),
        float(math.log1p(len(adj))),
        float(math.log1p(len(url))),
        float(is_filename),
        float(is_code_id),
        float(is_generic),
        float(is_exact_redundant_img),
        float(is_label_mismatch),
        is_title_case_multi,
        has_internal_upper_brand,
        tok_jacc,
        tok_cont,
        tri_cont,
        word_ratio_long,
    ]


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_vocab(rows: list[dict], max_vocab: int) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for r in rows:
        counts.update(tokenize_words(r.get("accName", "")))
        ctx = r.get("context") or {}
        counts.update(tokenize_words(ctx.get("adjacentVisibleTextNoSelf", "")))
    vocab = {"<unk>": 0}
    for tok, _ in counts.most_common(max_vocab - 1):
        vocab[tok] = len(vocab)
    return vocab


def init_model2vec_matrix(vocab: dict[str, int], dim: int, model_name: str | None) -> np.ndarray:
    rng = np.random.default_rng(42)
    mat = (rng.standard_normal((len(vocab), dim)) * 0.08).astype(np.float32)
    if not model_name:
        return mat
    try:
        from model2vec.distill import distill

        print(f"Distilling Model2Vec static embeddings from {model_name} (pca_dims={dim})...")
        m2v = distill(model_name=model_name, pca_dims=dim)
        toks = list(vocab.keys())
        vecs = m2v.encode(toks)
        mat[: len(toks)] = vecs.astype(np.float32)
        print(f"Initialized {len(toks)} vocab vectors from Model2Vec.")
    except Exception as exc:
        print(f"[warn] Model2Vec unavailable ({exc}); falling back to learned embeddings.")
    return mat


class HybridModel2VecMLP(nn.Module):
    """v2: [v_name, v_adj, cos(v_name, v_adj), v_char, 24 features] -> 2-Layer MLP (5 semantic classes)."""

    def __init__(self, init_word_mat: np.ndarray, char_buckets: int = 2048, char_dim: int = 16, hidden_dim: int = 64):
        super().__init__()
        vocab_size, word_dim = init_word_mat.shape
        self.word_emb = nn.Embedding(vocab_size, word_dim)
        with torch.no_grad():
            self.word_emb.weight.copy_(torch.from_numpy(init_word_mat))
        self.char_buckets = char_buckets
        self.char_emb = nn.Embedding(char_buckets, char_dim)
        nn.init.normal_(self.char_emb.weight, std=0.05)

        in_dim = word_dim * 2 + 1 + char_dim + 24
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.drop = nn.Dropout(0.15)
        self.fc2 = nn.Linear(hidden_dim, len(CLASSES))

    def _bag_pool(self, lists: list[list[int]], emb: nn.Embedding, normalize: bool) -> torch.Tensor:
        device = emb.weight.device
        flat: list[int] = []
        offsets: list[int] = []
        non_empty = []
        for ids in lists:
            offsets.append(len(flat))
            if ids:
                flat.extend(ids)
                non_empty.append(1.0)
            else:
                flat.append(0)
                non_empty.append(0.0)
        idx_t = torch.tensor(flat, dtype=torch.long, device=device)
        off_t = torch.tensor(offsets, dtype=torch.long, device=device)
        mask_t = torch.tensor(non_empty, dtype=torch.float32, device=device).unsqueeze(1)
        pooled = F.embedding_bag(idx_t, emb.weight, off_t, mode="mean") * mask_t
        if normalize:
            norms = torch.linalg.norm(pooled, dim=1, keepdim=True)
            pooled = torch.where(norms > 1e-8, pooled / norms.clamp(min=1e-8), pooled)
        return pooled

    def forward(self, batch_toks: list[tuple[list[int], list[int], list[int], list[float]]]) -> torch.Tensor:
        device = self.word_emb.weight.device
        v_name = self._bag_pool([t[0] for t in batch_toks], self.word_emb, normalize=True)
        v_adj = self._bag_pool([t[1] for t in batch_toks], self.word_emb, normalize=True)
        cos_adj = (v_name * v_adj).sum(dim=1, keepdim=True)
        v_char = self._bag_pool([t[2] for t in batch_toks], self.char_emb, normalize=False)
        r_mat = torch.tensor([t[3] for t in batch_toks], dtype=torch.float32, device=device)
        xs = torch.cat([v_name, v_adj, cos_adj, v_char, r_mat], dim=1)
        h = self.drop(F.relu(self.fc1(xs)))
        return self.fc2(h)


def prep_samples(rows: list[dict], vocab: dict[str, int], char_buckets: int) -> list[tuple[list[int], list[int], list[int], list[float]]]:
    out = []
    for r in rows:
        ctx = r.get("context") or {}
        w_name = [vocab.get(t, 0) for t in tokenize_words(r.get("accName", ""))]
        w_adj = [vocab.get(t, 0) for t in tokenize_words(ctx.get("adjacentVisibleTextNoSelf", ""))]
        c_hashes = extract_char_hashes(r.get("accName", ""), char_buckets)
        r_feats = extract_rule_features(r)
        out.append((w_name, w_adj, c_hashes, r_feats))
    return out


def map_to_semantic_class(cls_name: str) -> str:
    if cls_name in CLASS_TO_IDX:
        return cls_name
    # Non-semantic classes (filename-or-code, ambiguous-in-context) are handled by deterministic rules;
    # fold any residual ambiguous/generic into ok or generic-placeholder cleanly.
    if cls_name == "ambiguous-in-context":
        return "generic-placeholder"
    return "ok"


def extract_targets(rows: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    hard = np.zeros(len(rows), dtype=np.int64)
    soft = np.zeros((len(rows), len(CLASSES)), dtype=np.float32)
    for i, r in enumerate(rows):
        if "teacher_probs" in r:
            p = [0.0] * len(CLASSES)
            for k, v in r["teacher_probs"].items():
                mapped = map_to_semantic_class(k)
                p[CLASS_TO_IDX[mapped]] += float(v)
            s = sum(p) or 1.0
            soft[i] = [v / s for v in p]
            hard[i] = int(np.argmax(soft[i]))
        else:
            raw_cls = r.get("expectedDefect", "ok") if r.get("expectedFail") else "ok"
            mapped = map_to_semantic_class(raw_cls)
            idx = CLASS_TO_IDX[mapped]
            hard[i] = idx
            soft[i, idx] = 1.0
    return hard, soft


def asymmetric_distill_loss(
    logits: torch.Tensor,
    hard_y: torch.Tensor,
    soft_p: torch.Tensor,
    fp_penalty: float = 5.0,
    alpha: float = 0.4,
) -> torch.Tensor:
    log_probs = F.log_softmax(logits, dim=-1)
    kl = F.kl_div(log_probs, soft_p, reduction="batchmean")
    ce = F.cross_entropy(logits, hard_y, reduction="none")
    probs = F.softmax(logits, dim=-1)
    is_ok = (hard_y == 0).float()
    p_fail = 1.0 - probs[:, 0]
    fp_term = (is_ok * (p_fail ** 2)).mean() * fp_penalty
    return alpha * kl + (1.0 - alpha) * ce.mean() + fp_term


def fit_temperature(val_logits: np.ndarray, val_hard: np.ndarray) -> tuple[float, float]:
    best_t, best_nll = 1.0, float("inf")
    t_logits = torch.tensor(val_logits, dtype=torch.float32)
    t_y = torch.tensor(val_hard, dtype=torch.long)
    for t in np.linspace(0.5, 3.0, 26):
        nll = float(F.cross_entropy(t_logits / float(t), t_y).item())
        if nll < best_nll:
            best_nll, best_t = nll, float(t)

    probs = F.softmax(t_logits / best_t, dim=-1).numpy()
    p_fail = 1.0 - probs[:, 0]
    is_neg = val_hard == 0
    best_thresh = 0.92
    for th in np.linspace(0.50, 0.98, 49):
        fpr = float((p_fail[is_neg] >= th).mean()) if is_neg.any() else 0.0
        if fpr <= 0.015:
            best_thresh = float(th)
            break
    return best_t, best_thresh


def quantize_rowwise_int8(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    max_abs = np.max(np.abs(arr), axis=1).astype(np.float32)
    scales = np.where(max_abs > 1e-8, max_abs / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.round(arr / scales[:, None]), -127, 127).astype(np.int8)
    return q, scales


def dequantize_rowwise_int8(q: np.ndarray, scales: np.ndarray) -> np.ndarray:
    return q.astype(np.float32) * scales[:, None]


def export_m2v_mlp_int8(
    model: HybridModel2VecMLP,
    vocab: dict[str, int],
    temperature: float,
    fail_threshold: float,
    parity_rows: list[dict],
    out_dir: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    word_w = model.word_emb.weight.detach().cpu().numpy().astype(np.float32)
    char_w = model.char_emb.weight.detach().cpu().numpy().astype(np.float32)
    fc1_w = model.fc1.weight.detach().cpu().numpy().astype(np.float32)
    fc1_b = model.fc1.bias.detach().cpu().numpy().astype(np.float32)
    fc2_w = model.fc2.weight.detach().cpu().numpy().astype(np.float32)
    fc2_b = model.fc2.bias.detach().cpu().numpy().astype(np.float32)

    q_word, s_word = quantize_rowwise_int8(word_w)
    q_char, s_char = quantize_rowwise_int8(char_w)
    q_fc1, s_fc1 = quantize_rowwise_int8(fc1_w)
    q_fc2, s_fc2 = quantize_rowwise_int8(fc2_w)

    buf = bytearray()
    for arr in (s_word, q_word, s_char, q_char, s_fc1, q_fc1, fc1_b, s_fc2, q_fc2, fc2_b):
        buf.extend(arr.astype(arr.dtype.newbyteorder("<")).tobytes())

    bin_path = out_dir / "model2vec_mlp_int8.bin"
    bin_path.write_bytes(bytes(buf))
    sha256 = hashlib.sha256(buf).hexdigest()

    with torch.no_grad():
        model.word_emb.weight.copy_(torch.from_numpy(dequantize_rowwise_int8(q_word, s_word)))
        model.char_emb.weight.copy_(torch.from_numpy(dequantize_rowwise_int8(q_char, s_char)))
        model.fc1.weight.copy_(torch.from_numpy(dequantize_rowwise_int8(q_fc1, s_fc1)))
        model.fc2.weight.copy_(torch.from_numpy(dequantize_rowwise_int8(q_fc2, s_fc2)))

    model.eval()
    parity_toks = prep_samples(parity_rows, vocab, model.char_buckets)
    with torch.no_grad():
        logits = model(parity_toks).cpu().numpy()
        probs = F.softmax(torch.tensor(logits) / temperature, dim=-1).numpy()

    fixtures = []
    for row, lg, pr in zip(parity_rows, logits, probs):
        fixtures.append({
            "sample": row,
            "logits": [round(float(x), 6) for x in lg],
            "probs": [round(float(x), 6) for x in pr],
            "failProb": round(float(1.0 - pr[0]), 6),
        })

    meta = {
        "format": "m2v-char-mlp-int8-v2",
        "sha256": sha256,
        "classes": CLASSES,
        "vocabSize": int(word_w.shape[0]),
        "wordDim": int(word_w.shape[1]),
        "charBuckets": int(char_w.shape[0]),
        "charDim": int(char_w.shape[1]),
        "hiddenDim": int(fc1_w.shape[0]),
        "numRuleFeatures": 24,
        "temperature": round(temperature, 4),
        "failThreshold": round(fail_threshold, 4),
        "reviewThreshold": 0.65,
        "vocab": vocab,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    (out_dir / "parity_fixture.json").write_text(json.dumps(fixtures, indent=2), encoding="utf-8")
    print(f"Exported int8 v2 weights ({len(buf)/1024:.1f} KB raw, sha256={sha256[:12]}...) + {len(fixtures)} parity fixtures to {out_dir}")


def train_and_eval_torch_model(
    name: str,
    make_model,
    rows: list[dict],
    toks: list,
    hard: np.ndarray,
    soft: np.ndarray,
    epochs: int,
    fp_penalty: float,
    device: torch.device,
) -> tuple[nn.Module, float, float]:
    groups = np.array([r["site"] for r in rows])
    n_splits = min(5, len(set(groups)))
    gkf = GroupKFold(n_splits=n_splits)
    oof_logits = np.zeros((len(rows), len(CLASSES)), dtype=np.float32)

    for tr_idx, va_idx in gkf.split(rows, hard, groups):
        model = make_model().to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=2e-2)
        tr_list = [toks[i] for i in tr_idx]
        va_list = [toks[i] for i in va_idx]
        tr_hard = torch.tensor(hard[tr_idx], dtype=torch.long, device=device)
        tr_soft = torch.tensor(soft[tr_idx], dtype=torch.float32, device=device)

        model.train()
        batch_size = 64
        for _ in range(epochs):
            perm = np.random.permutation(len(tr_idx))
            for start in range(0, len(perm), batch_size):
                bi = perm[start : start + batch_size]
                opt.zero_grad()
                logits = model([tr_list[k] for k in bi])
                loss = asymmetric_distill_loss(logits, tr_hard[bi], tr_soft[bi], fp_penalty=fp_penalty)
                loss.backward()
                opt.step()

        model.eval()
        with torch.no_grad():
            oof_logits[va_idx] = model(va_list).cpu().numpy()

    temp, fail_th = fit_temperature(oof_logits, hard)
    probs = F.softmax(torch.tensor(oof_logits) / temp, dim=-1).numpy()
    p_fail = 1.0 - probs[:, 0]
    y_bin = (hard > 0).astype(np.int32)
    pred_bin = (p_fail >= fail_th).astype(np.int32)
    pred_cls = np.where(pred_bin == 1, 1 + np.argmax(probs[:, 1:], axis=1), 0)

    fp = int(((pred_bin == 1) & (y_bin == 0)).sum())
    tn = int(((pred_bin == 0) & (y_bin == 0)).sum())
    fpr = fp / max(fp + tn, 1)
    print(
        f"[{name}] ({n_splits}-fold --group site, T={temp:.2f}, fail>={fail_th:.2f}): "
        f"P={precision_score(y_bin, pred_bin, zero_division=0)*100:.1f}%  "
        f"R={recall_score(y_bin, pred_bin, zero_division=0)*100:.1f}%  "
        f"BinF1={f1_score(y_bin, pred_bin, zero_division=0)*100:.1f}%  "
        f"MacroF1={f1_score(hard, pred_cls, average='macro', zero_division=0)*100:.1f}%  "
        f"FPR={fpr*100:.1f}%"
    )

    final_model = make_model().to(device)
    opt = torch.optim.AdamW(final_model.parameters(), lr=3e-3, weight_decay=2e-2)
    all_hard = torch.tensor(hard, dtype=torch.long, device=device)
    all_soft = torch.tensor(soft, dtype=torch.float32, device=device)
    final_model.train()
    for _ in range(epochs):
        perm = np.random.permutation(len(rows))
        for start in range(0, len(perm), 64):
            bi = perm[start : start + 64]
            opt.zero_grad()
            logits = final_model([toks[k] for k in bi])
            loss = asymmetric_distill_loss(logits, all_hard[bi], all_soft[bi], fp_penalty=fp_penalty)
            loss.backward()
            opt.step()
    return final_model, temp, fail_th


def eval_torch_model_on_suite(
    name: str,
    model: nn.Module,
    temp: float,
    fail_th: float,
    eval_rows: list[dict],
    eval_toks: list,
    device: torch.device,
) -> None:
    model.eval()
    eval_hard, _ = extract_targets(eval_rows)
    logits_list = []
    with torch.no_grad():
        for start in range(0, len(eval_toks), 128):
            logits_list.append(model(eval_toks[start : start + 128]).cpu().numpy())
    logits = np.concatenate(logits_list, axis=0)
    probs = F.softmax(torch.tensor(logits) / temp, dim=-1).numpy()
    p_fail = 1.0 - probs[:, 0]
    for suite in ("w3c-act", "accessguru", "mozilla-alt", "brand-and-context-traps", "ALL"):
        idx = [i for i, r in enumerate(eval_rows) if suite == "ALL" or r.get("suite") == suite]
        if not idx:
            continue
        sub_h = eval_hard[idx]
        sub_p = probs[idx]
        sub_pf = p_fail[idx]
        y_bin = (sub_h > 0).astype(np.int32)
        pred_bin = (sub_pf >= fail_th).astype(np.int32)
        pred_cls = np.where(pred_bin == 1, 1 + np.argmax(sub_p[:, 1:], axis=1), 0)
        fp = int(((pred_bin == 1) & (y_bin == 0)).sum())
        tn = int(((pred_bin == 0) & (y_bin == 0)).sum())
        print(
            f"  -> EVAL [{name} | {suite:23s}] N={len(idx):3d} "
            f"P={precision_score(y_bin, pred_bin, zero_division=0)*100:5.1f}%  "
            f"R={recall_score(y_bin, pred_bin, zero_division=0)*100:5.1f}%  "
            f"BinF1={f1_score(y_bin, pred_bin, zero_division=0)*100:5.1f}%  "
            f"MacroF1={f1_score(sub_h, pred_cls, average='macro', zero_division=0)*100:5.1f}%  "
            f"FPR={fp/max(fp+tn,1)*100:5.1f}%"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/eval_all.jsonl"))
    parser.add_argument("--eval-data", type=Path, default=None)
    parser.add_argument("--out-weights", type=Path, default=Path("weights"))
    parser.add_argument("--m2v-teacher", type=str, default="BAAI/bge-base-en-v1.5")
    parser.add_argument("--max-vocab", type=int, default=8192)
    parser.add_argument("--word-dim", type=int, default=64)
    parser.add_argument("--char-buckets", type=int, default=2048)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--fp-penalty", type=float, default=5.0)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Stage 3 v3 (5-class semantic) on device={device} (smoke={args.smoke})")

    rows = load_jsonl(args.data)
    hard, soft = extract_targets(rows)
    max_vocab = 1024 if args.smoke else args.max_vocab
    char_buckets = 512 if args.smoke else args.char_buckets
    epochs = 6 if args.smoke else args.epochs
    m2v_teacher = None if args.smoke else args.m2v_teacher

    vocab = build_vocab(rows, max_vocab=max_vocab)
    toks = prep_samples(rows, vocab, char_buckets=char_buckets)
    eval_rows = load_jsonl(args.eval_data) if args.eval_data and args.eval_data.exists() else None
    eval_toks = prep_samples(eval_rows, vocab, char_buckets=char_buckets) if eval_rows else None

    init_mat = init_model2vec_matrix(vocab, args.word_dim, m2v_teacher)
    m2v_model, temp, fail_th = train_and_eval_torch_model(
        "v3 Semantic Model2Vec+Char+24Feats+MLP",
        lambda: HybridModel2VecMLP(init_mat, char_buckets=char_buckets, char_dim=16, hidden_dim=64),
        rows,
        toks,
        hard,
        soft,
        epochs=epochs,
        fp_penalty=args.fp_penalty,
        device=device,
    )
    if eval_rows and eval_toks:
        eval_torch_model_on_suite("v3 Semantic", m2v_model, temp, fail_th, eval_rows, eval_toks, device)
    export_m2v_mlp_int8(m2v_model, vocab, temp, fail_th, (eval_rows or rows)[:12], args.out_weights)


if __name__ == "__main__":
    main()
