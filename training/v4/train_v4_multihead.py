"""Stage 3 v4 (Frontier, GPU-vectorized): Multi-Head FiLM + Hadamard/AbsDiff + 2-Block Pre-RMSNorm ResMLP + Int8 QAT + Conformal Calibration.

Format: `m2v-film-resmlp-int8-v4`
All token/char tensors are pre-padded once on GPU for zero Python-loop overhead (~30s total for 2-backbone ablation on A100/L4).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import GroupKFold

from features_v4 import (
    HEAD_CLASSES,
    HEAD_ORDER,
    NUM_RULE_FEATURES,
    extract_char_hashes,
    extract_v4_features,
    get_primary_secondary,
    tokenize_words,
)

TRUNK_DIM = 192
HEAD_HIDDEN = 48
RMS_EPS = 1e-6
MAX_WORD_LEN = 48
MAX_CHAR_LEN = 128


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_shared_vocab(all_head_rows: dict[str, list[dict]], max_vocab: int) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for rows in all_head_rows.values():
        for r in rows:
            pt, st = get_primary_secondary(r)
            counts.update(tokenize_words(pt))
            counts.update(tokenize_words(st))
    vocab = {"<unk>": 0}
    for tok, _ in counts.most_common(max_vocab - 1):
        vocab[tok] = len(vocab)
    return vocab


def pca_reduce(vecs: np.ndarray, dim: int) -> np.ndarray:
    x = vecs.astype(np.float32)
    if x.shape[1] == dim:
        return x
    xc = x - x.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(xc, full_matrices=False)
    proj = xc @ vt[:dim].T
    norms = np.linalg.norm(proj, axis=1, keepdims=True)
    return np.where(norms > 1e-8, proj / np.maximum(norms, 1e-8), proj).astype(np.float32)


def init_static_matrix(vocab: dict[str, int], dim: int, source: str) -> np.ndarray:
    rng = np.random.default_rng(42)
    mat = (rng.standard_normal((len(vocab), dim)) * 0.08).astype(np.float32)
    if source == "random":
        return mat
    toks = list(vocab.keys())
    try:
        if source.startswith("pretrained:"):
            from model2vec import StaticModel

            repo = source.split(":", 1)[1]
            print(f"Loading pretrained Model2Vec {repo} -> {dim}d PCA...", flush=True)
            m = StaticModel.from_pretrained(repo)
            vecs = m.encode(toks)
            mat[: len(toks)] = pca_reduce(vecs, dim)
            print(f"Initialized {len(toks)} vectors from {repo}.", flush=True)
        else:
            from model2vec.distill import distill

            print(f"Distilling Model2Vec static embeddings from {source} (pca_dims={dim})...", flush=True)
            m2v = distill(model_name=source, pca_dims=dim)
            vecs = m2v.encode(toks)
            mat[: len(toks)] = vecs.astype(np.float32)
            print(f"Initialized {len(toks)} vectors from {source}.", flush=True)
    except Exception as exc:
        print(f"[warn] Static init '{source}' unavailable ({exc}); using random init.", flush=True)
    return mat


class HeadTensorBatch:
    """Pre-padded contiguous tensors on target device for zero-overhead GPU batching."""

    def __init__(self, w1: torch.Tensor, m1: torch.Tensor, w2: torch.Tensor, m2: torch.Tensor, ch: torch.Tensor, mc: torch.Tensor, rf: torch.Tensor):
        self.w1 = w1
        self.m1 = m1
        self.w2 = w2
        self.m2 = m2
        self.ch = ch
        self.mc = mc
        self.rf = rf

    def __len__(self) -> int:
        return self.w1.shape[0]

    def index(self, idx: torch.Tensor) -> HeadTensorBatch:
        return HeadTensorBatch(
            self.w1[idx], self.m1[idx], self.w2[idx], self.m2[idx], self.ch[idx], self.mc[idx], self.rf[idx]
        )


def pack_padded(lists: list[list[int]], max_len: int) -> tuple[np.ndarray, np.ndarray]:
    n = len(lists)
    ids = np.zeros((n, max_len), dtype=np.int64)
    mask = np.zeros((n, max_len), dtype=np.float32)
    for i, seq in enumerate(lists):
        k = min(len(seq), max_len)
        if k > 0:
            ids[i, :k] = seq[:k]
            mask[i, :k] = 1.0
    return ids, mask


def build_head_tensors(rows: list[dict], vocab: dict[str, int], char_buckets: int, device: torch.device) -> HeadTensorBatch:
    w1_l, w2_l, ch_l, rf_l = [], [], [], []
    for r in rows:
        pt, st = get_primary_secondary(r)
        w1_l.append([vocab.get(t, 0) for t in tokenize_words(pt)])
        w2_l.append([vocab.get(t, 0) for t in tokenize_words(st)])
        ch_l.append(extract_char_hashes(pt, char_buckets))
        rf_l.append(extract_v4_features(r))

    w1_i, w1_m = pack_padded(w1_l, MAX_WORD_LEN)
    w2_i, w2_m = pack_padded(w2_l, MAX_WORD_LEN)
    ch_i, ch_m = pack_padded(ch_l, MAX_CHAR_LEN)
    rf_arr = np.asarray(rf_l, dtype=np.float32) if rf_l else np.zeros((0, NUM_RULE_FEATURES), dtype=np.float32)
    return HeadTensorBatch(
        torch.from_numpy(w1_i).to(device),
        torch.from_numpy(w1_m).to(device),
        torch.from_numpy(w2_i).to(device),
        torch.from_numpy(w2_m).to(device),
        torch.from_numpy(ch_i).to(device),
        torch.from_numpy(ch_m).to(device),
        torch.from_numpy(rf_arr).to(device),
    )


def extract_targets(head: str, rows: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    classes = HEAD_CLASSES[head]
    c2i = {c: i for i, c in enumerate(classes)}
    hard = np.zeros(len(rows), dtype=np.int64)
    soft = np.zeros((len(rows), len(classes)), dtype=np.float32)
    for i, r in enumerate(rows):
        if "teacher_probs" in r:
            p = [0.0] * len(classes)
            for k, v in r["teacher_probs"].items():
                if k in c2i:
                    p[c2i[k]] += float(v)
            s = sum(p) or 1.0
            soft[i] = [v / s for v in p]
            hard[i] = int(np.argmax(soft[i]))
        else:
            raw = r.get("expectedDefect", "ok") if r.get("expectedFail") else "ok"
            idx = c2i.get(raw, 0)
            hard[i] = idx
            soft[i, idx] = 1.0
    return hard, soft


def fake_quant_rowwise_int8(w: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        max_abs = w.abs().amax(dim=1, keepdim=True)
        scales = torch.where(max_abs > 1e-8, max_abs / 127.0, torch.ones_like(max_abs))
        q = torch.clamp(torch.round(w / scales), -127.0, 127.0)
        dq = q * scales
    return w + (dq - w).detach()


class QATLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, x: torch.Tensor, qat: bool = False) -> torch.Tensor:
        w = fake_quant_rowwise_int8(self.weight) if qat else self.weight
        return F.linear(x, w, self.bias)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = RMS_EPS):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x / rms) * self.weight


class MultiHeadFiLMResMLP(nn.Module):
    """Shared Model2Vec (96d) + Char (16d) -> Hadamard/AbsDiff -> 2-Block FiLM Pre-RMSNorm ResMLP -> 4 heads."""

    def __init__(self, init_word_mat: np.ndarray, char_buckets: int = 2048, char_dim: int = 16):
        super().__init__()
        vocab_size, word_dim = init_word_mat.shape
        self.word_emb = nn.Embedding(vocab_size, word_dim)
        with torch.no_grad():
            self.word_emb.weight.copy_(torch.from_numpy(init_word_mat))
        self.char_buckets = char_buckets
        self.char_emb = nn.Embedding(char_buckets, char_dim)
        nn.init.normal_(self.char_emb.weight, std=0.05)

        self.text_proj = QATLinear(word_dim * 4 + 1 + char_dim, TRUNK_DIM)
        self.film_proj = QATLinear(NUM_RULE_FEATURES, TRUNK_DIM * 2)
        self.norm1 = RMSNorm(TRUNK_DIM)
        self.norm2 = RMSNorm(TRUNK_DIM)
        self.res_fc = QATLinear(TRUNK_DIM, TRUNK_DIM)
        self.drop = nn.Dropout(0.15)

        self.head_fc1 = nn.ModuleDict({h: QATLinear(TRUNK_DIM, HEAD_HIDDEN) for h in HEAD_ORDER})
        self.head_fc2 = nn.ModuleDict({h: QATLinear(HEAD_HIDDEN, len(HEAD_CLASSES[h])) for h in HEAD_ORDER})

    def _masked_pool(self, ids: torch.Tensor, mask: torch.Tensor, weight: torch.Tensor, normalize: bool) -> torch.Tensor:
        emb = F.embedding(ids, weight) * mask.unsqueeze(-1)
        counts = mask.sum(dim=1, keepdim=True)
        pooled = emb.sum(dim=1) / counts.clamp(min=1.0)
        pooled = pooled * (counts > 0).float()
        if normalize:
            norms = torch.linalg.norm(pooled, dim=1, keepdim=True)
            pooled = torch.where(norms > 1e-8, pooled / norms.clamp(min=1e-8), pooled)
        return pooled

    def forward_head(self, head: str, batch: HeadTensorBatch, qat: bool = False) -> torch.Tensor:
        w_word = fake_quant_rowwise_int8(self.word_emb.weight) if qat else self.word_emb.weight
        w_char = fake_quant_rowwise_int8(self.char_emb.weight) if qat else self.char_emb.weight

        v1 = self._masked_pool(batch.w1, batch.m1, w_word, normalize=True)
        v2 = self._masked_pool(batch.w2, batch.m2, w_word, normalize=True)
        hadamard = v1 * v2
        abs_diff = (v1 - v2).abs()
        cos = hadamard.sum(dim=1, keepdim=True)
        vc = self._masked_pool(batch.ch, batch.mc, w_char, normalize=False)

        text_vec = torch.cat([v1, v2, hadamard, abs_diff, cos, vc], dim=1)
        h0 = self.text_proj(text_vec, qat=qat)
        film = self.film_proj(batch.rf, qat=qat)
        gamma, beta = film.chunk(2, dim=-1)
        h1 = h0 + self.drop(F.silu(self.norm1(h0) * (1.0 + gamma) + beta))
        trunk = h1 + self.drop(F.silu(self.res_fc(self.norm2(h1), qat=qat)))

        h_head = self.drop(F.silu(self.head_fc1[head](trunk, qat=qat)))
        return self.head_fc2[head](h_head, qat=qat)


def build_pair_tensors(rows: list[dict], hard: np.ndarray, device: torch.device) -> tuple[torch.Tensor, torch.Tensor] | None:
    buckets: dict[str, dict[str, int]] = {}
    for i, r in enumerate(rows):
        pid = r.get("pair_id")
        if not pid:
            continue
        b = buckets.setdefault(pid, {})
        if hard[i] > 0:
            b["fail"] = i
        else:
            b["pass"] = i
    pairs = [(b["fail"], b["pass"]) for b in buckets.values() if "fail" in b and "pass" in b]
    if not pairs:
        return None
    f_idx = torch.tensor([p[0] for p in pairs], dtype=torch.long, device=device)
    p_idx = torch.tensor([p[1] for p in pairs], dtype=torch.long, device=device)
    return f_idx, p_idx


def asymmetric_kd_loss(logits: torch.Tensor, hard_y: torch.Tensor, soft_p: torch.Tensor, fp_penalty: float = 5.5) -> torch.Tensor:
    T = 2.0
    log_p_t = F.log_softmax(logits / T, dim=-1)
    soft_t = F.softmax(torch.log(soft_p.clamp(min=1e-6)) / T, dim=-1)
    kl = F.kl_div(log_p_t, soft_t, reduction="batchmean") * (T * T)
    ce = F.cross_entropy(logits, hard_y, reduction="none")
    probs = F.softmax(logits, dim=-1)
    is_ok = (hard_y == 0).float()
    p_fail = 1.0 - probs[:, 0]
    fp_term = (is_ok * (p_fail ** 2)).mean() * fp_penalty
    return 0.45 * kl + 0.55 * ce.mean() + fp_term


def pairwise_margin_loss(fail_logits: torch.Tensor, pass_logits: torch.Tensor, margin: float = 2.0) -> torch.Tensor:
    m_fail = fail_logits[:, 1:].amax(dim=-1) - fail_logits[:, 0]
    m_pass = pass_logits[:, 1:].amax(dim=-1) - pass_logits[:, 0]
    return F.relu(margin - (m_fail - m_pass)).mean()


def prune_noisy_real_labels(rows: list[dict], oof_logits: np.ndarray, hard: np.ndarray) -> list[int]:
    probs = F.softmax(torch.tensor(oof_logits, dtype=torch.float32), dim=-1).numpy()
    keep: list[int] = []
    dropped = 0
    for i, r in enumerate(rows):
        if r.get("source") == "contrastive":
            keep.append(i)
            continue
        y = int(hard[i])
        self_conf = float(probs[i, y])
        max_other = float(np.max(np.delete(probs[i], y)))
        if self_conf < 0.15 and max_other > 0.85:
            dropped += 1
            continue
        keep.append(i)
    if dropped:
        print(f"  [cleanlab-filter] Purged {dropped} high-confidence noisy real-DOM labels.", flush=True)
    return keep


def mondrian_conformal_calibrate(
    val_logits: np.ndarray,
    val_hard: np.ndarray,
    is_real_mask: np.ndarray,
    alpha_fp: float = 0.01,
    alpha_fn: float = 0.05,
) -> tuple[float, float, float, float]:
    t_logits = torch.tensor(val_logits, dtype=torch.float32)
    t_y = torch.tensor(val_hard, dtype=torch.long)
    best_t, best_nll = 1.0, float("inf")
    for t in np.linspace(0.5, 3.0, 26):
        nll = float(F.cross_entropy(t_logits / float(t), t_y).item())
        if nll < best_nll:
            best_nll, best_t = nll, float(t)

    probs = F.softmax(t_logits / best_t, dim=-1).numpy()
    p_fail = 1.0 - probs[:, 0]

    real_negs = p_fail[(val_hard == 0) & is_real_mask]
    all_negs = p_fail[val_hard == 0]
    cal_negs = real_negs if len(real_negs) >= 50 else all_negs
    cal_pos = p_fail[val_hard > 0]

    if len(cal_negs) > 0:
        n0 = len(cal_negs)
        q_level = min(1.0, math.ceil((n0 + 1) * (1.0 - alpha_fp)) / n0)
        tau_fail = float(np.quantile(cal_negs, q_level, method="higher"))
    else:
        tau_fail = 0.90
    tau_fail = round(float(np.clip(tau_fail, 0.80, 0.96)), 4)

    if len(cal_pos) > 0:
        n1 = len(cal_pos)
        q_level = min(1.0, math.ceil((n1 + 1) * (1.0 - alpha_fn)) / n1)
        tau_pass = 1.0 - float(np.quantile(1.0 - cal_pos, q_level, method="higher"))
    else:
        tau_pass = 0.55
    tau_pass = round(float(np.clip(min(tau_pass, tau_fail - 0.10), 0.45, 0.78)), 4)

    y_bin = (val_hard > 0).astype(np.float32)
    ece = 0.0
    for b in range(15):
        lo, hi = b / 15.0, (b + 1) / 15.0
        mask = (p_fail >= lo) & (p_fail < hi if b < 14 else p_fail <= hi)
        if mask.any():
            ece += float(mask.mean()) * abs(float(p_fail[mask].mean()) - float(y_bin[mask].mean()))

    return round(best_t, 4), tau_fail, tau_pass, round(ece, 4)


def train_joint(
    model: MultiHeadFiLMResMLP,
    train_batches: dict[str, HeadTensorBatch],
    train_hard: dict[str, torch.Tensor],
    train_soft: dict[str, torch.Tensor],
    pair_tensors: dict[str, tuple[torch.Tensor, torch.Tensor] | None],
    epochs: int,
    fp_penalty: float,
    device: torch.device,
) -> None:
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=2e-2)
    batch_size = 256
    pair_batch = 32
    qat_start = max(1, int(epochs * 0.70))

    model.train()
    for ep in range(epochs):
        use_qat = ep >= qat_start
        if ep == qat_start:
            for g in opt.param_groups:
                g["lr"] = 1e-3
        perms = {h: torch.randperm(len(train_batches[h]), device=device) for h in HEAD_ORDER}
        max_steps = max(max(1, math.ceil(len(perms[h]) / batch_size)) for h in HEAD_ORDER)
        for step in range(max_steps):
            opt.zero_grad()
            total_loss = torch.tensor(0.0, device=device)
            active = 0
            for h in HEAD_ORDER:
                n = len(perms[h])
                if n == 0:
                    continue
                start = (step * batch_size) % n
                bi = perms[h][start : start + batch_size]
                if len(bi) == 0:
                    continue
                logits = model.forward_head(h, train_batches[h].index(bi), qat=use_qat)
                loss = asymmetric_kd_loss(logits, train_hard[h][bi], train_soft[h][bi], fp_penalty=fp_penalty)

                pt = pair_tensors[h]
                if pt is not None:
                    f_all, p_all = pt
                    pn = len(f_all)
                    p_sel = torch.randint(0, pn, (min(pair_batch, pn),), device=device)
                    cat_idx = torch.cat([f_all[p_sel], p_all[p_sel]], dim=0)
                    pair_logits = model.forward_head(h, train_batches[h].index(cat_idx), qat=use_qat)
                    half = len(p_sel)
                    loss = loss + 0.5 * pairwise_margin_loss(pair_logits[:half], pair_logits[half:], margin=2.0)

                total_loss = total_loss + loss
                active += 1
            if active > 0:
                (total_loss / active).backward()
                opt.step()


def predict_all(model: MultiHeadFiLMResMLP, head: str, batch: HeadTensorBatch) -> np.ndarray:
    model.eval()
    n = len(batch)
    if n == 0:
        return np.zeros((0, len(HEAD_CLASSES[head])), dtype=np.float32)
    out = []
    with torch.no_grad():
        for start in range(0, n, 512):
            idx = torch.arange(start, min(start + 512, n), device=batch.w1.device)
            out.append(model.forward_head(head, batch.index(idx), qat=False).cpu().numpy())
    return np.concatenate(out, axis=0)


def recall_at_1pct_fpr(p_fail: np.ndarray, y_bin: np.ndarray) -> float:
    negs = np.sort(p_fail[y_bin == 0])
    pos = p_fail[y_bin == 1]
    if len(pos) == 0:
        return 0.0
    if len(negs) == 0:
        return 1.0
    tau = negs[min(len(negs) - 1, int(len(negs) * 0.99))]
    return float((pos > tau).mean())


def eval_head_full(tag: str, head: str, model: MultiHeadFiLMResMLP, temp: float, tau_fail: float, eval_rows: list[dict], eval_batch: HeadTensorBatch) -> dict:
    if not eval_rows:
        return {"recall_at_1pct_fpr": 0.0, "bin_f1": 0.0, "fpr": 0.0}
    eval_hard, _ = extract_targets(head, eval_rows)
    logits = predict_all(model, head, eval_batch)
    probs = F.softmax(torch.tensor(logits) / temp, dim=-1).numpy()
    p_fail = 1.0 - probs[:, 0]

    suites = sorted({r.get("suite", "all") for r in eval_rows}) + ["ALL"]
    print(f"\n=== HOLDOUT [{tag} | head={head} | T={temp} | tau_fail={tau_fail}] ===", flush=True)
    summary = {}
    for suite in suites:
        idx = [i for i, r in enumerate(eval_rows) if suite == "ALL" or r.get("suite") == suite]
        sub_h = eval_hard[idx]
        sub_pf = p_fail[idx]
        y_bin = (sub_h > 0).astype(np.int32)
        pred_bin = (sub_pf >= tau_fail).astype(np.int32)
        fp = int(((pred_bin == 1) & (y_bin == 0)).sum())
        tn = int(((pred_bin == 0) & (y_bin == 0)).sum())
        tp = int(((pred_bin == 1) & (y_bin == 1)).sum())
        fn = int(((pred_bin == 0) & (y_bin == 1)).sum())
        r1 = recall_at_1pct_fpr(sub_pf, y_bin) * 100
        bf1 = f1_score(y_bin, pred_bin, zero_division=0) * 100
        fpr = fp / max(fp + tn, 1) * 100
        print(
            f"  {suite:26s} N={len(idx):3d} (TP={tp:2d} FP={fp:2d} FN={fn:2d} TN={tn:3d}) "
            f"P={precision_score(y_bin, pred_bin, zero_division=0)*100:5.1f}% "
            f"R={recall_score(y_bin, pred_bin, zero_division=0)*100:5.1f}% "
            f"F1={bf1:5.1f}% R@1%FPR={r1:5.1f}% FPR={fpr:4.1f}%",
            flush=True,
        )
        if suite == "ALL":
            summary = {"recall_at_1pct_fpr": r1, "bin_f1": bf1, "fpr": fpr}
    return summary


def quantize_rowwise_int8(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    max_abs = np.max(np.abs(arr), axis=1).astype(np.float32)
    scales = np.where(max_abs > 1e-8, max_abs / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.round(arr / scales[:, None]), -127, 127).astype(np.int8)
    return q, scales


def dequantize_rowwise_int8(q: np.ndarray, scales: np.ndarray) -> np.ndarray:
    return q.astype(np.float32) * scales[:, None]


def export_v4_int8(
    model: MultiHeadFiLMResMLP,
    vocab: dict[str, int],
    backbone_name: str,
    head_cal: dict[str, tuple[float, float, float, float]],
    eval_by_head: dict[str, list[dict]],
    eval_batches: dict[str, HeadTensorBatch],
    out_dir: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    buf = bytearray()

    def pack_rowwise(param: nn.Parameter) -> None:
        arr = param.detach().cpu().numpy().astype(np.float32)
        q, s = quantize_rowwise_int8(arr)
        buf.extend(s.astype("<f4").tobytes())
        buf.extend(q.astype("<i1").tobytes())
        with torch.no_grad():
            param.copy_(torch.from_numpy(dequantize_rowwise_int8(q, s)))

    def pack_f32(param: nn.Parameter) -> None:
        buf.extend(param.detach().cpu().numpy().astype("<f4").tobytes())

    pack_rowwise(model.word_emb.weight)
    pack_rowwise(model.char_emb.weight)
    pack_rowwise(model.text_proj.weight)
    pack_f32(model.text_proj.bias)
    pack_rowwise(model.film_proj.weight)
    pack_f32(model.film_proj.bias)
    pack_f32(model.norm1.weight)
    pack_f32(model.norm2.weight)
    pack_rowwise(model.res_fc.weight)
    pack_f32(model.res_fc.bias)

    heads_meta: dict[str, dict] = {}
    for h in HEAD_ORDER:
        pack_rowwise(model.head_fc1[h].weight)
        pack_f32(model.head_fc1[h].bias)
        pack_rowwise(model.head_fc2[h].weight)
        pack_f32(model.head_fc2[h].bias)
        temp, tau_fail, tau_pass, ece = head_cal[h]
        heads_meta[h] = {
            "classes": HEAD_CLASSES[h],
            "hiddenDim": HEAD_HIDDEN,
            "temperature": temp,
            "failThreshold": tau_fail,
            "reviewThreshold": tau_pass,
            "oofEce15": ece,
        }

    bin_bytes = bytes(buf)
    (out_dir / "gpu_a11y_v4_int8.bin").write_bytes(bin_bytes)
    sha256 = hashlib.sha256(bin_bytes).hexdigest()

    meta = {
        "format": "m2v-film-resmlp-int8-v4",
        "backbone": backbone_name,
        "sha256": sha256,
        "vocabSize": int(model.word_emb.weight.shape[0]),
        "wordDim": int(model.word_emb.weight.shape[1]),
        "charBuckets": int(model.char_emb.weight.shape[0]),
        "charDim": int(model.char_emb.weight.shape[1]),
        "trunkDim": TRUNK_DIM,
        "numRuleFeatures": NUM_RULE_FEATURES,
        "rmsEps": RMS_EPS,
        "headOrder": list(HEAD_ORDER),
        "heads": heads_meta,
        "vocab": vocab,
    }
    meta_text = json.dumps(meta)
    (out_dir / "meta_v4.json").write_text(meta_text, encoding="utf-8")

    model.eval()
    parity: list[dict] = []
    for h in HEAD_ORDER:
        sample_rows = eval_by_head[h][:12]
        if not sample_rows:
            continue
        k = len(sample_rows)
        idx = torch.arange(0, k, device=eval_batches[h].w1.device)
        temp = heads_meta[h]["temperature"]
        with torch.no_grad():
            logits = model.forward_head(h, eval_batches[h].index(idx), qat=False).cpu().numpy()
            probs = F.softmax(torch.tensor(logits) / temp, dim=-1).numpy()
        for row, lg, pr in zip(sample_rows, logits, probs):
            parity.append({
                "head": h,
                "sample": row,
                "logits": [round(float(x), 6) for x in lg],
                "probs": [round(float(x), 6) for x in pr],
                "failProb": round(float(1.0 - pr[0]), 6),
            })
    (out_dir / "parity_v4.json").write_text(json.dumps(parity, indent=2), encoding="utf-8")

    raw_kb = (len(bin_bytes) + len(meta_text.encode("utf-8"))) / 1024
    gz_kb = (len(gzip.compress(bin_bytes, compresslevel=9)) + len(gzip.compress(meta_text.encode("utf-8"), compresslevel=9))) / 1024
    print(f"\nExported v4 Frontier FiLM-ResMLP int8 weights ({backbone_name}) to {out_dir}:", flush=True)
    print(f"  Payload: {raw_kb:.1f} KB raw | {gz_kb:.1f} KB gzipped | sha256={sha256[:12]}... | {len(parity)} parity fixtures", flush=True)


def run_backbone_experiment(
    backbone_name: str,
    init_mat: np.ndarray,
    train_rows: dict[str, list[dict]],
    train_batches: dict[str, HeadTensorBatch],
    train_hard_np: dict[str, np.ndarray],
    train_soft_np: dict[str, np.ndarray],
    eval_rows: dict[str, list[dict]],
    eval_batches: dict[str, HeadTensorBatch],
    char_buckets: int,
    epochs: int,
    fp_penalty: float,
    n_splits: int,
    device: torch.device,
) -> tuple[float, MultiHeadFiLMResMLP, dict[str, tuple[float, float, float, float]]]:
    t0 = time.time()
    print(f"\n==================== BACKBONE: {backbone_name} ====================", flush=True)
    oof_logits = {h: np.zeros((len(train_rows[h]), len(HEAD_CLASSES[h])), dtype=np.float32) for h in HEAD_ORDER}
    fold_indices = {}
    for h in HEAD_ORDER:
        groups = np.array([r.get("site", str(i)) for i, r in enumerate(train_rows[h])])
        gkf = GroupKFold(n_splits=min(n_splits, len(set(groups))))
        fold_indices[h] = list(gkf.split(train_rows[h], train_hard_np[h], groups))

    for fold in range(n_splits):
        m = MultiHeadFiLMResMLP(init_mat, char_buckets=char_buckets, char_dim=16).to(device)
        tr_b, tr_h, tr_s, tr_p = {}, {}, {}, {}
        for h in HEAD_ORDER:
            tr_idx_np = fold_indices[h][fold][0]
            tr_idx_t = torch.from_numpy(tr_idx_np).to(device)
            tr_b[h] = train_batches[h].index(tr_idx_t)
            tr_h[h] = torch.from_numpy(train_hard_np[h][tr_idx_np]).to(device)
            tr_s[h] = torch.from_numpy(train_soft_np[h][tr_idx_np]).to(device)
            tr_r = [train_rows[h][i] for i in tr_idx_np]
            tr_p[h] = build_pair_tensors(tr_r, train_hard_np[h][tr_idx_np], device)
        train_joint(m, tr_b, tr_h, tr_s, tr_p, epochs=epochs, fp_penalty=fp_penalty, device=device)
        for h in HEAD_ORDER:
            va_idx_np = fold_indices[h][fold][1]
            va_idx_t = torch.from_numpy(va_idx_np).to(device)
            oof_logits[h][va_idx_np] = predict_all(m, h, train_batches[h].index(va_idx_t))

    clean_b, clean_h, clean_s, clean_p = {}, {}, {}, {}
    head_cal: dict[str, tuple[float, float, float, float]] = {}
    for h in HEAD_ORDER:
        keep_idx = prune_noisy_real_labels(train_rows[h], oof_logits[h], train_hard_np[h])
        keep_t = torch.tensor(keep_idx, dtype=torch.long, device=device)
        clean_r = [train_rows[h][i] for i in keep_idx]
        clean_b[h] = train_batches[h].index(keep_t)
        clean_h[h] = torch.from_numpy(train_hard_np[h][keep_idx]).to(device)
        clean_s[h] = torch.from_numpy(train_soft_np[h][keep_idx]).to(device)
        clean_p[h] = build_pair_tensors(clean_r, train_hard_np[h][keep_idx], device)
        is_real = np.array([r.get("source") != "contrastive" for r in clean_r], dtype=bool)
        temp, tau_fail, tau_pass, ece = mondrian_conformal_calibrate(oof_logits[h][keep_idx], train_hard_np[h][keep_idx], is_real)
        head_cal[h] = (temp, tau_fail, tau_pass, ece)
        print(f"[Conformal OOF {h:16s}] T={temp:.2f} tau_pass={tau_pass:.2f} tau_fail={tau_fail:.2f} ECE={ece:.4f}", flush=True)

    final_model = MultiHeadFiLMResMLP(init_mat, char_buckets=char_buckets, char_dim=16).to(device)
    train_joint(final_model, clean_b, clean_h, clean_s, clean_p, epochs=epochs, fp_penalty=fp_penalty, device=device)

    macro_r1 = []
    for h in HEAD_ORDER:
        temp, tau_fail, _, _ = head_cal[h]
        res = eval_head_full(f"{backbone_name}-fp32", h, final_model, temp, tau_fail, eval_rows[h], eval_batches[h])
        macro_r1.append(res["recall_at_1pct_fpr"])
    score = float(np.mean(macro_r1))
    print(f"--> [{backbone_name}] Macro Holdout Recall@1%FPR = {score:.2f}% (elapsed {time.time()-t0:.1f}s)", flush=True)
    return score, final_model, head_cal


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-dir", type=Path, default=Path("data/v4"))
    parser.add_argument("--eval-dir", type=Path, default=Path("training/v4/eval"))
    parser.add_argument("--out-weights", type=Path, default=Path("weights_v4"))
    parser.add_argument("--max-vocab", type=int, default=10000)
    parser.add_argument("--word-dim", type=int, default=96)
    parser.add_argument("--char-buckets", type=int, default=2048)
    parser.add_argument("--epochs", type=int, default=22)
    parser.add_argument("--fp-penalty", type=float, default=5.5)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training v4 Vectorized FiLM-ResMLP on device={device} (smoke={args.smoke})", flush=True)

    train_rows = {h: load_jsonl(args.train_dir / f"train_{h.replace('-', '_')}.jsonl") for h in HEAD_ORDER}
    eval_rows = {h: load_jsonl(args.eval_dir / f"eval_{h.replace('-', '_')}.jsonl") for h in HEAD_ORDER}

    max_vocab = 1024 if args.smoke else args.max_vocab
    char_buckets = 512 if args.smoke else args.char_buckets
    epochs = 6 if args.smoke else args.epochs
    n_splits = 2 if args.smoke else 3

    vocab = build_shared_vocab(train_rows, max_vocab=max_vocab)
    train_batches = {h: build_head_tensors(train_rows[h], vocab, char_buckets, device) for h in HEAD_ORDER}
    eval_batches = {h: build_head_tensors(eval_rows[h], vocab, char_buckets, device) for h in HEAD_ORDER}
    train_hard_np, train_soft_np = {}, {}
    for h in HEAD_ORDER:
        train_hard_np[h], train_soft_np[h] = extract_targets(h, train_rows[h])

    backbones = ["random"] if args.smoke else [
        "pretrained:minishlab/blink-8M",
        "BAAI/bge-base-en-v1.5",
    ]

    best = None
    for b in backbones:
        init_mat = init_static_matrix(vocab, args.word_dim, b)
        score, model, cal = run_backbone_experiment(
            b, init_mat, train_rows, train_batches, train_hard_np, train_soft_np, eval_rows, eval_batches, char_buckets, epochs, args.fp_penalty, n_splits, device
        )
        if best is None or score > best[0]:
            best = (score, b, model, cal)

    assert best is not None
    best_score, best_name, best_model, best_cal = best
    print(f"\nWINNER BACKBONE: {best_name} (Macro Recall@1%FPR = {best_score:.2f}%)", flush=True)
    export_v4_int8(best_model, vocab, best_name, best_cal, eval_rows, eval_batches, args.out_weights)

    print("\n--- Post-Int8 Dequantized Holdout Verification ---", flush=True)
    for h in HEAD_ORDER:
        temp, tau_fail, _, _ = best_cal[h]
        eval_head_full("v4-int8-winner", h, best_model, temp, tau_fail, eval_rows[h], eval_batches[h])


if __name__ == "__main__":
    main()
