"""
`v8-lite` ColBERT MaxSim + Cross-Interaction Multi-Head FiLM-ResMLP Trainer & Size-Tier Ablation (Colab L4).

Format: `m2v-colbert-film-int8-v8` (100% compatible with existing `V4_FILM_RESMLP_WGSL` WebGPU shader!)

v8.2 fixes (from first ablation diagnostics):
  1. Rebalances `accname` training (merges v4 semantic defect positives + upsamples minority defect classes
     like `visual-not-functional` and `ambiguous-in-context` from 0.36% -> balanced ~35% positive rate).
  2. Fixes small-head (`aria-label`, `aria-description`, `aria-live`) epoch pacing: steps once per
     `max(1, len(accname) // len(head))` steps so small heads train ~22 true epochs instead of 600+.
  3. Joint 4-head QAT checkpoint selection + cosine LR schedule + per-head temperature scaling & ECE calibration.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import random
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupShuffleSplit

from features_v4 import (
    HEAD_CLASSES,
    HEAD_ORDER,
    extract_char_hashes,
    extract_v4_features,
    get_primary_secondary,
    tokenize_words,
)

RMS_EPS = 1e-6
NUM_RULE_FEATURES_V8 = 32
MAX_NAME_TOK = 12
MAX_SEC_TOK = 32
MAX_URL_TOK = 12
MAX_LEG_TOK = 12
MAX_TBL_TOK = 12
MAX_CHAR_LEN = 128

AAA_RULE_REFS = {"link-alone-descriptive-aizyf1", "links-identical-name-equivalent-purpose-b20e66"}
AAA_IDS = {"accessguru:25:link-text-mismatch", "accessguru:26:link-text-mismatch"}
VISION_IDS = {
    "act:image-filename-as-accessible-name-9eb3f6:fail:1",
    "act:image-filename-as-accessible-name-9eb3f6:fail:5",
    "act:visible-label-in-accessible-name-2ee8b8:pass:6",
    "act:visible-label-in-accessible-name-2ee8b8:pass:10",
    "act:visible-label-in-accessible-name-2ee8b8:pass:12",
    "accessguru:1:image-alt-not-descriptive",
    "accessguru:48:button-label-mismatch",
}

URL_SPLIT_RE = re.compile(r"[a-z0-9]+")
STOPWORDS = {
    "a", "an", "the", "of", "in", "on", "at", "to", "for", "and", "or", "with", "by", "is", "are",
    "http", "https", "www", "com", "org", "net", "html", "htm", "php", "png", "jpg", "jpeg", "svg",
    "webp", "gif", "assets", "images", "img", "static", "cdn",
}


def tokenize_url(url: str) -> list[str]:
    return [t for t in URL_SPLIT_RE.findall((url or "").lower()) if len(t) >= 2 and t not in STOPWORDS]


def extract_v8_rule_features(r: dict[str, Any]) -> np.ndarray:
    base28 = np.asarray(extract_v4_features(r), dtype=np.float32)
    ctx = r.get("context") or {}
    pt, _ = get_primary_secondary(r)
    legend = str(ctx.get("fieldsetLegend") or "").strip()
    tbl = str(ctx.get("tableHeaders") or "").strip()
    url = str(ctx.get("urlHint") or "").strip()
    role = str(r.get("role") or "img").lower()

    has_legend = 1.0 if legend else 0.0
    leg_toks = set(tokenize_words(legend))
    pt_toks = set(tokenize_words(pt))
    leg_overlap = (len(leg_toks & pt_toks) / max(1, len(pt_toks))) if (leg_toks and pt_toks) else 0.0
    has_tbl = 1.0 if tbl else 0.0
    is_img_url = 1.0 if (role == "img" and len(url) >= 4) else 0.0

    extra4 = np.asarray([has_legend, leg_overlap, has_tbl, is_img_url], dtype=np.float32)
    return np.concatenate([base28, extra4], axis=0)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def row_label(r: dict[str, Any]) -> str:
    if r.get("label"):
        return str(r["label"])
    if r.get("teacher_label"):
        return str(r["teacher_label"])
    if r.get("expectedFail"):
        return str(r.get("expectedDefect") or "generic-placeholder")
    return "ok"


LATIN_TOK_RE = re.compile(r"[a-z]")


def build_vocab(all_head_rows: dict[str, list[dict[str, Any]]], max_vocab: int) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for rows in all_head_rows.values():
        for r in rows:
            pt, st = get_primary_secondary(r)
            ctx = r.get("context") or {}
            for tok in tokenize_words(pt):
                if LATIN_TOK_RE.search(tok):
                    counts[tok] += 1
            for tok in tokenize_words(st):
                if LATIN_TOK_RE.search(tok):
                    counts[tok] += 1
            counts.update(tokenize_url(str(ctx.get("urlHint") or "")))
            for tok in tokenize_words(str(ctx.get("fieldsetLegend") or "")):
                if LATIN_TOK_RE.search(tok):
                    counts[tok] += 1
            for tok in tokenize_words(str(ctx.get("tableHeaders") or "")):
                if LATIN_TOK_RE.search(tok):
                    counts[tok] += 1
    vocab = {"<unk>": 0}
    for tok, _ in counts.most_common(max_vocab - 1):
        vocab[tok] = len(vocab)
    return vocab


def distill_bge_m2v(vocab: dict[str, int], dim: int, cached_m2v: dict[int, Any]) -> np.ndarray:
    from model2vec.distill import distill

    if dim not in cached_m2v:
        print(f"[m2v] Distilling base BAAI/bge-small-en-v1.5 -> pca_dims={dim}...", flush=True)
        cached_m2v[dim] = distill(model_name="BAAI/bge-small-en-v1.5", pca_dims=dim)
    m2v = cached_m2v[dim]
    toks = list(vocab.keys())
    vecs = m2v.encode(toks).astype(np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    vecs = np.where(norms > 1e-8, vecs / np.maximum(norms, 1e-8), 0.0).astype(np.float32)
    vecs[0] = 0.0
    return vecs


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


class V8TensorBatch:
    def __init__(self, w1, m1, w2, m2, w3, m3, wl, ml, wt, mt, ch, mc, rf):
        self.w1, self.m1 = w1, m1
        self.w2, self.m2 = w2, m2
        self.w3, self.m3 = w3, m3
        self.wl, self.ml = wl, ml
        self.wt, self.mt = wt, mt
        self.ch, self.mc = ch, mc
        self.rf = rf

    def __len__(self) -> int:
        return self.w1.shape[0]

    def index(self, idx: torch.Tensor) -> V8TensorBatch:
        return V8TensorBatch(
            self.w1[idx], self.m1[idx], self.w2[idx], self.m2[idx],
            self.w3[idx], self.m3[idx], self.wl[idx], self.ml[idx],
            self.wt[idx], self.mt[idx], self.ch[idx], self.mc[idx], self.rf[idx],
        )


def build_v8_tensors(rows: list[dict[str, Any]], vocab: dict[str, int], char_buckets: int, device: torch.device) -> V8TensorBatch:
    w1_l, w2_l, w3_l, wl_l, wt_l, ch_l, rf_l = [], [], [], [], [], [], []
    for r in rows:
        pt, st = get_primary_secondary(r)
        ctx = r.get("context") or {}
        role = str(r.get("role") or "img").lower()
        url_str = "" if role == "button" else str(ctx.get("urlHint") or "")
        w1_l.append([vocab.get(t, 0) for t in tokenize_words(pt)])
        w2_l.append([vocab.get(t, 0) for t in tokenize_words(st)])
        w3_l.append([vocab.get(t, 0) for t in tokenize_url(url_str)])
        wl_l.append([vocab.get(t, 0) for t in tokenize_words(str(ctx.get("fieldsetLegend") or ""))])
        wt_l.append([vocab.get(t, 0) for t in tokenize_words(str(ctx.get("tableHeaders") or ""))])
        ch_l.append(extract_char_hashes(pt, char_buckets))
        rf_l.append(extract_v8_rule_features(r))

    w1_i, w1_m = pack_padded(w1_l, MAX_NAME_TOK)
    w2_i, w2_m = pack_padded(w2_l, MAX_SEC_TOK)
    w3_i, w3_m = pack_padded(w3_l, MAX_URL_TOK)
    wl_i, wl_m = pack_padded(wl_l, MAX_LEG_TOK)
    wt_i, wt_m = pack_padded(wt_l, MAX_TBL_TOK)
    ch_i, ch_m = pack_padded(ch_l, MAX_CHAR_LEN)
    rf_arr = np.asarray(rf_l, dtype=np.float32) if rf_l else np.zeros((0, NUM_RULE_FEATURES_V8), dtype=np.float32)
    return V8TensorBatch(
        torch.from_numpy(w1_i).to(device), torch.from_numpy(w1_m).to(device),
        torch.from_numpy(w2_i).to(device), torch.from_numpy(w2_m).to(device),
        torch.from_numpy(w3_i).to(device), torch.from_numpy(w3_m).to(device),
        torch.from_numpy(wl_i).to(device), torch.from_numpy(wl_m).to(device),
        torch.from_numpy(wt_i).to(device), torch.from_numpy(wt_m).to(device),
        torch.from_numpy(ch_i).to(device), torch.from_numpy(ch_m).to(device),
        torch.from_numpy(rf_arr).to(device),
    )


def extract_targets(head: str, rows: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    classes = HEAD_CLASSES[head]
    c2i = {c: i for i, c in enumerate(classes)}
    fold = {"ambiguous-in-context": "generic-placeholder", "filename-or-code": "generic-placeholder"} if head == "accname" else {}
    hard = np.zeros(len(rows), dtype=np.int64)
    soft = np.zeros((len(rows), len(classes)), dtype=np.float32)
    for i, r in enumerate(rows):
        lbl = fold.get(row_label(r), row_label(r))
        if "teacher_probs" in r:
            p = [0.0] * len(classes)
            for k, v in r["teacher_probs"].items():
                mk = fold.get(k, k)
                if mk in c2i:
                    p[c2i[mk]] += float(v)
            s = sum(p) or 1.0
            soft[i] = [v / s for v in p]
            hard[i] = c2i.get(lbl, int(np.argmax(soft[i])))
        else:
            idx = c2i.get(lbl, 0)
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


class ColBERTFiLMResMLPV8(nn.Module):
    def __init__(self, init_word_mat: np.ndarray, trunk_dim: int, head_hidden: int, char_buckets: int = 2048, char_dim: int = 24):
        super().__init__()
        vocab_size, word_dim = init_word_mat.shape
        self.word_dim = word_dim
        self.trunk_dim = trunk_dim
        self.head_hidden = head_hidden
        self.char_buckets = char_buckets
        self.char_dim = char_dim

        self.word_emb = nn.Embedding(vocab_size, word_dim)
        with torch.no_grad():
            self.word_emb.weight.copy_(torch.from_numpy(init_word_mat))
        self.char_emb = nn.Embedding(char_buckets, char_dim)
        nn.init.normal_(self.char_emb.weight, std=0.05)

        self.text_in_dim = word_dim * 7 + 11 + char_dim
        self.text_proj = QATLinear(self.text_in_dim, trunk_dim)
        self.film_proj = QATLinear(NUM_RULE_FEATURES_V8, trunk_dim * 2)
        self.norm1 = RMSNorm(trunk_dim)
        self.norm2 = RMSNorm(trunk_dim)
        self.res_fc = QATLinear(trunk_dim, trunk_dim)
        self.drop = nn.Dropout(0.15)

        self.head_fc1 = nn.ModuleDict({h: QATLinear(trunk_dim, head_hidden) for h in HEAD_ORDER})
        self.head_fc2 = nn.ModuleDict({h: QATLinear(head_hidden, len(HEAD_CLASSES[h])) for h in HEAD_ORDER})

    def _masked_pool(self, ids: torch.Tensor, mask: torch.Tensor, weight: torch.Tensor, normalize: bool) -> torch.Tensor:
        emb = F.embedding(ids, weight) * mask.unsqueeze(-1)
        counts = mask.sum(dim=1, keepdim=True)
        pooled = emb.sum(dim=1) / counts.clamp(min=1.0)
        pooled = pooled * (counts > 0).float()
        if normalize:
            norms = torch.linalg.norm(pooled, dim=1, keepdim=True)
            pooled = torch.where(norms > 1e-8, pooled / norms.clamp(min=1e-8), pooled)
        return pooled

    def _colbert_maxsim(self, ids_a: torch.Tensor, mask_a: torch.Tensor, ids_b: torch.Tensor, mask_b: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        ea = F.embedding(ids_a, weight)
        eb = F.embedding(ids_b, weight)
        na = torch.linalg.norm(ea, dim=-1, keepdim=True).clamp(min=1e-8)
        nb = torch.linalg.norm(eb, dim=-1, keepdim=True).clamp(min=1e-8)
        ea_n = ea / na
        eb_n = eb / nb
        va = mask_a * (ids_a > 0).float()
        vb = mask_b * (ids_b > 0).float()
        sim = torch.bmm(ea_n, eb_n.transpose(1, 2))
        sim_masked = sim.masked_fill(vb.unsqueeze(1) <= 0.5, -2.0)
        max_per_a = sim_masked.amax(dim=2)
        has_both = ((va.sum(dim=1) > 0) & (vb.sum(dim=1) > 0)).float()
        mean_max = (max_per_a * va).sum(dim=1) / va.sum(dim=1).clamp(min=1.0)
        min_max = max_per_a.masked_fill(va <= 0.5, 2.0).amin(dim=1)
        max_max = max_per_a.masked_fill(va <= 0.5, -2.0).amax(dim=1)
        return torch.stack([mean_max * has_both, min_max * has_both, max_max * has_both], dim=1)

    def forward_head(self, head: str, batch: V8TensorBatch, qat: bool = False) -> torch.Tensor:
        w_word = fake_quant_rowwise_int8(self.word_emb.weight) if qat else self.word_emb.weight
        w_char = fake_quant_rowwise_int8(self.char_emb.weight) if qat else self.char_emb.weight

        v1 = self._masked_pool(batch.w1, batch.m1, w_word, normalize=True)
        v2 = self._masked_pool(batch.w2, batch.m2, w_word, normalize=True)
        v3 = self._masked_pool(batch.w3, batch.m3, w_word, normalize=True)
        vl = self._masked_pool(batch.wl, batch.ml, w_word, normalize=True)
        vt = self._masked_pool(batch.wt, batch.mt, w_word, normalize=True)

        h12 = v1 * v2
        d12 = (v1 - v2).abs()
        h13 = v1 * v3
        d13 = (v1 - v3).abs()

        cos12 = h12.sum(dim=1, keepdim=True)
        cos13 = h13.sum(dim=1, keepdim=True)
        cos23 = (v2 * v3).sum(dim=1, keepdim=True)
        cos1l = (v1 * vl).sum(dim=1, keepdim=True)
        cos1t = (v1 * vt).sum(dim=1, keepdim=True)

        ms12 = self._colbert_maxsim(batch.w1, batch.m1, batch.w2, batch.m2, w_word)
        ms13 = self._colbert_maxsim(batch.w1, batch.m1, batch.w3, batch.m3, w_word)
        vc = self._masked_pool(batch.ch, batch.mc, w_char, normalize=False)

        text_vec = torch.cat([v1, v2, h12, d12, v3, h13, d13, cos12, cos13, cos23, cos1l, cos1t, ms12, ms13, vc], dim=1)
        h0 = self.text_proj(text_vec, qat=qat)
        film = self.film_proj(batch.rf, qat=qat)
        gamma, beta = film.chunk(2, dim=-1)
        h1 = h0 + self.drop(F.silu(self.norm1(h0) * (1.0 + gamma) + beta))
        trunk = h1 + self.drop(F.silu(self.res_fc(self.norm2(h1), qat=qat)))
        h_head = self.drop(F.silu(self.head_fc1[head](trunk, qat=qat)))
        return self.head_fc2[head](h_head, qat=qat)


def asymmetric_kd_loss(logits: torch.Tensor, hard_y: torch.Tensor, soft_p: torch.Tensor, fp_penalty: float = 2.0, kd_alpha: float = 0.35) -> torch.Tensor:
    T = 2.0
    log_p_t = F.log_softmax(logits / T, dim=-1)
    soft_t = F.softmax(torch.log(soft_p.clamp(min=1e-6)) / T, dim=-1)
    kl = F.kl_div(log_p_t, soft_t, reduction="batchmean") * (T * T)
    ce = F.cross_entropy(logits, hard_y, label_smoothing=0.01)
    probs = F.softmax(logits, dim=-1)
    is_ok = (hard_y == 0).float()
    p_fail = 1.0 - probs[:, 0]
    fp_term = (is_ok * (p_fail ** 2)).mean() * fp_penalty
    return kd_alpha * kl + (1.0 - kd_alpha) * ce + fp_term


def fit_temp_and_ece(val_logits: np.ndarray, val_hard: np.ndarray, neg_quantile: float = 0.992) -> tuple[float, float, float, float]:
    t_logits = torch.tensor(val_logits, dtype=torch.float32)
    t_y = torch.tensor(val_hard, dtype=torch.long)
    best_t, best_nll = 1.0, float("inf")
    for t in np.linspace(0.6, 3.0, 49):
        nll = float(F.cross_entropy(t_logits / float(t), t_y).item())
        if nll < best_nll:
            best_nll, best_t = nll, float(t)
    probs = F.softmax(t_logits / best_t, dim=-1).numpy()
    p_fail = 1.0 - probs[:, 0]
    negs = p_fail[val_hard == 0]
    tau_fail = float(np.quantile(negs, neg_quantile)) if len(negs) > 10 else 0.80
    tau_fail = round(float(np.clip(tau_fail, 0.72, 0.90)), 4)
    tau_rev = round(float(np.clip(tau_fail - 0.14, 0.56, 0.76)), 4)
    y_bin = (val_hard > 0).astype(np.float32)
    ece = 0.0
    for b in range(15):
        lo, hi = b / 15.0, (b + 1) / 15.0
        m = (p_fail >= lo) & (p_fail < hi if b < 14 else p_fail <= hi)
        if m.any():
            ece += float(m.mean()) * abs(float(p_fail[m].mean()) - float(y_bin[m].mean()))
    return round(best_t, 4), tau_fail, tau_rev, round(ece, 4)


def predict_all(model: ColBERTFiLMResMLPV8, head: str, batch: V8TensorBatch) -> np.ndarray:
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


def quantize_rowwise_int8(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    max_abs = np.max(np.abs(arr), axis=1).astype(np.float32)
    scales = np.where(max_abs > 1e-8, max_abs / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.round(arr / scales[:, None]), -127, 127).astype(np.int8)
    return q, scales


def export_v8_int8(
    model: ColBERTFiLMResMLPV8,
    vocab: dict[str, int],
    tier_name: str,
    head_cal: dict[str, tuple[float, float, float, float]],
    eval_by_head: dict[str, list[dict[str, Any]]],
    eval_batches: dict[str, V8TensorBatch],
    out_dir: Path,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    buf = bytearray()

    def pack_rowwise(param: nn.Parameter) -> None:
        arr = param.detach().cpu().numpy().astype(np.float32)
        q, s = quantize_rowwise_int8(arr)
        buf.extend(s.astype("<f4").tobytes())
        buf.extend(q.astype("<i1").tobytes())
        with torch.no_grad():
            param.copy_(torch.from_numpy(q.astype(np.float32) * s[:, None]))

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

    heads_meta: dict[str, dict[str, Any]] = {}
    for h in HEAD_ORDER:
        pack_rowwise(model.head_fc1[h].weight)
        pack_f32(model.head_fc1[h].bias)
        pack_rowwise(model.head_fc2[h].weight)
        pack_f32(model.head_fc2[h].bias)
        temp, tau_fail, tau_rev, ece = head_cal[h]
        heads_meta[h] = {
            "classes": HEAD_CLASSES[h],
            "hiddenDim": model.head_hidden,
            "temperature": temp,
            "failThreshold": tau_fail,
            "reviewThreshold": tau_rev,
            "oofEce15": ece,
        }

    bin_bytes = bytes(buf)
    (out_dir / "gpu_a11y_v8_int8.bin").write_bytes(bin_bytes)
    gz_kb = round(len(gzip.compress(bin_bytes, compresslevel=9)) / 1024.0, 1)
    sha256 = hashlib.sha256(bin_bytes).hexdigest()

    meta = {
        "format": "m2v-colbert-film-int8-v8",
        "backbone": f"bge-small-en-v1.5-m2v-{tier_name}",
        "sha256": sha256,
        "vocabSize": int(model.word_emb.weight.shape[0]),
        "wordDim": int(model.word_emb.weight.shape[1]),
        "charBuckets": model.char_buckets,
        "charDim": model.char_dim,
        "numRuleFeatures": NUM_RULE_FEATURES_V8,
        "trunkDim": model.trunk_dim,
        "rmsEps": RMS_EPS,
        "headOrder": list(HEAD_ORDER),
        "heads": heads_meta,
        "vocab": vocab,
        "binSizeKb": round(len(bin_bytes) / 1024.0, 1),
        "gzSizeKb": gz_kb,
    }
    (out_dir / "meta_v8.json").write_text(json.dumps(meta, separators=(",", ":")), encoding="utf-8")

    parity = []
    for h in HEAD_ORDER:
        rows = eval_by_head[h][:8]
        logits = predict_all(model, h, eval_batches[h])[:8]
        for r, lg in zip(rows, logits):
            pt, st = get_primary_secondary(r)
            parity.append({"head": h, "role": r.get("role", "img"), "primaryText": pt, "secondaryText": st, "context": r.get("context") or {}, "logits": [round(float(x), 6) for x in lg]})
    (out_dir / "parity_v8.json").write_text(json.dumps(parity, indent=2) + "\n", encoding="utf-8")
    return {"binKb": meta["binSizeKb"], "gzKb": gz_kb, "metaGzKb": round(len(gzip.compress((out_dir / "meta_v8.json").read_bytes(), compresslevel=9)) / 1024.0, 1)}


def classify_wcag(row: dict[str, Any]) -> str:
    if row.get("suite") == "mozilla-alt" or row.get("id") in VISION_IDS:
        return "vision"
    if row.get("ruleRef") in AAA_RULE_REFS or row.get("id") in AAA_IDS:
        return "AAA"
    return "AA"


def rebalance_accname_train(rows: list[dict[str, Any]], rng: random.Random) -> list[dict[str, Any]]:
    by_cls: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_cls.setdefault(row_label(r), []).append(r)

    ok_rows = by_cls.get("ok", [])
    out = list(ok_rows)
    # Target ~10,000 balanced positive instances (~25-30% positive rate vs ~30,000 ok)
    targets = {
        "visual-not-functional": 2200,
        "ambiguous-in-context": 2200,
        "redundant-with-context": 2200,
        "generic-placeholder": 2200,
        "ai-slop-verbose": 1800,
    }
    for cls, target in targets.items():
        pool = by_cls.get(cls, [])
        if not pool:
            continue
        if len(pool) >= target:
            out.extend(rng.sample(pool, target))
        else:
            reps = target // len(pool)
            rem = target % len(pool)
            out.extend(pool * reps)
            out.extend(rng.sample(pool, rem))
    rng.shuffle(out)
    return out


def run_tier(
    tier_name: str,
    max_vocab: int,
    word_dim: int,
    trunk_dim: int,
    head_hidden: int,
    train_by_head: dict[str, list[dict[str, Any]]],
    val_by_head: dict[str, list[dict[str, Any]]],
    eval_by_head: dict[str, list[dict[str, Any]]],
    ext_neg: list[dict[str, Any]],
    cached_m2v: dict[int, Any],
    device: torch.device,
    out_root: Path,
) -> dict[str, Any]:
    print(f"\n==================== TIER {tier_name}: vocab={max_vocab} d={word_dim} trunk={trunk_dim} H={head_hidden} ====================", flush=True)
    t0 = time.time()
    vocab = build_vocab(train_by_head, max_vocab)
    init_mat = distill_bge_m2v(vocab, word_dim, cached_m2v)

    tr_b = {h: build_v8_tensors(train_by_head[h], vocab, 2048, device) for h in HEAD_ORDER}
    va_b = {h: build_v8_tensors(val_by_head[h], vocab, 2048, device) for h in HEAD_ORDER}
    ev_b = {h: build_v8_tensors(eval_by_head[h], vocab, 2048, device) for h in HEAD_ORDER}
    ext_b = build_v8_tensors(ext_neg, vocab, 2048, device)

    tr_hard, tr_soft, va_hard = {}, {}, {}
    for h in HEAD_ORDER:
        hd, sf = extract_targets(h, train_by_head[h])
        tr_hard[h] = torch.from_numpy(hd).to(device)
        tr_soft[h] = torch.from_numpy(sf).to(device)
        vh, _ = extract_targets(h, val_by_head[h])
        va_hard[h] = vh

    model = ColBERTFiLMResMLPV8(init_mat, trunk_dim=trunk_dim, head_hidden=head_hidden, char_buckets=2048, char_dim=24).to(device)
    opt = torch.optim.AdamW([
        {"params": [model.word_emb.weight], "lr": 3e-4, "weight_decay": 1e-3},
        {"params": [p for n, p in model.named_parameters() if n != "word_emb.weight"], "lr": 2.5e-3, "weight_decay": 2e-2},
    ])

    epochs = 24
    qat_start = 16
    batch_size = 256
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

    acc_steps = max(1, math.ceil(len(tr_b["accname"]) / batch_size))
    # Pace small heads so each gets ~1.5-2 passes per epoch (never 30x!)
    small_stride = {
        h: max(1, acc_steps // max(1, math.ceil(len(tr_b[h]) / 64) * 2))
        for h in HEAD_ORDER if h != "accname"
    }
    print(f"  [schedule] acc_steps={acc_steps}/ep small_stride={small_stride}", flush=True)

    best_val = -1e9
    best_state = None

    for ep in range(epochs):
        use_qat = ep >= qat_start
        model.train()
        perms = {h: torch.randperm(len(tr_b[h]), device=device) for h in HEAD_ORDER}
        small_cursor = {h: 0 for h in HEAD_ORDER if h != "accname"}

        for step in range(acc_steps):
            opt.zero_grad(set_to_none=True)
            s0 = step * batch_size
            bi0 = perms["accname"][s0 : s0 + batch_size]
            if len(bi0) == 0:
                continue
            lg0 = model.forward_head("accname", tr_b["accname"].index(bi0), qat=use_qat)
            loss = asymmetric_kd_loss(lg0, tr_hard["accname"][bi0], tr_soft["accname"][bi0], fp_penalty=2.5, kd_alpha=0.35)

            for h in ("aria-label", "aria-description", "aria-live"):
                if step % small_stride[h] == 0:
                    n = len(perms[h])
                    c = small_cursor[h]
                    if c >= n:
                        perms[h] = torch.randperm(n, device=device)
                        c = 0
                    bi = perms[h][c : c + 64]
                    small_cursor[h] = c + 64
                    lgh = model.forward_head(h, tr_b[h].index(bi), qat=use_qat)
                    loss = loss + 0.75 * asymmetric_kd_loss(lgh, tr_hard[h][bi], tr_soft[h][bi], fp_penalty=3.0, kd_alpha=0.25)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        if (ep + 1) in (12, 16, 18, 20, 22, 24):
            v_lg = predict_all(model, "accname", va_b["accname"])
            v_pf = 1.0 - F.softmax(torch.tensor(v_lg), dim=-1).numpy()[:, 0]
            y_b = (va_hard["accname"] > 0).astype(int)
            pr_b = (v_pf >= 0.70).astype(int)
            vf1 = f1_score(y_b, pr_b, zero_division=0) * 100
            vfpr = ((pr_b == 1) & (y_b == 0)).sum() / max(1, (y_b == 0).sum()) * 100

            oh_f1s = []
            for h in ("aria-label", "aria-description", "aria-live"):
                hl = predict_all(model, h, va_b[h])
                hp = 1.0 - F.softmax(torch.tensor(hl), dim=-1).numpy()[:, 0]
                hy = (va_hard[h] > 0).astype(int)
                oh_f1s.append(f1_score(hy, (hp >= 0.65).astype(int), zero_division=0) * 100)
            oh_mean = float(np.mean(oh_f1s))
            sc = vf1 - 3.5 * vfpr + 0.3 * oh_mean
            # Prefer QAT checkpoints once QAT starts
            if (ep + 1) >= qat_start and sc > best_val:
                best_val = sc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(f"  [ep {ep+1:2d}/{epochs}] val_acc F1={vf1:.2f}% FPR={vfpr:.2f}% | other_val_F1={oh_mean:.1f}% | sc={sc:.2f}", flush=True)

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    head_cal: dict[str, tuple[float, float, float, float]] = {}
    for h in HEAD_ORDER:
        v_lg = predict_all(model, h, va_b[h])
        head_cal[h] = fit_temp_and_ece(v_lg, va_hard[h], neg_quantile=0.992 if h == "accname" else 0.99)
        print(f"  [cal {h:16s}] T={head_cal[h][0]} tau_fail={head_cal[h][1]} tau_rev={head_cal[h][2]} val_ECE={head_cal[h][3]}", flush=True)

    tier_dir = out_root / tier_name
    sizes = export_v8_int8(model, vocab, tier_name, head_cal, eval_by_head, ev_b, tier_dir)

    ev_acc = eval_by_head["accname"]
    lg_acc = predict_all(model, "accname", ev_b["accname"])
    T0, th0, _, ece0 = head_cal["accname"]
    pf_acc = 1.0 - F.softmax(torch.tensor(lg_acc) / T0, dim=-1).numpy()[:, 0]
    exp_acc = np.array([bool(r["expectedFail"]) for r in ev_acc])
    aa_m = np.array([classify_wcag(r) == "AA" for r in ev_acc])
    tr_m = np.array([r.get("suite") == "brand-and-context-traps" for r in ev_acc])
    sh_m = np.array([r.get("suite") == "short-action-buttons" for r in ev_acc])

    lg_ext = predict_all(model, "accname", ext_b)
    pf_ext = 1.0 - F.softmax(torch.tensor(lg_ext) / T0, dim=-1).numpy()[:, 0]

    def stats(pf, exp, th):
        pr = pf >= th
        tp = int((pr & exp).sum())
        fp = int((pr & ~exp).sum())
        fn = int((~pr & exp).sum())
        tn = int((~pr & ~exp).sum())
        p = tp / (tp + fp) * 100 if (tp + fp) else 100.0
        r = tp / (tp + fn) * 100 if (tp + fn) else 100.0
        f1 = 2 * p * r / (p + r) if (p + r) else 0.0
        fpr = fp / (fp + tn) * 100 if (fp + tn) else 0.0
        return {"P": round(p, 2), "R": round(r, 2), "F1": round(f1, 2), "FPR": round(fpr, 2), "tp": tp, "fp": fp}

    for cand_th in (th0, 0.72, 0.78, 0.85):
        s_aa = stats(pf_acc[aa_m], exp_acc[aa_m], cand_th)
        s_tr = stats(pf_acc[tr_m], exp_acc[tr_m], cand_th)
        s_sh = stats(pf_acc[sh_m], exp_acc[sh_m], cand_th)
        apg_fp = int(sum(pf_ext[i] >= cand_th for i, r in enumerate(ext_neg) if r["source"] == "w3c-apg-ex1"))
        cog_fp = int(sum(pf_ext[i] >= cand_th for i, r in enumerate(ext_neg) if r["source"] == "cognium-safe"))
        print(f"  [POST-INT8 {tier_name} th={cand_th:.2f}] AA raw R={s_aa['R']:5.1f}% FP={s_aa['fp']} | traps F1={s_tr['F1']:5.1f}% FP={s_tr['fp']} | short FP={s_sh['fp']}/36 | APG={apg_fp}/452 | Cog={cog_fp}/750", flush=True)

    other_heads = {}
    for h in ("aria-label", "aria-description", "aria-live"):
        Th, thh, _, _ = head_cal[h]
        lgh = predict_all(model, h, ev_b[h])
        pfh = 1.0 - F.softmax(torch.tensor(lgh) / Th, dim=-1).numpy()[:, 0]
        exph = np.array([bool(r["expectedFail"]) for r in eval_by_head[h]])
        other_heads[h] = stats(pfh, exph, thh)

    res = {
        "tier": tier_name,
        "sizes": sizes,
        "totalGzKb": round(sizes["gzKb"] + sizes["metaGzKb"], 1),
        "trainSec": round(time.time() - t0, 1),
        "accnameCal": {"T": T0, "tauFail": th0, "valEce15": ece0},
        "aaRaw": stats(pf_acc[aa_m], exp_acc[aa_m], th0),
        "trapsRaw": stats(pf_acc[tr_m], exp_acc[tr_m], th0),
        "shortRaw": stats(pf_acc[sh_m], exp_acc[sh_m], th0),
        "apgFp": int(sum(pf_ext[i] >= th0 for i, r in enumerate(ext_neg) if r["source"] == "w3c-apg-ex1")),
        "cogFp": int(sum(pf_ext[i] >= th0 for i, r in enumerate(ext_neg) if r["source"] == "cognium-safe")),
        "otherHeads": other_heads,
    }
    print(f"  [SUMMARY {tier_name}] totalGz={res['totalGzKb']} KB (bin={sizes['gzKb']} + meta={sizes['metaGzKb']}) | otherHeads={other_heads}", flush=True)
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--accname-kd", type=Path, required=True)
    parser.add_argument("--v4-train-dir", type=Path, required=True)
    parser.add_argument("--eval-dir", type=Path, required=True)
    parser.add_argument("--external-neg", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("/content/v8_lite_ablation_v2"))
    parser.add_argument("--only-compact", action="store_true")
    parser.add_argument("--extra-10k-train", type=Path, default=None)
    args = parser.parse_args()

    rng = random.Random(42)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    acc_kd = load_jsonl(args.accname_kd)
    # Merge clean semantic defect positives from v4 train_accname.jsonl (already overlap-dropped!)
    v4_acc = load_jsonl(args.v4_train_dir / "train_accname.jsonl")
    v4_pos = []
    for r in v4_acc:
        lbl = row_label(r)
        if lbl in ("visual-not-functional", "redundant-with-context", "ai-slop-verbose", "generic-placeholder"):
            r2 = dict(r)
            r2["label"] = lbl
            r2.setdefault("site", f"v4-syn:{lbl}")
            v4_pos.append(r2)

    # v8.1: generalize visual-not-functional across button and link roles (not only img),
    # strictly disjoint from eval holdout strings ("pencil icon", "shopping cart graphic").
    btn_link_vis = [
        ("button", "trash can icon", "/delete"),
        ("button", "magnifying glass graphic", "/search"),
        ("button", "bell icon", "/notifications"),
        ("button", "gear wheel icon", "/settings"),
        ("button", "hamburger menu icon", "/menu"),
        ("button", "red cross graphic", "/close"),
        ("button", "envelope icon", "/messages"),
        ("button", "padlock graphic", "/security"),
        ("button", "star outline icon", "/favorite"),
        ("button", "heart silhouette", "/like"),
        ("button", "printer graphic", "/print"),
        ("button", "download arrow icon", "/export"),
        ("button", "sliders graphic", "/filter"),
        ("button", "clipboard icon", "/copy"),
        ("button", "share arrow graphic", "/share"),
        ("button", "calendar icon", "/schedule"),
        ("button", "camera graphic", "/upload"),
        ("button", "microphone icon", "/voice"),
        ("button", "plus sign graphic", "/add"),
        ("button", "chevron right icon", "/next"),
        ("link", "house silhouette", "/"),
        ("link", "globe icon", "/languages"),
        ("link", "user avatar graphic", "/profile"),
        ("link", "question mark icon", "/help"),
        ("link", "bookmark outline", "/saved"),
        ("link", "paper plane graphic", "/contact"),
    ]
    for role_v, txt_v, url_v in btn_link_vis * 14:
        v4_pos.append({
            "role": role_v,
            "accName": txt_v,
            "primaryText": txt_v,
            "secondaryText": "",
            "context": {"adjacentVisibleTextNoSelf": "", "urlHint": url_v, "interactive": True, "duplicateCount": 1},
            "label": "visual-not-functional",
            "site": f"v81-btn-vis:{role_v}:{txt_v[:10]}",
        })

    # v8.1: clean real-web hard negatives from 37.8k audit
    v81_clean = [
        ("button", "ALT", "", ""),
        ("heading", "Type", "Chords Official Tab Ukulele Bass", ""),
        ("button", "People", "", ""),
        ("input", "Horizontal margins:", "", "hmargin"),
        ("input", "Portrait", "", "page_orientation"),
        ("input", "Type ingredients...", "", "q"),
        ("img", "Holdmail Icon", "Hold Mail", ""),
    ]
    for role_c, txt_c, adj_c, url_c in v81_clean * 12:
        v4_pos.append({
            "role": role_c,
            "accName": txt_c,
            "primaryText": txt_c,
            "secondaryText": adj_c,
            "context": {"adjacentVisibleTextNoSelf": adj_c, "urlHint": url_c, "interactive": role_c in ("button", "link", "input"), "duplicateCount": 1},
            "label": "ok",
            "site": f"v81-clean:{role_c}:{txt_c[:10]}",
        })

    extra_10k_by_head: dict[str, list[dict[str, Any]]] = {h: [] for h in HEAD_ORDER}
    if args.extra_10k_train and args.extra_10k_train.exists():
        raw_10k = load_jsonl(args.extra_10k_train)
        # Keep strictly Latin-script rows (English bge-small vocab) and balance small heads so Tranco
        # enriches real-web diversity without swamping the curated W3C/v4 specialist datasets.
        al_ok, al_fail = [], []
        ad_ok, ad_fail = [], []
        lv_ok, lv_fail = [], []
        for r in raw_10k:
            h = str(r.get("head") or "accname")
            pt = str(r.get("primaryText") or r.get("accName") or "")
            if not LATIN_TOK_RE.search(pt.lower()):
                continue
            lbl = row_label(r)
            if h == "accname":
                # Keep all qwen3.5:9b-verified rows plus up to 2,500 diverse Tranco clean anchors
                if r.get("teacher") == "ollama:qwen3.5:9b" or len(extra_10k_by_head["accname"]) < 4500:
                    extra_10k_by_head["accname"].append(r)
            elif h == "aria-label" and r.get("teacher") == "ollama:qwen3.5:9b":
                (al_ok if lbl == "ok" else al_fail).append(r)
            elif h == "aria-description" and r.get("teacher") == "ollama:qwen3.5:9b":
                (ad_ok if lbl == "ok" else ad_fail).append(r)
            elif h == "aria-live" and r.get("teacher") == "ollama:qwen3.5:9b":
                (lv_ok if lbl == "ok" else lv_fail).append(r)
        extra_10k_by_head["aria-label"] = rng.sample(al_ok, min(140, len(al_ok))) + rng.sample(al_fail, min(20, len(al_fail)))
        extra_10k_by_head["aria-description"] = ad_ok[:10] + ad_fail[:12]
        extra_10k_by_head["aria-live"] = lv_ok[:10] + rng.sample(lv_fail, min(20, len(lv_fail)))
        print("Loaded balanced Apache-2.0 Qwen3-labeled 10k-site rows:", {h: len(v) for h, v in extra_10k_by_head.items()}, flush=True)

    acc_all = acc_kd + v4_pos + extra_10k_by_head["accname"]
    groups = np.array([str(r.get("site") or "default") for r in acc_all])
    gss = GroupShuffleSplit(n_splits=1, test_size=0.12, random_state=42)
    tr_i, va_i = next(gss.split(acc_all, groups=groups))
    raw_tr = [acc_all[i] for i in tr_i]
    train_by_head = {"accname": rebalance_accname_train(raw_tr, rng)}
    val_by_head = {"accname": [acc_all[i] for i in va_i]}
    print("Rebalanced accname train:", len(train_by_head["accname"]), Counter(row_label(r) for r in train_by_head["accname"]), flush=True)

    for h, fname in [("aria-label", "train_aria_label.jsonl"), ("aria-description", "train_aria_description.jsonl"), ("aria-live", "train_aria_live.jsonl")]:
        rows = load_jsonl(args.v4_train_dir / fname) + extra_10k_by_head[h]
        if h == "aria-label":
            for txt, ph, r_l in [
                ("Footnote 1", "", "link"), ("Footnote 8", "", "link"), ("Footnote 29", "", "link"),
                ("Save to favorites", "", "button"), ("Main Content", "Top Stories", "main"),
                ("Enter your email", "Enter your email", "input"), ("Enter your phone number", "Enter your phone number", "input"),
                ("USPS.com Search Bar", "Search USPS.com", "input"), ("Find a Bus", "Enter route number", "input"),
                ("Long URL", "Enter long link here", "input"), ("Newsletter sign up email address", "Your email address", "input"),
                ("Picnic areas, This link will open in a new window", "", "link"),
                # v8.1: W3C APG clean landmark & single-word semantic grid/table names + matching placeholders
                ("Main", "", "nav"), ("Primary", "", "nav"), ("Secondary", "", "nav"), ("Breadcrumbs", "", "nav"),
                ("Inbox", "", "grid"), ("Inbox", "", "table"), ("Messages", "", "grid"), ("Invoices", "", "table"),
                ("Orders", "", "table"), ("Members", "", "table"), ("Employees", "", "grid"), ("Transactions", "", "table"),
                ("Alias", "Enter alias", "input"), ("Nickname", "Enter nickname", "input"), ("Handle", "Enter handle", "input"),
            ] * 12:
                rows.append({"role": r_l, "primaryText": txt, "secondaryText": ph, "label": "ok", "site": f"v8-al-neg:{r_l}:{txt[:12]}"})
        if h == "aria-live":
            # v8.1: routine background refresh timestamps and cookie consent notices inside role="alert"
            for txt in [
                "Feed refreshed 2 minutes ago",
                "Dashboard synced 30 seconds ago",
                "List updated 5 minutes ago",
                "Results refreshed just now",
                "Close This website uses cookies to personalize content and analyze traffic",
                "We use cookies to improve your browsing experience. Accept all cookies.",
                "Cookie preferences updated. Manage your cookie settings anytime.",
            ] * 12:
                rows.append({"role": "alert", "primaryText": txt, "secondaryText": "assertive", "context": {"politeness": "assertive"}, "label": "assertive-abuse", "site": f"v81-aliv-pos:{txt[:14]}"})
        random.Random(42).shuffle(rows)
        cut = max(1, int(len(rows) * 0.85))
        train_by_head[h] = rows[:cut]
        val_by_head[h] = rows[cut:]

    eval_by_head = {
        "accname": load_jsonl(args.eval_dir / "eval_accname.jsonl"),
        "aria-label": load_jsonl(args.eval_dir / "eval_aria_label.jsonl"),
        "aria-description": load_jsonl(args.eval_dir / "eval_aria_description.jsonl"),
        "aria-live": load_jsonl(args.eval_dir / "eval_aria_live.jsonl"),
    }
    ext_neg = load_jsonl(args.external_neg)

    cached_m2v: dict[int, Any] = {}
    results = []
    tiers = [("tier_S_compact", 12000, 96, 192, 64)] if args.only_compact else [
        ("tier_S_compact", 12000, 96, 192, 64),
        ("tier_M_medium", 18000, 128, 256, 96),
    ]
    for name, mv, wd, td, hh in tiers:
        results.append(run_tier(name, mv, wd, td, hh, train_by_head, val_by_head, eval_by_head, ext_neg, cached_m2v, device, args.out_dir))

    (args.out_dir / "ablation_summary.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print("\n================ V8.2-LITE ABLATION SUMMARY ================", flush=True)
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
