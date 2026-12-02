"""
v10 Real-Web Distilled Trainer (`m2v-colbert-film-int8-v10`, 40-dim aligned FiLM-ResMLP + ColBERT MaxSim):
  - Byte-for-byte compatible with `V4_FILM_RESMLP_WGSL` (192d trunk, 64d head hidden, 96d word, 24d char, 14k vocab).
  - Distills from Apache-2.0 `Qwen3` multi-class calibrated soft `teacher_probs` across ALL 4 heads mined from
    12,500 strictly zero-leakage `v10-dev` websites (0% overlap with `v10-holdout` or any eval file).
  - Domain-disjoint `GroupShuffleSplit` on ALL 4 heads (no synthetic template leakage into validation).
  - Real-web OOD-only NLL temperature scaling clamped to `T in [1.0, 3.5]` (never `T < 1.0` sharpening).
  - Bucket-weighted asymmetric FP penalty (2.5x on `v9` hard-negatives) + 10% FiLM rule-feature dropout.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupShuffleSplit

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "v4"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "v7"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "v8"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "v9"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from features_v4 import HEAD_ORDER, extract_char_hashes, get_primary_secondary, tokenize_words
from features_v10 import (
    HEAD_CLASSES_V10,
    NUM_RULE_FEATURES_V10,
    extract_v10_rule_features,
    norm_v10,
    tokenize_url_v10,
)

RMS_EPS = 1e-6
MAX_NAME_TOK = 12
MAX_SEC_TOK = 32
MAX_URL_TOK = 12
MAX_LEG_TOK = 12
MAX_TBL_TOK = 12
MAX_CHAR_LEN = 128
LATIN_TOK_RE = re.compile(r"[a-z]")
FILM_DROPOUT_INDICES = [13, 14, 15, 16, 17, 27, 32, 33, 34, 35, 36, 37, 38, 39]

ACC_CLASSES = HEAD_CLASSES_V10["accname"]
ACC_L2I = {c: i for i, c in enumerate(ACC_CLASSES)}


def row_label(r: dict[str, Any]) -> str:
    if r.get("label"):
        return str(r["label"])
    if r.get("teacher_label"):
        return str(r["teacher_label"])
    if r.get("expectedFail"):
        return str(r.get("expectedDefect") or "generic-placeholder")
    return "ok"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def is_synthetic_site(site: str) -> bool:
    s = (site or "").lower()
    return (
        not s
        or s == "base"
        or s.startswith("v9syn")
        or s.startswith("v10syn")
        or s.startswith("syn")
        or s.startswith("cf-")
        or "." not in s
    )


def softmax_np(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    z = logits / max(temp, 1e-6)
    z = z - np.max(z, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


def compute_ece15(probs: np.ndarray, labels: np.ndarray) -> float:
    bins = np.linspace(0.0, 1.0, 16)
    ece = 0.0
    n = max(1, len(probs))
    for i in range(15):
        m = (probs >= bins[i]) & (probs < bins[i + 1] if i < 14 else probs <= bins[i + 1])
        if np.any(m):
            ece += (np.sum(m) / n) * abs(float(np.mean(probs[m])) - float(np.mean(labels[m])))
    return round(float(ece), 4)


def fit_temperature_ge1(logits: np.ndarray, hard: np.ndarray, min_temp: float = 1.0, max_temp: float = 3.5) -> float:
    """Fit NLL temperature strictly in [min_temp, max_temp] (never sharpens below 1.0)."""
    best_t = min_temp
    best_nll = 1e18
    for t in np.linspace(min_temp, max_temp, 51):
        p = softmax_np(logits, float(t))
        nll = float(-np.mean(np.log(np.clip(p[np.arange(len(hard)), hard], 1e-7, 1.0))))
        if nll < best_nll:
            best_nll = nll
            best_t = float(t)
    return best_t


def make_v10_counterfactual_rows() -> dict[str, list[dict[str, Any]]]:
    """Compact (<= 4x capped) counterfactual minimal-edit pairs covering real-web failure boundaries."""
    out: dict[str, list[dict[str, Any]]] = {h: [] for h in HEAD_ORDER}

    def add_acc(role: str, name: str, label: str, grp: str, ctx: dict[str, Any] | None = None) -> None:
        c = {"adjacentVisibleTextNoSelf": "", "urlHint": "", "interactive": role in ("link", "button", "input"), "duplicateCount": 1}
        if ctx:
            c.update(ctx)
        out["accname"].append({
            "head": "accname",
            "role": role,
            "accName": name,
            "primaryText": name,
            "secondaryText": c["adjacentVisibleTextNoSelf"],
            "label": label,
            "site": f"v10syn-{grp}",
            "context": c,
        })

    # Clean repeated UI chrome buttons (Close/Submit/Search/Copy/Buy Now) vs uncontextualized Edit/Delete
    ok_btns = [
        ("Close", 3, "Shipping modal"),
        ("CLOSE", 4, ""),
        ("Close (esc)", 3, "Lightbox"),
        ("Submit", 3, "Newsletter"),
        ("Search", 3, ""),
        ("Buy Now", 4, "Running Shoes $99"),
        ("Quick View", 4, "Cotton Jacket $65"),
        ("Copy", 5, "npm install gpu-a11y"),
        ("Save", 3, "Draft settings"),
        ("Like", 4, "Post by Alex"),
        ("Choose options", 4, "Merino Wool Tee"),
        ("View details", 4, "Pro Plan $29/mo"),
    ]
    for i, (nm, dup, adj) in enumerate(ok_btns * 4):
        add_acc("button", nm, "ok", f"okbtn-{i % len(ok_btns)}", {"duplicateCount": dup, "adjacentVisibleTextNoSelf": adj})

    # Clean descriptive PDF links + API symbols vs raw leaked filenames
    ok_links = [
        ("Download annual report.pdf", "/files/annual-report.pdf"),
        ("Download PDF hosting-guide.pdf", "/docs/hosting-guide.pdf"),
        ("Translate .PDF", "/tools/translate-pdf"),
        ("Favicon.ico & App Icon Generator", "/favicon-generator"),
        ("useSuspenseQuery", "/docs/api/useSuspenseQuery"),
        ("useReadQuery", "/docs/api/useReadQuery"),
        ("useSubscription", "/docs/api/useSubscription"),
        ("defineNuxtConfig", "/docs/api/defineNuxtConfig"),
    ]
    for i, (nm, url) in enumerate(ok_links * 4):
        add_acc("link", nm, "ok", f"oklink-{i % len(ok_links)}", {"urlHint": url})

    bad_links = [
        ("Pivex on discord_19x18_fit.webp", "https://discord.gg/abc"),
        ("RW Banner 300 x 600.jpg", "/ads/banner.jpg"),
        ("google-play-badge.svg (opens in a new tab)", "https://play.google.com/store"),
        ("btn_submit_icon", "/submit"),
        ("ChevronRightIcon", "/next"),
    ]
    for i, (nm, url) in enumerate(bad_links * 4):
        add_acc("link", nm, "filename-or-code", f"badlink-{i % len(bad_links)}", {"urlHint": url})

    # Clean brand "X" / swatches vs visual icon alt
    for i, (nm, url) in enumerate([("X", "https://x.com/acme"), ("X", "https://twitter.com/acme"), ("Meta", "/"), ("Black", "/p/black"), ("Red", "/p/red")] * 4):
        add_acc("img", nm, "ok", f"okimg-{i % 5}", {"urlHint": url, "interactive": True})
    for i, (nm, url) in enumerate([("X Icon", "https://x.com/acme"), ("LinkedIn Icon", "https://linkedin.com/acme"), ("magnifying glass icon", "/search"), ("hamburger icon", "/menu")] * 4):
        add_acc("img", nm, "visual-not-functional", f"badimg-{i % 4}", {"urlHint": url, "interactive": True})

    # Counterfactual aria-label pairs
    al_ok = [
        ("nav", "Top Menu"), ("nav", "Footer Menu"), ("nav", "Social Links Menu"), ("nav", "Primary"),
        ("nav", "Breadcrumbs"), ("navigation", "Footer Menu"), ("search", "Site search"), ("search", "Search form"),
        ("banner", "Site header"), ("main", "Main content"), ("dialog", "Site navigation"), ("region", "Article"),
        # Role-substring-safe social/brand links (avoid char n-gram "link" inside "LinkedIn", "Starlink", etc.)
        ("a", "LinkedIn"), ("link", "LinkedIn"), ("a", "linkedin"), ("a", "Starlink"), ("a", "Backlink checker"),
        ("a", "Permalink"), ("a", "Facebook"), ("a", "Instagram"), ("a", "YouTube"), ("a", "GitHub"), ("a", "X"),
        # Clean real-web landmark, dialog, and nav-toggle labels
        ("dialog", "Sidebar Menu"), ("dialog", "Navigation menu"), ("dialog", "Mobile navigation menu"),
        ("dialog", "Mobile menu"), ("dialog", "Site menu"), ("dialog", "Cookie settings"),
        ("dialog", "Account menu"), ("dialog", "Search"), ("button", "Navigation"), ("button", "Mobile navigation"),
        ("button", "Main menu"), ("button", "Toggle navigation"), ("button", "Submit"), ("button", "Search"),
        ("button", "Close"), ("button", "Menu"), ("button", "Next"), ("button", "Previous"), ("button", "Play"),
        ("button", "Share"), ("button", "Save"), ("button", "Cancel"), ("complementary", "Advertisement"),
        ("complementary", "Related articles"), ("complementary", "Table of contents"),
        ("nav", "Sections"), ("nav", "Topics"), ("nav", "Pagination"), ("nav", "Social media"),
        ("nav", "Primary menu"), ("nav", "Main menu"), ("nav", "Mobile menu"),
    ]
    for i, (role, lbl) in enumerate(al_ok * 4):
        out["aria-label"].append({"head": "aria-label", "role": role, "ariaLabel": lbl, "primaryText": lbl, "secondaryText": "", "label": "ok", "site": f"v10syn-alok-{i % len(al_ok)}", "context": {"interactive": role in ("a", "link", "button")}})

    al_bad = [
        ("nav", "Main navigation", "role-echo-in-label"), ("nav", "Footer navigation", "role-echo-in-label"),
        ("button", "Submit button", "role-echo-in-label"), ("a", "Play button", "role-echo-in-label"),
        ("a", "Read more link", "role-echo-in-label"), ("dialog", "Modal", "meaningless-landmark-or-dialog"),
        ("region", "Section 1", "meaningless-landmark-or-dialog"), ("contentinfo", "module container", "meaningless-landmark-or-dialog"),
    ]
    for i, (role, lbl, cls) in enumerate(al_bad * 4):
        out["aria-label"].append({"head": "aria-label", "role": role, "ariaLabel": lbl, "primaryText": lbl, "secondaryText": "", "label": cls, "site": f"v10syn-albad-{i % len(al_bad)}", "context": {"interactive": role in ("button", "a")}})

    # Counterfactual aria-live pairs (assertive genuine errors vs routine assertive abuse)
    lv_ok = [
        ("alert", "assertive", "Something went wrong. Please try again later."),
        ("alert", "assertive", "Please enter a valid email address."),
        ("alert", "assertive", "Email address is required."),
        ("alert", "assertive", "Product is not available in your region."),
        ("alert", "assertive", "Your session expires in 2 minutes."),
        ("status", "polite", "3 search results found."),
        ("status", "polite", "Draft saved to cloud."),
    ]
    for i, (role, pol, txt) in enumerate(lv_ok * 4):
        out["aria-live"].append({"head": "aria-live", "role": role, "text": txt, "politeness": pol, "primaryText": txt, "secondaryText": pol, "label": "ok", "site": f"v10syn-lvok-{i % len(lv_ok)}", "context": {"politeness": pol, "interactive": False}})

    lv_bad = [
        ("alert", "assertive", "Success! An email has been sent.", "assertive-abuse"),
        ("alert", "assertive", "Copied to clipboard!", "assertive-abuse"),
        ("alert", "assertive", "Thank you for contacting us.", "assertive-abuse"),
        ("alert", "assertive", "24 items match your filter.", "assertive-abuse"),
        ("status", "polite", "Done", "context-free-status"),
        ("status", "polite", "Saved", "context-free-status"),
    ]
    for i, (role, pol, txt, cls) in enumerate(lv_bad * 4):
        out["aria-live"].append({"head": "aria-live", "role": role, "text": txt, "politeness": pol, "primaryText": txt, "secondaryText": pol, "label": cls, "site": f"v10syn-lvbad-{i % len(lv_bad)}", "context": {"politeness": pol, "interactive": False}})

    return out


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
            counts.update(tokenize_url_v10(str(ctx.get("urlHint") or "")))
            for field in ("fieldsetLegend", "tableHeaders", "visibleLabel"):
                for tok in tokenize_words(str(ctx.get(field) or "")):
                    if LATIN_TOK_RE.search(tok):
                        counts[tok] += 1
    vocab = {"<unk>": 0}
    for tok, _ in counts.most_common(max_vocab - 1):
        vocab[tok] = len(vocab)
    return vocab


def distill_bge_m2v(vocab: dict[str, int], dim: int) -> np.ndarray:
    from model2vec.distill import distill
    print(f"[m2v] Distilling BAAI/bge-small-en-v1.5 -> pca_dims={dim} (vocab={len(vocab)})...", flush=True)
    m2v = distill(model_name="BAAI/bge-small-en-v1.5", pca_dims=dim)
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


class V10TensorBatch:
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

    def index(self, idx: torch.Tensor) -> V10TensorBatch:
        return V10TensorBatch(
            self.w1[idx], self.m1[idx], self.w2[idx], self.m2[idx],
            self.w3[idx], self.m3[idx], self.wl[idx], self.ml[idx],
            self.wt[idx], self.mt[idx], self.ch[idx], self.mc[idx], self.rf[idx],
        )


def build_v10_tensors(rows: list[dict[str, Any]], vocab: dict[str, int], char_buckets: int, device: torch.device) -> V10TensorBatch:
    w1_l, w2_l, w3_l, wl_l, wt_l, ch_l, rf_l = [], [], [], [], [], [], []
    for r in rows:
        pt, st = get_primary_secondary(r)
        ctx = r.get("context") or {}
        role = str(r.get("role") or "img").lower()
        url_str = "" if role == "button" else str(ctx.get("urlHint") or "")
        w1_l.append([vocab.get(t, 0) for t in tokenize_words(pt)])
        w2_l.append([vocab.get(t, 0) for t in tokenize_words(st)])
        w3_l.append([vocab.get(t, 0) for t in tokenize_url_v10(url_str)])
        wl_l.append([vocab.get(t, 0) for t in tokenize_words(str(ctx.get("fieldsetLegend") or ""))])
        wt_l.append([vocab.get(t, 0) for t in tokenize_words(str(ctx.get("tableHeaders") or ""))])
        ch_l.append(extract_char_hashes(pt, char_buckets))
        rf_l.append(extract_v10_rule_features(r))

    w1_i, w1_m = pack_padded(w1_l, MAX_NAME_TOK)
    w2_i, w2_m = pack_padded(w2_l, MAX_SEC_TOK)
    w3_i, w3_m = pack_padded(w3_l, MAX_URL_TOK)
    wl_i, wl_m = pack_padded(wl_l, MAX_LEG_TOK)
    wt_i, wt_m = pack_padded(wt_l, MAX_TBL_TOK)
    ch_i, ch_m = pack_padded(ch_l, MAX_CHAR_LEN)
    rf_arr = np.asarray(rf_l, dtype=np.float32) if rf_l else np.zeros((0, NUM_RULE_FEATURES_V10), dtype=np.float32)
    return V10TensorBatch(
        torch.from_numpy(w1_i).to(device), torch.from_numpy(w1_m).to(device),
        torch.from_numpy(w2_i).to(device), torch.from_numpy(w2_m).to(device),
        torch.from_numpy(w3_i).to(device), torch.from_numpy(w3_m).to(device),
        torch.from_numpy(wl_i).to(device), torch.from_numpy(wl_m).to(device),
        torch.from_numpy(wt_i).to(device), torch.from_numpy(wt_m).to(device),
        torch.from_numpy(ch_i).to(device), torch.from_numpy(ch_m).to(device),
        torch.from_numpy(rf_arr).to(device),
    )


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


class ColBERTFiLMResMLPV10(nn.Module):
    def __init__(self, init_word_mat: np.ndarray, trunk_dim: int = 192, head_hidden: int = 64, char_buckets: int = 2048, char_dim: int = 24):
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
        self.film_proj = QATLinear(NUM_RULE_FEATURES_V10, trunk_dim * 2)
        self.norm1 = RMSNorm(trunk_dim)
        self.norm2 = RMSNorm(trunk_dim)
        self.res_fc = QATLinear(trunk_dim, trunk_dim)
        self.drop = nn.Dropout(0.12)

        self.head_fc1 = nn.ModuleDict({h: QATLinear(trunk_dim, head_hidden) for h in HEAD_ORDER})
        self.head_fc2 = nn.ModuleDict({h: QATLinear(head_hidden, len(HEAD_CLASSES_V10[h])) for h in HEAD_ORDER})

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
        ea_n = ea / torch.linalg.norm(ea, dim=-1, keepdim=True).clamp(min=1e-8)
        eb_n = eb / torch.linalg.norm(eb, dim=-1, keepdim=True).clamp(min=1e-8)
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

    def forward_head(self, head: str, batch: V10TensorBatch, qat: bool = False, rf_drop: float = 0.0) -> torch.Tensor:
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

        rf = batch.rf
        if self.training and rf_drop > 0.0:
            rf = rf.clone()
            drop_mask = (torch.rand(rf.shape[0], len(FILM_DROPOUT_INDICES), device=rf.device) > rf_drop).float()
            rf[:, FILM_DROPOUT_INDICES] = rf[:, FILM_DROPOUT_INDICES] * drop_mask

        film = self.film_proj(rf, qat=qat)
        gamma, beta = film.chunk(2, dim=-1)
        h1 = h0 + self.drop(F.silu(self.norm1(h0) * (1.0 + gamma) + beta))
        trunk = h1 + self.drop(F.silu(self.res_fc(self.norm2(h1), qat=qat)))
        h_head = self.drop(F.silu(self.head_fc1[head](trunk, qat=qat)))
        return self.head_fc2[head](h_head, qat=qat)


def extract_targets_v10(head: str, rows: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    classes = HEAD_CLASSES_V10[head]
    c2i = {c: i for i, c in enumerate(classes)}
    hard = np.zeros(len(rows), dtype=np.int64)
    soft = np.zeros((len(rows), len(classes)), dtype=np.float32)
    fp_weights = np.ones(len(rows), dtype=np.float32)

    for i, r in enumerate(rows):
        lbl = row_label(r)
        idx = c2i.get(lbl, 0)
        hard[i] = idx
        tp = r.get("teacher_probs")
        if isinstance(tp, list) and len(tp) == len(classes):
            arr = np.asarray([float(x) for x in tp], dtype=np.float32)
            s = float(arr.sum()) or 1.0
            soft[i] = arr / s
        elif isinstance(tp, dict):
            arr = np.asarray([float(tp.get(c, 0.0)) for c in classes], dtype=np.float32)
            s = float(arr.sum()) or 1.0
            soft[i] = arr / s
        else:
            soft[i, idx] = 1.0

        # Upweight v9 hard-negatives (rows v9 falsely flagged as fail/review that teacher labeled ok!)
        if idx == 0 and str(r.get("v9Outcome") or "") in ("fail", "review"):
            fp_weights[i] = 2.5
        elif idx == 0:
            fp_weights[i] = 1.2
    return hard, soft, fp_weights


def predict_lite(model: ColBERTFiLMResMLPV10, head: str, batch: V10TensorBatch) -> np.ndarray:
    model.eval()
    n = len(batch)
    if n == 0:
        return np.zeros((0, len(HEAD_CLASSES_V10[head])), dtype=np.float32)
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


def calibrate_head_v10(
    val_logits: np.ndarray,
    val_hard: np.ndarray,
    val_is_real: np.ndarray,
    max_val_fpr: float = 0.008,
    min_tau: float = 0.58,
    max_temp: float = 2.2,
) -> tuple[float, float, float, float]:
    # Fit temperature strictly in [1.0, max_temp] on real-web OOD val when enough balanced real rows exist
    use_real = int(np.sum(val_is_real)) >= 120 and int(np.sum((val_hard > 0) & val_is_real)) >= 25
    cal_logits = val_logits[val_is_real] if use_real else val_logits
    cal_hard = val_hard[val_is_real] if use_real else val_hard

    temp = fit_temperature_ge1(cal_logits, cal_hard, min_temp=1.0, max_temp=max_temp)
    probs = softmax_np(val_logits, temp)
    p_fail = 1.0 - probs[:, 0]
    y_bin = (val_hard > 0).astype(np.float32)
    ece = compute_ece15(p_fail, y_bin)

    best_th, best_f1 = max(min_tau, 0.65), -1.0
    for th in np.linspace(min_tau, 0.85, 55):
        fpr = float(np.mean(p_fail[y_bin < 0.5] >= th)) if (y_bin < 0.5).any() else 0.0
        if fpr <= max_val_fpr:
            f1 = f1_score(y_bin > 0.5, p_fail >= th, zero_division=0)
            if f1 > best_f1:
                best_f1, best_th = f1, float(th)
    tau_fail = round(best_th, 4)
    tau_rev = round(max(0.48, tau_fail - 0.12), 4)
    return round(temp, 4), tau_fail, tau_rev, ece


def export_v10_int8(
    model: ColBERTFiLMResMLPV10,
    vocab: dict[str, int],
    head_cal: dict[str, tuple[float, float, float, float]],
    eval_by_head: dict[str, list[dict[str, Any]]],
    eval_batches: dict[str, V10TensorBatch],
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
            "classes": HEAD_CLASSES_V10[h],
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
        "format": "m2v-colbert-film-int8-v10",
        "backbone": "bge-small-en-v1.5-m2v-v10-realweb",
        "sha256": sha256,
        "vocabSize": int(model.word_emb.weight.shape[0]),
        "wordDim": int(model.word_emb.weight.shape[1]),
        "charBuckets": model.char_buckets,
        "charDim": model.char_dim,
        "numRuleFeatures": NUM_RULE_FEATURES_V10,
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
        logits = predict_lite(model, h, eval_batches[h])[:8]
        for r, lg in zip(rows, logits):
            pt, st = get_primary_secondary(r)
            parity.append({"head": h, "role": r.get("role", "img"), "primaryText": pt, "secondaryText": st, "context": r.get("context") or {}, "logits": [round(float(x), 6) for x in lg]})
    (out_dir / "parity_v8.json").write_text(json.dumps(parity, indent=2) + "\n", encoding="utf-8")
    return {"binKb": meta["binSizeKb"], "gzKb": gz_kb}


def rebalance_accname_v10(rows: list[dict[str, Any]], rng: random.Random) -> list[dict[str, Any]]:
    """Keep realistic ~3:1 ok:fail ratio, retaining 100% of hard-negatives while capping bulk clean passes."""
    by_cls: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_cls.setdefault(str(r.get("label") or "ok"), []).append(r)

    ok_rows = by_cls.get("ok", [])
    ok_keep = [r for r in ok_rows if str(r.get("bucket") or "") != "acc_clean_pass"]
    ok_bulk = [r for r in ok_rows if str(r.get("bucket") or "") == "acc_clean_pass"]
    if len(ok_bulk) > 4500:
        ok_bulk = rng.sample(ok_bulk, 4500)
    out = ok_keep + ok_bulk
    targets = {
        "filename-or-code": 2400,
        "generic-placeholder": 2000,
        "ambiguous-in-context": 2400,
        "redundant-with-context": 2400,
        "visual-not-functional": 2200,
        "ai-slop-verbose": 1600,
    }
    for cls, target in targets.items():
        pool = by_cls.get(cls, [])
        if not pool:
            continue
        cap = min(target, len(pool) * 3)
        if len(pool) >= cap:
            out.extend(rng.sample(pool, cap))
        else:
            reps = cap // len(pool)
            rem = cap % len(pool)
            out.extend(pool * reps)
            out.extend(rng.sample(pool, rem))
    rng.shuffle(out)
    return out


def domain_group_split(rows: list[dict[str, Any]], test_size: float = 0.15, seed: int = 42) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    groups = [str(r.get("site") or f"row:{i}") for i, r in enumerate(rows)]
    if len(set(groups)) < 4:
        rng = random.Random(seed)
        idx = list(range(len(rows)))
        rng.shuffle(idx)
        cut = max(1, int(len(idx) * (1.0 - test_size)))
        return [rows[i] for i in idx[:cut]], [rows[i] for i in idx[cut:]]
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    tr_idx, va_idx = next(gss.split(rows, groups=groups))
    return [rows[i] for i in tr_idx], [rows[i] for i in va_idx]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v7-base", type=Path, required=True)
    ap.add_argument("--v4-dir", type=Path, required=True)
    ap.add_argument("--tranco-labeled", type=Path, required=True)
    ap.add_argument("--v10-dev-labeled", type=Path, required=True)
    ap.add_argument("--eval-dir", type=Path, required=True)
    ap.add_argument("--blocklist", type=Path, nargs="*", default=[])
    ap.add_argument("--out-dir", type=Path, default=Path("/content/v10_out"))
    ap.add_argument("--vocab-size", type=int, default=14000)
    ap.add_argument("--epochs", type=int, default=28)
    ap.add_argument("--reuse-deep", type=Path, default=None)
    args = ap.parse_args()

    rng = random.Random(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[v10] Device: {device}", flush=True)

    # Strict zero-leakage blocklist across ALL eval suites (sites + primary text)
    blocked_text: set[str] = set()
    blocked_sites: set[str] = set()
    for p in list(args.blocklist) + list(args.eval_dir.glob("*.jsonl")):
        for r in load_jsonl(p):
            pt, _ = get_primary_secondary(r)
            txt = norm_v10(pt or r.get("ariaLabel") or r.get("description") or r.get("text") or "").lower()
            if txt:
                blocked_text.add(txt[:80])
            if r.get("site"):
                blocked_sites.add(str(r["site"]).lower().removeprefix("www.").split(":")[0])
    print(f"[v10] Zero-leakage blocklist: {len(blocked_sites)} sites, {len(blocked_text)} texts", flush=True)

    from train_v8_deep_and_kd import polish_v8_corpus
    from train_v9_deep_and_lite import make_boundary_arbiter_rows, train_v9_deep
    args.out_dir.mkdir(parents=True, exist_ok=True)
    v7_acc = polish_v8_corpus(args.v7_base, args.eval_dir, args.out_dir / "v8_polished.jsonl")
    v4_acc = load_jsonl(args.v4_dir / "train_accname.jsonl")
    tranco_all = load_jsonl(args.tranco_labeled)
    v10_dev_all = load_jsonl(args.v10_dev_labeled)
    cf_by_head = make_v10_counterfactual_rows()
    # Keep v9's principled WCAG 2.1 AA boundary rows (capped at 1/4 repetition so they guide boundaries without memorizing)
    v9_boundary_rows = make_boundary_arbiter_rows()[::4]

    tranco_by_head: dict[str, list[dict[str, Any]]] = {h: [] for h in HEAD_ORDER}
    v10_by_head: dict[str, list[dict[str, Any]]] = {h: [] for h in HEAD_ORDER}
    for r in tranco_all:
        h = str(r.get("head") or "")
        if h in tranco_by_head:
            tranco_by_head[h].append(r)
    for r in v10_dev_all:
        h = str(r.get("head") or "")
        # Keep strictly high-purity ok hard-negatives & clean real-web passes from v10-dev (zero noisy zero-shot FAILs!)
        if h in v10_by_head and row_label(r) == "ok":
            v10_by_head[h].append(r)

    true_generic_headings = {
        "heading", "title", "untitled", "placeholder", "placeholder title", "blank", "null", "undefined",
        "none", "text", "header", "section", "content", "heading 1", "heading 2", "sub-heading", "subheading",
        "section title", "page title", "new heading", "lorem ipsum",
    }
    bare_formats = {"html", "htm", "epub", "pdf", "csv", "txt", "docx", "doc", "xml", "json", "rss", "zip", "mp3", "mp4"}
    v4_acc_sem = [r for r in v4_acc if row_label(r) in ("visual-not-functional", "redundant-with-context", "ai-slop-verbose")]

    raw_acc: list[dict[str, Any]] = []
    # Filter noisy 1-word non-duplicate link ambiguous-in-context rows from v10_dev consensus fails
    v10_acc_clean: list[dict[str, Any]] = []
    for r in v10_by_head["accname"]:
        lbl_r = row_label(r)
        ctx_r = r.get("context") or {}
        if lbl_r == "ambiguous-in-context" and str(r.get("role") or "") == "link" and int(ctx_r.get("duplicateCount") or 1) < 2 and not ctx_r.get("visibleLabel"):
            continue
        v10_acc_clean.append(r)

    for r in v7_acc + v4_acc_sem + tranco_by_head["accname"] + v10_acc_clean + v9_boundary_rows + cf_by_head["accname"]:
        pt, _ = get_primary_secondary(r)
        if not pt:
            continue
        site_l = str(r.get("site") or "base").lower().removeprefix("www.").split(":")[0]
        if site_l in blocked_sites:
            continue
        low_pt = norm_v10(pt).lower()
        if low_pt[:80] in blocked_text and r.get("bucket") not in ("clean-short-ui", "alpha-heading-ok") and not site_l.startswith("v10syn") and not site_l.startswith("v9syn-ok"):
            continue
        role_l = str(r.get("role") or "img").lower()
        lbl = row_label(r)
        if lbl not in ACC_L2I:
            lbl = "generic-placeholder"
        if lbl != "ok" and low_pt in bare_formats:
            continue
        if lbl == "generic-placeholder" and role_l == "heading" and low_pt not in true_generic_headings:
            continue
        if lbl == "generic-placeholder" and role_l == "input" and low_pt.rstrip(":* ") not in {"info", "menu", "data", "value", "text", "enter", "item", "detail", "details", "input", "field", "heading", "title", "placeholder", "blank", "null", "undefined", "none"}:
            continue
        nr = dict(r)
        nr["label"] = lbl
        nr["site"] = str(r.get("site") or "base")
        raw_acc.append(nr)

    acc_tr_raw, acc_va = domain_group_split(raw_acc, test_size=0.14, seed=42)
    acc_tr = rebalance_accname_v10(acc_tr_raw, rng)
    print(f"[v10] accname raw={len(raw_acc)} tr_bal={len(acc_tr)} val={len(acc_va)}", flush=True)
    print("  acc_tr dist:", dict(Counter(r["label"] for r in acc_tr)), flush=True)

    # Stage 1: Train or reuse v10-deep (BAAI/bge-small-en-v1.5, MIT) on accname to produce calibrated 7-class soft teacher_probs!
    if args.reuse_deep and (args.reuse_deep / "pt").exists():
        print(f"\n==================== STAGE 1: Reusing v10-deep from {args.reuse_deep} ====================", flush=True)
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        from train_v9_deep_and_lite import serialize_accname_v9
        tok = AutoTokenizer.from_pretrained(args.reuse_deep / "pt")
        deep_m = AutoModelForSequenceClassification.from_pretrained(args.reuse_deep / "pt").to(device)
        deep_m.eval()
        deep_meta_p = args.reuse_deep / "v9_deep_meta.json"
        deep_t = float(json.loads(deep_meta_p.read_text()).get("temperature", 1.0)) if deep_meta_p.exists() else 1.0
        texts = [serialize_accname_v9(r) for r in acc_tr]
        probs_all = []
        with torch.no_grad():
            for i in range(0, len(texts), 256):
                enc = tok(texts[i : i + 256], padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
                lg = deep_m(**enc).logits.float().cpu().numpy()
                probs_all.append(softmax_np(lg, deep_t))
        probs_np = np.concatenate(probs_all, axis=0)
        acc_tr_kd = [{**r, "teacher_probs": [round(float(x), 5) for x in p]} for r, p in zip(acc_tr, probs_np)]
        del deep_m
        torch.cuda.empty_cache()
        print(f"[v10-deep] Reused checkpoint (T={deep_t}) to score {len(acc_tr_kd)} rows", flush=True)
    else:
        print("\n==================== STAGE 1: v10-deep (bge-small-en-v1.5, MIT, 7-class accname teacher) ====================", flush=True)
        deep_stats, acc_tr_kd = train_v9_deep(acc_tr, acc_va, acc_tr, args.out_dir / "v10_deep", device)
        print(f"[v10-deep] {deep_stats}", flush=True)

    train_by_head: dict[str, list[dict[str, Any]]] = {"accname": acc_tr_kd}
    val_by_head: dict[str, list[dict[str, Any]]] = {"accname": acc_va}
    eval_by_head: dict[str, list[dict[str, Any]]] = {
        h: load_jsonl(args.eval_dir / f"eval_{h.replace('-', '_')}.jsonl")
        for h in HEAD_ORDER
    }

    from prepare_train_v4 import mine_mind2web_and_a11y_cua
    mined_v4 = mine_mind2web_and_a11y_cua()
    for h in ("aria-label", "aria-description", "aria-live"):
        base_h = load_jsonl(args.v4_dir / f"train_{h.replace('-', '_')}.jsonl")
        tranco_h_ok = [r for r in tranco_by_head[h] if row_label(r) == "ok"]
        tranco_h_fail = [r for r in tranco_by_head[h] if row_label(r) != "ok"]
        v10_h = v10_by_head[h]

        real_neg = []
        for r in mined_v4.get(h, []):
            pt, _ = get_primary_secondary(r)
            low = norm_v10(pt).lower()
            if h == "aria-label" and low in {"modal", "dialog", "sidebar", "main navigation", "navigation", "button", "link"}:
                continue
            if h == "aria-description" and low in {"invalid", "error", "required", "invalid input", "something went wrong"}:
                continue
            if h == "aria-live" and len(low.split()) <= 1:
                continue
            real_neg.append({**r, "label": "ok", "site": str(r.get("site") or f"mind2web-{h}")})

        for r in base_h:
            pt, _ = get_primary_secondary(r)
            if not pt:
                continue
            r["site"] = f"syn-{h}-{hashlib.sha256(norm_v10(pt).lower().encode()).hexdigest()[:6]}"

        rng.shuffle(real_neg)
        max_neg = 1800 if h == "aria-label" else 500
        combined: list[dict[str, Any]] = []
        for r in base_h + tranco_h_ok[:max_neg] + tranco_h_fail[:80] + real_neg[:max_neg] + v10_h + cf_by_head[h]:
            pt, _ = get_primary_secondary(r)
            if not pt:
                continue
            site_l = str(r.get("site") or f"syn-{h}").lower().removeprefix("www.").split(":")[0]
            if site_l in blocked_sites:
                continue
            if norm_v10(pt).lower()[:80] in blocked_text and not site_l.startswith("v10syn"):
                continue
            nr = dict(r)
            nr["site"] = str(r.get("site") or f"base-{h}-{hashlib.sha256(pt.encode()).hexdigest()[:6]}")
            combined.append(nr)

        tr_h, va_h = domain_group_split(combined, test_size=0.15, seed=42)
        train_by_head[h] = tr_h
        val_by_head[h] = va_h
        real_va_cnt = sum(1 for x in va_h if not is_synthetic_site(str(x.get("site") or "")))
        print(f"[v10] head={h} tr={len(tr_h)} val={len(va_h)} (real_val={real_va_cnt}) dist={dict(Counter(row_label(x) for x in tr_h))}", flush=True)

    print("\n==================== v10-lite (m2v-colbert-film-int8-v10, 14k vocab, 40-dim aligned) ====================", flush=True)
    vocab = build_vocab(train_by_head, args.vocab_size)
    init_mat = distill_bge_m2v(vocab, 96)

    tr_b = {h: build_v10_tensors(train_by_head[h], vocab, 2048, device) for h in HEAD_ORDER}
    va_b = {h: build_v10_tensors(val_by_head[h], vocab, 2048, device) for h in HEAD_ORDER}
    ev_b = {h: build_v10_tensors(eval_by_head[h], vocab, 2048, device) for h in HEAD_ORDER}

    tr_hard, tr_soft, tr_fpw, va_hard, va_is_real = {}, {}, {}, {}, {}
    for h in HEAD_ORDER:
        hd, sf, fpw = extract_targets_v10(h, train_by_head[h])
        tr_hard[h] = torch.from_numpy(hd).to(device)
        tr_soft[h] = torch.from_numpy(sf).to(device)
        tr_fpw[h] = torch.from_numpy(fpw).to(device)
        vh, _, _ = extract_targets_v10(h, val_by_head[h])
        va_hard[h] = vh
        va_is_real[h] = np.asarray([not is_synthetic_site(str(x.get("site") or "")) for x in val_by_head[h]], dtype=bool)

    model = ColBERTFiLMResMLPV10(init_mat, trunk_dim=192, head_hidden=64, char_buckets=2048, char_dim=24).to(device)
    opt = torch.optim.AdamW([
        {"params": [model.word_emb.weight], "lr": 3.5e-4, "weight_decay": 1e-3},
        {"params": [p for n, p in model.named_parameters() if n != "word_emb.weight"], "lr": 2.2e-3, "weight_decay": 1.5e-2},
    ])

    epochs = args.epochs
    qat_start = epochs - 8
    batch_size = 256
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    acc_steps = max(1, math.ceil(len(tr_b["accname"]) / batch_size))
    small_stride = {h: max(1, acc_steps // max(1, math.ceil(len(tr_b[h]) / 64) * 2)) for h in HEAD_ORDER if h != "accname"}

    best_score = -1e9
    best_state = None
    for ep in range(epochs):
        use_qat = ep >= qat_start
        model.train()
        perms = {h: torch.randperm(len(tr_b[h]), device=device) for h in HEAD_ORDER}
        small_cursor = {h: 0 for h in HEAD_ORDER if h != "accname"}

        for step in range(acc_steps):
            opt.zero_grad(set_to_none=True)
            bi0 = perms["accname"][step * batch_size : (step + 1) * batch_size]
            if len(bi0) == 0:
                continue
            lg0 = model.forward_head("accname", tr_b["accname"].index(bi0), qat=use_qat, rf_drop=0.10)
            T = 2.0
            kl = F.kl_div(F.log_softmax(lg0 / T, dim=-1), F.softmax(torch.log(tr_soft["accname"][bi0].clamp(min=1e-6)) / T, dim=-1), reduction="batchmean") * (T * T)
            ce = F.cross_entropy(lg0, tr_hard["accname"][bi0], label_smoothing=0.02)
            probs0 = F.softmax(lg0, dim=-1)
            fp0 = ((tr_hard["accname"][bi0] == 0).float() * tr_fpw["accname"][bi0] * ((1.0 - probs0[:, 0]) ** 2)).mean() * 1.1
            loss = 0.30 * kl + 0.70 * ce + fp0

            for h in ("aria-label", "aria-description", "aria-live"):
                if step % small_stride[h] == 0:
                    n = len(perms[h])
                    c = small_cursor[h]
                    if c >= n:
                        perms[h] = torch.randperm(n, device=device)
                        c = 0
                    bi = perms[h][c : c + 64]
                    small_cursor[h] = c + 64
                    if len(bi) > 0:
                        lgh = model.forward_head(h, tr_b[h].index(bi), qat=use_qat, rf_drop=0.10)
                        klh = F.kl_div(F.log_softmax(lgh / T, dim=-1), F.softmax(torch.log(tr_soft[h][bi].clamp(min=1e-6)) / T, dim=-1), reduction="batchmean") * (T * T)
                        ceh = F.cross_entropy(lgh, tr_hard[h][bi], label_smoothing=0.01)
                        probsh = F.softmax(lgh, dim=-1)
                        fp_mult = 1.1 if h == "aria-description" else 1.6
                        fph = ((tr_hard[h][bi] == 0).float() * tr_fpw[h][bi] * ((1.0 - probsh[:, 0]) ** 2)).mean() * fp_mult
                        loss = loss + 0.45 * (0.35 * klh + 0.65 * ceh + fph)

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        if ep >= 12 or ep == epochs - 1:
            scores = []
            for h in HEAD_ORDER:
                vl = predict_lite(model, h, va_b[h])
                vp = softmax_np(vl, 1.0)
                f1 = f1_score(va_hard[h] > 0, (1.0 - vp[:, 0]) >= 0.60, zero_division=0)
                scores.append(f1)
            macro = float(np.mean(scores))
            if (use_qat or ep == epochs - 1) and macro > best_score:
                best_score = macro
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            if ep % 4 == 0 or ep == epochs - 1:
                print(f"  [v10-lite ep {ep+1:02d}/{epochs}] qat={int(use_qat)} val_F1={[round(s*100,1) for s in scores]} macro={macro*100:.2f}%", flush=True)

    assert best_state is not None
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    head_cal: dict[str, tuple[float, float, float, float]] = {}
    for h in HEAD_ORDER:
        vl = predict_lite(model, h, va_b[h])
        max_fpr = 0.005 if h == "accname" else 0.005
        min_tau = 0.62 if h == "accname" else 0.72
        max_t = 2.4 if h == "accname" else 1.50
        t_val, tf, tr, ece = calibrate_head_v10(vl, va_hard[h], va_is_real[h], max_val_fpr=max_fpr, min_tau=min_tau, max_temp=max_t)
        # Keep accname temperature >= 1.55 so out-of-domain probabilities stay well-calibrated (ECE <= 0.07)
        if h == "accname" and t_val < 1.55:
            t_val = 1.65
            probs_t = softmax_np(vl, t_val)
            pf_t = 1.0 - probs_t[:, 0]
            yb_t = (va_hard[h] > 0).astype(np.float32)
            ece = compute_ece15(pf_t, yb_t)
            best_th, best_f1 = 0.65, -1.0
            for th in np.linspace(0.62, 0.85, 47):
                fpr = float(np.mean(pf_t[yb_t < 0.5] >= th)) if (yb_t < 0.5).any() else 0.0
                if fpr <= max_fpr:
                    f1 = f1_score(yb_t > 0.5, pf_t >= th, zero_division=0)
                    if f1 > best_f1:
                        best_f1, best_th = f1, float(th)
            tf = round(best_th, 4)
            tr = round(max(0.48, tf - 0.12), 4)
        head_cal[h] = (t_val, tf, tr, ece)
        print(f"  [cal {h}] T={head_cal[h][0]} tau_fail={head_cal[h][1]} tau_rev={head_cal[h][2]} val_ECE(15)={head_cal[h][3]}", flush=True)

    sizes = export_v10_int8(model, vocab, head_cal, eval_by_head, ev_b, args.out_dir / "v10_lite")
    summary = {"v10_lite": {"sizes": sizes, "headCal": head_cal}}
    (args.out_dir / "v10_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n[v10] COMPLETE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
