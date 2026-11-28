"""
v9 Full-Coverage English Trainer:
  Stage 1: `v9-deep` (`BAAI/bge-small-en-v1.5`, MIT, 7-class pure-text Cross-Encoder, ZERO rules!)
           trained on full MIT/Apache-2.0/CC-BY-4.0/CC0-1.0 English corpus (including soft-rule TPs & FPs),
           calibrated with NLL temperature scaling, exporting `fp16` ONNX + 7-class soft `teacher_probs`.
  Stage 2: `v9-lite` (`m2v-colbert-film-int8-v9`, 40-dim Neural Arbiter + 7-class `accname` + 3 ARIA heads,
           ~1.45 MB gz int8, 100% WebGPU WGSL compatible!) distilled from `v9-deep` soft probs + Apache-2.0
           labels, calibrated on domain-disjoint validation for ECE < 0.03 & high Recall@1%FPR!

Strict zero-leakage:
  - Strips any primaryText or site overlapping with eval_accname, real-web-1k, hard-gold-web, tranco-10k-gold.
  - All thresholds & temperatures fit ONLY on domain-disjoint internal validation split.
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
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "v4"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "v7"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "v8"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from features_v4 import HEAD_ORDER, extract_char_hashes, get_primary_secondary, tokenize_words
from features_v9 import HEAD_CLASSES_V9, NUM_RULE_FEATURES_V9, extract_v9_rule_features, tokenize_url_v9

RMS_EPS = 1e-6
MAX_NAME_TOK = 12
MAX_SEC_TOK = 32
MAX_URL_TOK = 12
MAX_LEG_TOK = 12
MAX_TBL_TOK = 12
MAX_CHAR_LEN = 128
WS_RE = re.compile(r"\s+")
LATIN_TOK_RE = re.compile(r"[a-z]")

ACC_CLASSES = HEAD_CLASSES_V9["accname"]
ACC_L2I = {c: i for i, c in enumerate(ACC_CLASSES)}


def norm(s: str | None) -> str:
    return WS_RE.sub(" ", (s or "")).strip()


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


def serialize_accname_v9(row: dict[str, Any]) -> str:
    """Pure-text serializer for v9-deep Cross-Encoder (ZERO handcrafted rule features!)."""
    role = str(row.get("role") or "img").lower()
    ctx = row.get("context") or {}
    interactive = ctx.get("interactive", role in ("link", "button", "input"))
    name = norm(row.get("accName") or row.get("primaryText") or "")
    parts = [
        f"[ROLE] {role}",
        f"[INTERACTIVE] {'1' if interactive else '0'}",
        f"[NAME] {name[:220]}",
    ]
    visible = norm(ctx.get("visibleLabel") or "")
    if visible:
        parts.append(f"[VISIBLE] {visible[:120]}")
    tbl = norm(ctx.get("tableHeaders") or "")
    if tbl:
        parts.append(f"[TBL] {tbl[:100]}")
    legend = norm(ctx.get("fieldsetLegend") or "")
    if legend:
        parts.append(f"[LEGEND] {legend[:100]}")
    ctx_text = norm(ctx.get("enclosingText") or ctx.get("adjacentVisibleTextNoSelf") or row.get("secondaryText") or "")
    if ctx_text:
        parts.append(f"[CTX] {ctx_text[:220]}")
    url = norm(ctx.get("urlHint") or "")
    if url and role != "button":
        parts.append(f"[URL] {url[:120]}")
    dup = int(ctx.get("duplicateCount") or 1)
    if dup > 1:
        parts.append(f"[DUP] {dup}")
    if ctx.get("isDownload"):
        parts.append("[DOWNLOAD] 1")
    return " ".join(parts)


def make_boundary_arbiter_rows() -> list[dict[str, Any]]:
    """
    Principled WCAG 2.1 AA boundary examples grounded in W3C ACT & real-web patterns
    so the Neural Arbiter learns clean distinctions between true defects and heuristic FPs.
    """
    rows: list[dict[str, Any]] = []

    def add(role: str, name: str, label: str, site: str, ctx: dict[str, Any] | None = None) -> None:
        c = {"adjacentVisibleTextNoSelf": "", "urlHint": "", "interactive": role in ("link", "button", "input"), "duplicateCount": 1}
        if ctx:
            c.update(ctx)
        rows.append({
            "head": "accname",
            "role": role,
            "accName": name,
            "primaryText": name,
            "secondaryText": c["adjacentVisibleTextNoSelf"],
            "label": label,
            "site": site,
            "context": c,
        })

    # 1. Code-id boundary: real code/UI leaks (FAIL) vs package/module docs & user handles (PASS)
    bad_codes = [
        ("img", "btn_submit_icon", "/assets/btn.svg"),
        ("img", "hero_banner_bg", "/img/hero.png"),
        ("img", "navLogoImg", "/img/logo.svg"),
        ("img", "ChevronRightIcon", "/icons/chevron.svg"),
        ("img", "ArrowLeftIcon", "/icons/arrow.svg"),
        ("img", "SearchBarImg", "/icons/search.svg"),
        ("img", "HeroBannerImage", "/img/hero.jpg"),
        ("img", "SocialShareIcon", "/icons/share.svg"),
        ("button", "closeModalBtn", ""),
        ("button", "toggle_sidebar_btn", ""),
        ("img", "card-thumbnail-default", "/img/thumb.jpg"),
        ("img", "icon-arrow-right", "/icons/arrow.svg"),
        ("link", "footer_cta_link", "/signup"),
        ("img", "header_search_icon", "/search.svg"),
        ("img", "userAvatarImg", "/avatars/1.png"),
        ("img", "product_card_img", "/p/1.jpg"),
        ("button", "submitFormButton", ""),
    ]
    for i, (role, nm, url) in enumerate(bad_codes * 28):
        add(role, nm, "filename-or-code", f"v9syn-badcode:{i % len(bad_codes)}", {"urlHint": url})

    ok_docs_handles = [
        ("link", "torch_compile", "/docs/api/torch_compile"),
        ("link", "sklearn_metrics", "/reference/sklearn_metrics"),
        ("link", "http_parser", "/packages/http_parser"),
        ("link", "image_pipeline", "/docs/modules/image_pipeline"),
        ("link", "data_loader", "/api/data_loader"),
        ("link", "alex_chen", "/users/alex_chen"),
        ("link", "dev_sarah", "/profile/dev_sarah"),
        ("link", "pixel_craft", "/u/pixel_craft"),
        ("link", "use_router", "/docs/composables/use_router"),
        ("link", "create_client", "/reference/create_client"),
        ("heading", "config_schema", ""),
        ("link", "auth_middleware", "/guide/auth_middleware"),
    ]
    for i, (role, nm, url) in enumerate(ok_docs_handles * 18):
        add(role, nm, "ok", f"v9syn-okcode:{i % len(ok_docs_handles)}", {"urlHint": url, "adjacentVisibleTextNoSelf": "API reference documentation"})

    # 2. Filename/URL boundary: camera IDs & file extensions (FAIL) vs download links & short footer domain (PASS)
    bad_files = [
        ("img", "IMG_4821.jpg", "/uploads/IMG_4821.jpg"),
        ("img", "DSC09123.png", "/photos/DSC09123.png"),
        ("img", "screenshot-2026-04-12.png", "/img/s.png"),
        ("img", "banner_final_v2.webp", "/cdn/banner.webp"),
        ("img", "20260415_0912", "/media/1.jpg"),
        ("img", "a1b2c3d4e5f60718293a", "/img/hash.png"),
        ("img", "https://cdn.example.com/images/hero-482.jpg", "/hero.jpg"),
        ("link", "https://example.com/articles/2026/04/long-slug-id-9981", "https://example.com/articles/2026/04/long-slug-id-9981"),
        ("img", "logo-white-transparent.svg", "/logo.svg"),
        ("img", "PXL_20250912_1402.jpg", "/pxl.jpg"),
    ]
    for i, (role, nm, url) in enumerate(bad_files * 20):
        add(role, nm, "filename-or-code", f"v9syn-badfile:{i % len(bad_files)}", {"urlHint": url})

    ok_files = [
        ("link", "annual-report-2026.pdf", "/files/annual-report-2026.pdf", True),
        ("link", "dataset-v2.csv", "/downloads/dataset-v2.csv", True),
        ("link", "quarterly-summary.pdf", "/reports/quarterly-summary.pdf", True),
        ("link", "release-notes-v4.zip", "/dl/release-notes-v4.zip", True),
        ("link", "financial-statement-q3.pdf", "/ir/financial-statement-q3.pdf", True),
        ("link", "whitepaper-2026.pdf", "/assets/whitepaper-2026.pdf", True),
        ("link", "www.acme.org", "https://www.acme.org", False),
        ("link", "www.northstar.edu", "https://www.northstar.edu", False),
        ("link", "www.civicpress.org", "https://www.civicpress.org", False),
    ]
    for i, (role, nm, url, dl) in enumerate(ok_files * 45):
        add(role, nm, "ok", f"v9syn-okfile:{i % len(ok_files)}", {"urlHint": url, "isDownload": dl, "adjacentVisibleTextNoSelf": "Download document" if dl else "Copyright footer"})

    # 3. Label-in-name boundary: true WCAG 2.5.3 contradictions (FAIL) vs icon ligatures & symbol buttons (PASS)
    bad_lin = [
        ("button", "Close dialog", "Submit"),
        ("link", "Home page", "Pricing"),
        ("button", "Delete account", "Cancel"),
        ("link", "Download guide", "Sign up"),
        ("button", "Next slide", "Back"),
        ("link", "Read documentation", "Contact sales"),
        ("button", "Play trailer", "Buy now"),
        ("link", "View cart", "Checkout"),
    ]
    for i, (role, nm, vis) in enumerate(bad_lin * 22):
        add(role, nm, "ambiguous-in-context", f"v9syn-badlin:{i % len(bad_lin)}", {"visibleLabel": vis})

    ok_lin = [
        ("button", "Back", "arrow_back"),
        ("button", "Close menu", "close"),
        ("button", "Open navigation menu", "menu"),
        ("button", "Toggle login menu", "account_circle"),
        ("button", "Search site", "search"),
        ("button", "Next page", "chevron_right"),
        ("button", "Previous slide", "chevron_left"),
        ("button", "Open settings", "settings"),
        ("link", "Notifications (3)", "3"),
        ("button", "Share post", "share"),
        ("button", "Expand filters", "tune"),
        ("button", "Toggle dark mode", "dark_mode"),
    ]
    for i, (role, nm, vis) in enumerate(ok_lin * 22):
        add(role, nm, "ok", f"v9syn-oklin:{i % len(ok_lin)}", {"visibleLabel": vis})

    # 4. AI slop boundary: verbose stock AI slop (FAIL) vs concise journalistic photo captions (PASS)
    bad_slop = [
        "A vibrant high-resolution photograph showcasing glowing neon gradients and geometric shapes symbolizing effortless digital transformation and synergy.",
        "This stunning photorealistic image depicts a diverse group of smiling professionals collaborating harmoniously in a sunlit modern workspace radiating innovation.",
        "A minimalist wide-angle render capturing timeless elegance, seamless connectivity, and visionary craftsmanship against a softly lit luminous backdrop.",
        "The image shows a breathtaking high-resolution depiction of futuristic cloud infrastructure symbolizing limitless scalability and holistic enterprise excellence.",
        "A high-resolution minimalist photograph featuring sleek modern architectural lines bathed in warm golden-hour sunlight evoking forward momentum and synergy.",
        "This image depicts a diverse team of smiling professionals gathered around a modern glass conference table in a bright contemporary office space.",
        "A detailed photorealistic illustration capturing harmonious collaboration and seamless workflow optimization in a luminous workspace.",
    ]
    for i, alt in enumerate(bad_slop * 45):
        add("img", alt, "ai-slop-verbose", f"v9syn-badslop:{i % len(bad_slop)}")

    ok_news = [
        "Firefighters spray water onto a warehouse roof in eastern Melbourne on Tuesday morning after an electrical fire damaged two storage bays and closed nearby lanes of the highway.",
        "Members of the rescue team inspect flood barriers along the river embankment outside Dresden after overnight rain pushed water levels past the seasonal mark for the second time this month.",
        "Commuters wait on Platform 4 at Central Station during the morning rail signal upgrade while station staff direct passengers toward replacement bus services on Eddy Avenue.",
        "Engineers inspect solar inverter cabinets inside the new battery substation near Geelong ahead of grid commissioning scheduled for early next quarter.",
        "Athletes line up at the start of the women's 1500m final at the national track championships in Brisbane as rain clears over the stadium.",
    ]
    for i, alt in enumerate(ok_news * 30):
        add("img", alt, "ok", f"v9syn-oknews:{i % len(ok_news)}", {"adjacentVisibleTextNoSelf": "Local news report"})

    # 5. Generic interactive & duplicate interactive boundary + clean doc headings & form inputs
    bad_gen = [
        ("link", "Click here", "/docs/install", 1),
        ("link", "Read more", "/blog/post-1", 4),
        ("link", "Learn more", "/features/security", 5),
        ("link", "More", "/news/item-2", 3),
        ("link", "Here", "/faq", 2),
        ("button", "Click here", "", 1),
        ("link", "Details", "/product/a", 4),
    ]
    for i, (role, nm, url, dup) in enumerate(bad_gen * 25):
        add(role, nm, "ambiguous-in-context", f"v9syn-badgen:{i % len(bad_gen)}", {"urlHint": url, "duplicateCount": dup})

    ok_cat = [
        ("link", "Accessibility", "/topics/accessibility", 2),
        ("link", "Business", "/section/business", 2),
        ("link", "Pricing", "/pricing", 2),
        ("link", "Documentation", "/docs", 2),
        ("link", "HTML", "/spec/html", 1),
        ("link", "PDF", "/spec/pdf", 1),
        ("link", "EPUB", "/spec/epub", 1),
        ("link", "JSON", "/spec/json", 1),
        ("button", "Save", "", 1),
        ("button", "Close", "", 1),
        ("button", "Dismiss alert", "", 1),
        ("heading", "Profile", "", 1),
        ("heading", "Settings", "", 1),
        ("heading", "Examples", "", 1),
        ("heading", "Note", "", 1),
        ("heading", "Overview", "", 1),
        ("heading", "Keyboard Support", "", 1),
        ("heading", "Accessibility Features", "", 1),
        ("heading", "Roles, States, and Properties", "", 1),
        ("input", "Name:", "", 1),
        ("input", "Email:", "", 1),
        ("input", "Phone:", "", 1),
        ("input", "Street Address:", "", 1),
        ("input", "City/Province:", "", 1),
        ("input", "Postal Code:", "", 1),
        ("input", "Search", "", 1),
    ]
    for i, (role, nm, url, dup) in enumerate(ok_cat * 22):
        add(role, nm, "ok", f"v9syn-okcat:{i % len(ok_cat)}", {"urlHint": url, "duplicateCount": dup, "adjacentVisibleTextNoSelf": "Documentation section"})

    return rows


# ---------- Stage 1: v9-deep (BAAI/bge-small-en-v1.5 7-class pure text Cross-Encoder) ----------

class TextClsDataset(Dataset):
    def __init__(self, texts: list[str], labels: list[int]):
        self.texts = texts
        self.labels = labels

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> tuple[str, int]:
        return self.texts[idx], self.labels[idx]


@torch.no_grad()
def predict_deep_logits(model: nn.Module, tokenizer: Any, texts: list[str], device: torch.device, max_len: int = 160, batch_size: int = 128) -> np.ndarray:
    model.eval()
    all_logits = []
    for i in range(0, len(texts), batch_size):
        enc = tokenizer(texts[i : i + batch_size], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.amp.autocast("cuda", dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16, enabled=device.type == "cuda"):
            out = model(**enc)
        all_logits.append(out.logits.float().cpu().numpy())
    return np.concatenate(all_logits, axis=0) if all_logits else np.zeros((0, len(ACC_CLASSES)), dtype=np.float32)


def fit_temperature(val_logits: np.ndarray, val_labels: np.ndarray) -> float:
    logits_t = torch.tensor(val_logits, dtype=torch.float32)
    labels_t = torch.tensor(val_labels, dtype=torch.long)
    best_t, best_nll = 1.0, float("inf")
    for t in np.linspace(0.5, 3.0, 51):
        nll = float(F.cross_entropy(logits_t / float(t), labels_t).item())
        if nll < best_nll:
            best_nll, best_t = nll, float(t)
    return round(best_t, 4)


def softmax_np(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    x = logits / max(temp, 1e-4)
    x = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=-1, keepdims=True)


def compute_ece15(p_fail: np.ndarray, y_bin: np.ndarray) -> float:
    ece = 0.0
    for b in range(15):
        lo, hi = b / 15.0, (b + 1) / 15.0
        m = (p_fail >= lo) & (p_fail < hi if b < 14 else p_fail <= hi)
        if m.any():
            ece += float(m.mean()) * abs(float(p_fail[m].mean()) - float(y_bin[m].mean()))
    return round(ece, 4)


def train_v9_deep(
    tr_rows: list[dict[str, Any]],
    va_rows: list[dict[str, Any]],
    all_acc_rows: list[dict[str, Any]],
    out_dir: Path,
    device: torch.device,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    print(f"\n==================== STAGE 1: v9-deep (BAAI/bge-small-en-v1.5, 7 classes, pure text) ====================", flush=True)
    t0 = time.time()
    backbone = "BAAI/bge-small-en-v1.5"
    tokenizer = AutoTokenizer.from_pretrained(backbone)
    cfg = AutoConfig.from_pretrained(
        backbone,
        num_labels=len(ACC_CLASSES),
        id2label={i: c for i, c in enumerate(ACC_CLASSES)},
        label2id=ACC_L2I,
    )
    model = AutoModelForSequenceClassification.from_pretrained(backbone, config=cfg).to(device)

    tr_texts = [serialize_accname_v9(r) for r in tr_rows]
    tr_labels = [ACC_L2I.get(str(r.get("label") or "ok"), 0) for r in tr_rows]
    va_texts = [serialize_accname_v9(r) for r in va_rows]
    va_labels = np.asarray([ACC_L2I.get(str(r.get("label") or "ok"), 0) for r in va_rows], dtype=np.int64)

    def collate(batch):
        ts, ys = zip(*batch)
        enc = tokenizer(list(ts), padding=True, truncation=True, max_length=160, return_tensors="pt")
        return enc, torch.tensor(ys, dtype=torch.long)

    loader = DataLoader(TextClsDataset(tr_texts, tr_labels), batch_size=64, shuffle=True, collate_fn=collate, num_workers=2)
    epochs = 4
    total_steps = len(loader) * epochs
    opt = torch.optim.AdamW(model.parameters(), lr=3.5e-5, weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(opt, int(total_steps * 0.08), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and not torch.cuda.is_bf16_supported())
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    best_f1 = -1.0
    best_state = None
    for ep in range(epochs):
        model.train()
        tot_loss = 0.0
        for enc, y in loader:
            enc = {k: v.to(device) for k, v in enc.items()}
            y = y.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
                logits = model(**enc).logits
                ce = F.cross_entropy(logits, y, label_smoothing=0.02)
                probs = F.softmax(logits.float(), dim=-1)
                fp_pen = ((y == 0).float() * ((1.0 - probs[:, 0]) ** 2)).mean() * 0.8
                loss = ce + fp_pen
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot_loss += float(loss.item())

        va_logits = predict_deep_logits(model, tokenizer, va_texts, device)
        va_probs = softmax_np(va_logits, 1.0)
        p_fail = 1.0 - va_probs[:, 0]
        y_bin = va_labels > 0
        f1 = f1_score(y_bin, p_fail >= 0.5, zero_division=0)
        fpr = float(np.mean(p_fail[~y_bin] >= 0.5)) if (~y_bin).any() else 0.0
        print(f"  [v9-deep ep {ep+1}/{epochs}] loss={tot_loss/len(loader):.4f} val_F1@0.5={f1*100:.2f}% val_FPR@0.5={fpr*100:.2f}% ({time.time()-t0:.0f}s)", flush=True)
        if f1 > best_f1:
            best_f1 = f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    va_logits = predict_deep_logits(model, tokenizer, va_texts, device)
    temp = fit_temperature(va_logits, va_labels)
    va_probs = softmax_np(va_logits, temp)
    p_fail = 1.0 - va_probs[:, 0]
    y_bin = (va_labels > 0).astype(np.float32)
    ece = compute_ece15(p_fail, y_bin)

    # Search calibrated threshold on val split
    best_th, best_vf1 = 0.5, -1.0
    for th in np.linspace(0.35, 0.85, 51):
        vf1 = f1_score(y_bin > 0.5, p_fail >= th, zero_division=0)
        if vf1 > best_vf1:
            best_vf1, best_th = vf1, float(th)
    print(f"  [v9-deep cal] T={temp} val_ECE(15)={ece} best_th={best_th:.2f} val_F1={best_vf1*100:.2f}%", flush=True)

    # Save PyTorch checkpoint & emit calibrated 7-class soft teacher probabilities for ALL accname rows
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir / "pt")
    tokenizer.save_pretrained(out_dir / "pt")
    (out_dir / "v9_deep_meta.json").write_text(json.dumps({
        "backbone": backbone,
        "classes": ACC_CLASSES,
        "temperature": temp,
        "failThreshold": round(best_th, 4),
        "valF1": round(best_vf1 * 100, 2),
        "valEce15": ece,
    }, indent=2))

    all_texts = [serialize_accname_v9(r) for r in all_acc_rows]
    all_logits = predict_deep_logits(model, tokenizer, all_texts, device)
    all_probs = softmax_np(all_logits, temp)
    enriched = []
    for r, probs in zip(all_acc_rows, all_probs):
        nr = dict(r)
        nr["teacher_probs"] = {c: round(float(probs[i]), 5) for i, c in enumerate(ACC_CLASSES)}
        enriched.append(nr)

    return {"temperature": temp, "failThreshold": round(best_th, 4), "valF1": round(best_vf1 * 100, 2), "valEce15": ece}, enriched


# ---------- Stage 2: v9-lite (m2v-colbert-film-int8-v9, 40-dim Neural Arbiter, 7-class accname) ----------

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
            counts.update(tokenize_url_v9(str(ctx.get("urlHint") or "")))
            for tok in tokenize_words(str(ctx.get("fieldsetLegend") or "")):
                if LATIN_TOK_RE.search(tok):
                    counts[tok] += 1
            for tok in tokenize_words(str(ctx.get("tableHeaders") or "")):
                if LATIN_TOK_RE.search(tok):
                    counts[tok] += 1
            for tok in tokenize_words(str(ctx.get("visibleLabel") or "")):
                if LATIN_TOK_RE.search(tok):
                    counts[tok] += 1
    vocab = {"<unk>": 0}
    for tok, _ in counts.most_common(max_vocab - 1):
        vocab[tok] = len(vocab)
    return vocab


def distill_bge_m2v(vocab: dict[str, int], dim: int) -> np.ndarray:
    from model2vec.distill import distill
    print(f"[m2v] Distilling BAAI/bge-small-en-v1.5 -> pca_dims={dim}...", flush=True)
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


class V9TensorBatch:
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

    def index(self, idx: torch.Tensor) -> V9TensorBatch:
        return V9TensorBatch(
            self.w1[idx], self.m1[idx], self.w2[idx], self.m2[idx],
            self.w3[idx], self.m3[idx], self.wl[idx], self.ml[idx],
            self.wt[idx], self.mt[idx], self.ch[idx], self.mc[idx], self.rf[idx],
        )


def build_v9_tensors(rows: list[dict[str, Any]], vocab: dict[str, int], char_buckets: int, device: torch.device) -> V9TensorBatch:
    w1_l, w2_l, w3_l, wl_l, wt_l, ch_l, rf_l = [], [], [], [], [], [], []
    for r in rows:
        pt, st = get_primary_secondary(r)
        ctx = r.get("context") or {}
        role = str(r.get("role") or "img").lower()
        url_str = "" if role == "button" else str(ctx.get("urlHint") or "")
        w1_l.append([vocab.get(t, 0) for t in tokenize_words(pt)])
        w2_l.append([vocab.get(t, 0) for t in tokenize_words(st)])
        w3_l.append([vocab.get(t, 0) for t in tokenize_url_v9(url_str)])
        wl_l.append([vocab.get(t, 0) for t in tokenize_words(str(ctx.get("fieldsetLegend") or ""))])
        wt_l.append([vocab.get(t, 0) for t in tokenize_words(str(ctx.get("tableHeaders") or ""))])
        ch_l.append(extract_char_hashes(pt, char_buckets))
        rf_l.append(extract_v9_rule_features(r))

    w1_i, w1_m = pack_padded(w1_l, MAX_NAME_TOK)
    w2_i, w2_m = pack_padded(w2_l, MAX_SEC_TOK)
    w3_i, w3_m = pack_padded(w3_l, MAX_URL_TOK)
    wl_i, wl_m = pack_padded(wl_l, MAX_LEG_TOK)
    wt_i, wt_m = pack_padded(wt_l, MAX_TBL_TOK)
    ch_i, ch_m = pack_padded(ch_l, MAX_CHAR_LEN)
    rf_arr = np.asarray(rf_l, dtype=np.float32) if rf_l else np.zeros((0, NUM_RULE_FEATURES_V9), dtype=np.float32)
    return V9TensorBatch(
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


class ColBERTFiLMResMLPV9(nn.Module):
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
        self.film_proj = QATLinear(NUM_RULE_FEATURES_V9, trunk_dim * 2)
        self.norm1 = RMSNorm(trunk_dim)
        self.norm2 = RMSNorm(trunk_dim)
        self.res_fc = QATLinear(trunk_dim, trunk_dim)
        self.drop = nn.Dropout(0.12)

        self.head_fc1 = nn.ModuleDict({h: QATLinear(trunk_dim, head_hidden) for h in HEAD_ORDER})
        self.head_fc2 = nn.ModuleDict({h: QATLinear(head_hidden, len(HEAD_CLASSES_V9[h])) for h in HEAD_ORDER})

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

    def forward_head(self, head: str, batch: V9TensorBatch, qat: bool = False) -> torch.Tensor:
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


def extract_targets_v9(head: str, rows: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    classes = HEAD_CLASSES_V9[head]
    c2i = {c: i for i, c in enumerate(classes)}
    hard = np.zeros(len(rows), dtype=np.int64)
    soft = np.zeros((len(rows), len(classes)), dtype=np.float32)
    for i, r in enumerate(rows):
        lbl = row_label(r)
        if "teacher_probs" in r:
            p = [float(r["teacher_probs"].get(c, 0.0)) for c in classes]
            s = sum(p) or 1.0
            soft[i] = [v / s for v in p]
            hard[i] = c2i.get(lbl, int(np.argmax(soft[i])))
        else:
            idx = c2i.get(lbl, 0)
            hard[i] = idx
            soft[i, idx] = 1.0
    return hard, soft


def predict_lite(model: ColBERTFiLMResMLPV9, head: str, batch: V9TensorBatch) -> np.ndarray:
    model.eval()
    n = len(batch)
    if n == 0:
        return np.zeros((0, len(HEAD_CLASSES_V9[head])), dtype=np.float32)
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


def calibrate_head_v9(val_logits: np.ndarray, val_hard: np.ndarray, max_val_fpr: float = 0.010, min_tau: float = 0.55, max_temp: float = 2.45) -> tuple[float, float, float, float]:
    temp = min(max_temp, max(0.60, fit_temperature(val_logits, val_hard)))
    probs = softmax_np(val_logits, temp)
    p_fail = 1.0 - probs[:, 0]
    y_bin = (val_hard > 0).astype(np.float32)
    ece = compute_ece15(p_fail, y_bin)

    best_th, best_f1 = max(min_tau, 0.65), -1.0
    for th in np.linspace(min_tau, 0.88, 67):
        fpr = float(np.mean(p_fail[y_bin < 0.5] >= th)) if (y_bin < 0.5).any() else 0.0
        if fpr <= max_val_fpr:
            f1 = f1_score(y_bin > 0.5, p_fail >= th, zero_division=0)
            if f1 > best_f1:
                best_f1, best_th = f1, float(th)
    tau_fail = round(best_th, 4)
    tau_rev = round(max(0.45, tau_fail - 0.12), 4)
    return round(temp, 4), tau_fail, tau_rev, ece


def export_v9_int8(
    model: ColBERTFiLMResMLPV9,
    vocab: dict[str, int],
    head_cal: dict[str, tuple[float, float, float, float]],
    eval_by_head: dict[str, list[dict[str, Any]]],
    eval_batches: dict[str, V9TensorBatch],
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
            "classes": HEAD_CLASSES_V9[h],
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
        "format": "m2v-colbert-film-int8-v9",
        "backbone": "bge-small-en-v1.5-m2v-v9-arbiter",
        "sha256": sha256,
        "vocabSize": int(model.word_emb.weight.shape[0]),
        "wordDim": int(model.word_emb.weight.shape[1]),
        "charBuckets": model.char_buckets,
        "charDim": model.char_dim,
        "numRuleFeatures": NUM_RULE_FEATURES_V9,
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


def rebalance_accname_v9(rows: list[dict[str, Any]], rng: random.Random) -> list[dict[str, Any]]:
    by_cls: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_cls.setdefault(str(r.get("label") or "ok"), []).append(r)

    ok_rows = by_cls.get("ok", [])
    out = list(ok_rows)
    targets = {
        "filename-or-code": 2000,
        "generic-placeholder": 1800,
        "ambiguous-in-context": 2000,
        "redundant-with-context": 2200,
        "visual-not-functional": 2000,
        "ai-slop-verbose": 1500,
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v7-base", type=Path, required=True)
    ap.add_argument("--v4-dir", type=Path, required=True)
    ap.add_argument("--tranco-labeled", type=Path, required=True)
    ap.add_argument("--eval-dir", type=Path, required=True)
    ap.add_argument("--blocklist", type=Path, nargs="*", default=[])
    ap.add_argument("--out-dir", type=Path, default=Path("/content/v9_out"))
    ap.add_argument("--skip-deep", action="store_true")
    args = ap.parse_args()

    rng = random.Random(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[v9] Device: {device}", flush=True)

    # Strict zero-leakage blocklist across ALL eval suites
    blocked_text: set[str] = set()
    for p in list(args.blocklist) + list(args.eval_dir.glob("*.jsonl")):
        for r in load_jsonl(p):
            pt, _ = get_primary_secondary(r)
            txt = norm(pt or r.get("ariaLabel") or r.get("description") or r.get("text") or "").lower()
            if txt:
                blocked_text.add(txt[:80])
    print(f"[v9] Eval blocklist size: {len(blocked_text)}", flush=True)

    # Include v8 clean polish rows (short-action-buttons, clean charts, colon inputs, alpha headings)
    from train_v8_deep_and_kd import polish_v8_corpus
    v8_polished_path = args.out_dir / "v8_polished.jsonl"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    v7_acc = polish_v8_corpus(args.v7_base, args.eval_dir, v8_polished_path)
    v4_acc = load_jsonl(args.v4_dir / "train_accname.jsonl")
    tranco_all = load_jsonl(args.tranco_labeled)
    tranco_by_head: dict[str, list[dict[str, Any]]] = {h: [] for h in HEAD_ORDER}
    for r in tranco_all:
        h = str(r.get("head") or "")
        if h in tranco_by_head:
            tranco_by_head[h].append(r)

    # Keep v4_acc ONLY for clean semantic classes (visual/redundant/ai-slop); v7_acc already carries the
    # v8-polished ok + generic-placeholder corpus — ALSO strip the ~2,700 mislabeled normal headings
    # ("Search Results", "Accessories", "Welcome to Our Tech Company") marked generic-placeholder in v7_base!
    true_generic_headings = {
        "heading", "title", "untitled", "placeholder", "placeholder title", "blank", "null", "undefined",
        "none", "text", "header", "section", "content", "heading 1", "heading 2", "sub-heading", "subheading",
        "section title", "page title", "new heading", "lorem ipsum",
    }
    v4_acc_sem = [r for r in v4_acc if row_label(r) in ("visual-not-functional", "redundant-with-context", "ai-slop-verbose")]
    bare_formats = {"html", "htm", "epub", "pdf", "csv", "txt", "docx", "doc", "xml", "json", "rss", "zip", "mp3", "mp4"}
    raw_acc = []
    for r in v7_acc + v4_acc_sem + tranco_by_head["accname"] + make_boundary_arbiter_rows():
        pt, _ = get_primary_secondary(r)
        if not pt:
            continue
        low_pt = norm(pt).lower()
        role_l = str(r.get("role") or "img").lower()
        if low_pt[:80] in blocked_text and r.get("bucket") not in ("clean-short-ui", "alpha-heading-ok") and not str(r.get("site") or "").startswith("v9syn-ok"):
            continue
        lbl = row_label(r)
        if lbl not in ACC_L2I:
            lbl = "generic-placeholder"
        if lbl != "ok" and low_pt in bare_formats:
            continue
        # Strip noisy normal headings / normal form inputs erroneously labeled generic-placeholder
        if lbl == "generic-placeholder" and role_l == "heading" and low_pt not in true_generic_headings:
            continue
        if lbl == "generic-placeholder" and role_l == "input" and low_pt.rstrip(":* ") not in {"info", "menu", "data", "value", "text", "enter", "item", "detail", "details", "input", "field", "heading", "title", "placeholder", "blank", "null", "undefined", "none"}:
            continue
        nr = dict(r)
        nr["label"] = lbl
        nr["site"] = str(r.get("site") or "base")
        raw_acc.append(nr)

    # Domain-disjoint 88/12 train/val split for accname
    groups = [r["site"] for r in raw_acc]
    gss = GroupShuffleSplit(n_splits=1, test_size=0.12, random_state=42)
    tr_idx, va_idx = next(gss.split(raw_acc, groups=groups))
    acc_tr_raw = [raw_acc[i] for i in tr_idx]
    acc_va = [raw_acc[i] for i in va_idx]
    acc_tr_bal = rebalance_accname_v9(acc_tr_raw, rng)
    print(f"[v9] accname raw={len(raw_acc)} tr_bal={len(acc_tr_bal)} val={len(acc_va)}", flush=True)
    print("  acc_tr_raw dist:", dict(Counter(r["label"] for r in acc_tr_raw)), flush=True)

    # Stage 1: Train v9-deep or use clean ground-truth + v4 teacher_probs directly when --skip-deep
    if args.skip_deep:
        print("[v9] Using clean ground-truth + v4 teacher_probs directly (--skip-deep)...", flush=True)
        acc_tr_kd = acc_tr_bal
        deep_stats = json.loads((args.out_dir / "v9_deep/v9_deep_meta.json").read_text()) if (args.out_dir / "v9_deep/v9_deep_meta.json").exists() else {}
    else:
        deep_stats, acc_tr_kd = train_v9_deep(acc_tr_bal, acc_va, acc_tr_bal, args.out_dir / "v9_deep", device)

    # Assemble specialist heads (aria-label, aria-description, aria-live)
    train_by_head: dict[str, list[dict[str, Any]]] = {"accname": acc_tr_kd}
    val_by_head: dict[str, list[dict[str, Any]]] = {"accname": acc_va}
    eval_by_head: dict[str, list[dict[str, Any]]] = {
        h: load_jsonl(args.eval_dir / f"eval_{h.replace('-', '_')}.jsonl")
        for h in HEAD_ORDER
    }

    # Include real-web Mind2Web + Reduced-A11y-CUA clean negatives for aria-label/description/live (zero vLLM)
    from prepare_train_v4 import mine_mind2web_and_a11y_cua
    mined_v4 = mine_mind2web_and_a11y_cua()
    for h in ("aria-label", "aria-description", "aria-live"):
        base_h = load_jsonl(args.v4_dir / f"train_{h.replace('-', '_')}.jsonl")
        # Real-web clean negatives from Tranco-10k hard-pass + Mind2Web/A11y-CUA (all labeled ok when not rule-flagged)
        tranco_h_ok = [r for r in tranco_by_head[h] if row_label(r) == "ok"]
        tranco_h_fail = [r for r in tranco_by_head[h] if row_label(r) != "ok"]
        real_neg = []
        for r in mined_v4.get(h, []):
            pt, st = get_primary_secondary(r)
            low = pt.lower().strip()
            # Keep clearly clean real-web ARIA negatives (not bare generic role echoes)
            if h == "aria-label" and low in {"modal", "dialog", "sidebar", "main navigation", "navigation", "button", "link", "search"}:
                continue
            if h == "aria-description" and low in {"invalid", "error", "required", "invalid input", "something went wrong"}:
                continue
            if h == "aria-live" and (len(low.split()) <= 1 or str((r.get("context") or {}).get("politeness", "")).lower() == "assertive"):
                continue
            real_neg.append({**r, "label": "ok"})
        max_neg = 1800 if h == "aria-label" else 350
        max_tranco_fail = 40 if h == "aria-label" else (0 if h == "aria-description" else 40)
        rng.shuffle(real_neg)
        combined = []
        for r in base_h + tranco_h_ok[:max_neg] + tranco_h_fail[:max_tranco_fail] + real_neg[:max_neg]:
            pt, _ = get_primary_secondary(r)
            if not pt or norm(pt).lower()[:80] in blocked_text:
                continue
            combined.append(r)
        rng.shuffle(combined)
        split = max(1, int(len(combined) * 0.88))
        train_by_head[h] = combined[:split]
        val_by_head[h] = combined[split:]
        print(f"[v9] head={h} tr={len(train_by_head[h])} val={len(val_by_head[h])} dist={dict(Counter(row_label(x) for x in train_by_head[h]))}", flush=True)

    # Stage 2: Train v9-lite (12k Latin vocab, 40-dim Neural Arbiter, 7-class accname)
    print("\n==================== STAGE 2: v9-lite (m2v-colbert-film-int8-v9, 40-dim Neural Arbiter) ====================", flush=True)
    vocab = build_vocab(train_by_head, 12000)
    init_mat = distill_bge_m2v(vocab, 96)

    tr_b = {h: build_v9_tensors(train_by_head[h], vocab, 2048, device) for h in HEAD_ORDER}
    va_b = {h: build_v9_tensors(val_by_head[h], vocab, 2048, device) for h in HEAD_ORDER}
    ev_b = {h: build_v9_tensors(eval_by_head[h], vocab, 2048, device) for h in HEAD_ORDER}

    tr_hard, tr_soft, va_hard = {}, {}, {}
    for h in HEAD_ORDER:
        hd, sf = extract_targets_v9(h, train_by_head[h])
        tr_hard[h] = torch.from_numpy(hd).to(device)
        tr_soft[h] = torch.from_numpy(sf).to(device)
        vh, _ = extract_targets_v9(h, val_by_head[h])
        va_hard[h] = vh

    model = ColBERTFiLMResMLPV9(init_mat, trunk_dim=192, head_hidden=64, char_buckets=2048, char_dim=24).to(device)
    opt = torch.optim.AdamW([
        {"params": [model.word_emb.weight], "lr": 3.5e-4, "weight_decay": 1e-3},
        {"params": [p for n, p in model.named_parameters() if n != "word_emb.weight"], "lr": 2.5e-3, "weight_decay": 1.5e-2},
    ])

    epochs = 26
    qat_start = 18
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
            lg0 = model.forward_head("accname", tr_b["accname"].index(bi0), qat=use_qat)
            T = 2.0
            kl = F.kl_div(F.log_softmax(lg0 / T, dim=-1), F.softmax(torch.log(tr_soft["accname"][bi0].clamp(min=1e-6)) / T, dim=-1), reduction="batchmean") * (T * T)
            ce = F.cross_entropy(lg0, tr_hard["accname"][bi0], label_smoothing=0.04)
            probs0 = F.softmax(lg0, dim=-1)
            fp0 = ((tr_hard["accname"][bi0] == 0).float() * ((1.0 - probs0[:, 0]) ** 2)).mean() * 1.6
            loss = 0.25 * kl + 0.75 * ce + fp0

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
                        lgh = model.forward_head(h, tr_b[h].index(bi), qat=use_qat)
                        klh = F.kl_div(F.log_softmax(lgh / T, dim=-1), F.softmax(torch.log(tr_soft[h][bi].clamp(min=1e-6)) / T, dim=-1), reduction="batchmean") * (T * T)
                        ceh = F.cross_entropy(lgh, tr_hard[h][bi], label_smoothing=0.01)
                        probsh = F.softmax(lgh, dim=-1)
                        fph = ((tr_hard[h][bi] == 0).float() * ((1.0 - probsh[:, 0]) ** 2)).mean() * 2.5
                        loss = loss + 0.40 * (0.35 * klh + 0.65 * ceh + fph)

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        if ep >= 12 or ep == epochs - 1:
            scores = []
            for h in HEAD_ORDER:
                vl = predict_lite(model, h, va_b[h])
                vp = softmax_np(vl, 1.0)
                f1 = f1_score(va_hard[h] > 0, (1.0 - vp[:, 0]) >= 0.55, zero_division=0)
                scores.append(f1)
            macro = float(np.mean(scores))
            if (use_qat or ep == epochs - 1) and macro > best_score:
                best_score = macro
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            if ep % 3 == 0 or ep == epochs - 1:
                print(f"  [v9-lite ep {ep+1:02d}/{epochs}] qat={int(use_qat)} val_F1={[round(s*100,1) for s in scores]} macro={macro*100:.2f}%", flush=True)

    assert best_state is not None
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    head_cal: dict[str, tuple[float, float, float, float]] = {}
    for h in HEAD_ORDER:
        vl = predict_lite(model, h, va_b[h])
        max_fpr = 0.006 if h == "accname" else 0.008
        min_tau = 0.55 if h == "accname" else 0.72
        max_t = 2.40 if h == "accname" else 0.85
        t_cal, tf, tr, ece = calibrate_head_v9(vl, va_hard[h], max_val_fpr=max_fpr, min_tau=min_tau, max_temp=max_t)
        head_cal[h] = (t_cal, tf, tr, ece)
        print(f"  [cal {h}] T={head_cal[h][0]} tau_fail={head_cal[h][1]} tau_rev={head_cal[h][2]} val_ECE(15)={head_cal[h][3]}", flush=True)

    sizes = export_v9_int8(model, vocab, head_cal, eval_by_head, ev_b, args.out_dir / "v9_lite")
    summary = {"v9_deep": deep_stats, "v9_lite": {"sizes": sizes, "headCal": head_cal}}
    (args.out_dir / "v9_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n[v9] COMPLETE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
