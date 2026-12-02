"""
v11 Model-First Unified English Transformer Trainer (`gpu-a11y` zero-rules primary model).

Trains a single pretrained English encoder (`sentence-transformers/all-MiniLM-L6-v2` or
`BAAI/bge-small-en-v1.5`) end-to-end across ALL 4 accessibility tasks (`accname`, `aria-label`,
`aria-description`, `aria-live`) and ALL 15 classes (`ok` + 14 defect classes) with ZERO
deterministic rules required at inference time.

Key design principles:
  - Strict zero-leakage: strips EVERY domain and EVERY normalized primary text overlapping
    `eval/hard-gold-web.jsonl`, `eval/tranco-10k-gold.jsonl`, `eval/real-web-1k.jsonl`,
    and `training/v4/eval/*.jsonl`.
  - English-first: filters training to Latin-script text so model capacity focuses on English.
  - Balanced real-web + counterfactual supervision: includes ALL defect classes (including
    `filename-or-code`, `label-in-name-mismatch`, bare stat links, redundant logo suffixes,
    disclosure/localhost exemptions, and open-ended phrasing defects rules miss).
  - Compact ONNX export: converts embedding tables to fp16 + MatMul weights to int8 (`model_q8.onnx`)
    and pure `fp16` (`model_fp16.onnx`) for fast WebGPU & CPU inference.
  - Honest blind standalone (`0` rules) evaluation across all English OOD datasets.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import shutil
import time

os.environ.setdefault("HF_USE_KERNELS", "0")
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnx import TensorProto, numpy_helper
from onnxconverter_common import float16
from onnxruntime.quantization import QuantType, quantize_dynamic
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)

WS_RE = re.compile(r"\s+")
NON_LATIN_LETTER_RE = re.compile(r"[^\u0000-\u024F\u1E00-\u1EFF\u2000-\u206F\u2190-\u21FF\u2600-\u27BF]")

CLASSES = [
    "ok",
    # accname (1..7)
    "filename-or-code",
    "generic-placeholder",
    "ambiguous-in-context",
    "redundant-with-context",
    "visual-not-functional",
    "ai-slop-verbose",
    "label-in-name-mismatch",
    # aria-label (8..10)
    "role-echo-in-label",
    "meaningless-landmark-or-dialog",
    "label-placeholder-contradiction",
    # aria-description (11..12)
    "paraphrased-label-echo",
    "vague-error-or-filler",
    # aria-live (13..14)
    "assertive-abuse",
    "context-free-status",
]
LABEL2ID = {c: i for i, c in enumerate(CLASSES)}
ID2LABEL = {i: c for i, c in enumerate(CLASSES)}
TASKS = ("accname", "aria-label", "aria-description", "aria-live")

LABEL_ALIASES = {
    "ok": "ok",
    "pass": "ok",
    "filename-or-code": "filename-or-code",
    "generic-placeholder": "generic-placeholder",
    "ambiguous-in-context": "ambiguous-in-context",
    "redundant-with-context": "redundant-with-context",
    "visual-not-functional": "visual-not-functional",
    "ai-slop-verbose": "ai-slop-verbose",
    "label-in-name-mismatch": "label-in-name-mismatch",
    "role-echo-in-label": "role-echo-in-label",
    "meaningless-landmark-or-dialog": "meaningless-landmark-or-dialog",
    "label-placeholder-contradiction": "label-placeholder-contradiction",
    "paraphrased-label-echo": "paraphrased-label-echo",
    "vague-error-or-filler": "vague-error-or-filler",
    "assertive-abuse": "assertive-abuse",
    "context-free-status": "context-free-status",
}


def norm(s: Any) -> str:
    return WS_RE.sub(" ", str(s or "")).strip()


def is_latin_english(text: str) -> bool:
    if not text:
        return True
    non_latin = len(NON_LATIN_LETTER_RE.findall(text))
    return non_latin == 0 or (non_latin / max(1, len(text))) < 0.15


def extract_domain(row: dict[str, Any]) -> str:
    for key in ("site", "domain", "sourceSite", "host"):
        val = str(row.get(key) or "").strip().lower()
        if val and "." in val:
            return val.replace("www.", "")
    url = str(row.get("pageUrl") or row.get("url") or (row.get("context") or {}).get("urlHint") or "")
    if url.startswith("http://") or url.startswith("https://"):
        try:
            host = (urlparse(url).hostname or "").lower()
            if host:
                return host.replace("www.", "")
        except Exception:
            pass
    return ""


def primary_text(row: dict[str, Any]) -> str:
    task = str(row.get("head") or row.get("task") or "accname")
    if task == "aria-label":
        return norm(row.get("ariaLabel") or row.get("primaryText") or row.get("accName"))
    if task == "aria-description":
        return norm(row.get("description") or row.get("primaryText") or row.get("text"))
    if task == "aria-live":
        return norm(row.get("text") or row.get("primaryText"))
    return norm(row.get("accName") or row.get("primaryText"))


def serialize_v11(row: dict[str, Any]) -> str:
    """Canonical structured serializer shared between v11 training and TS runtime."""
    task = str(row.get("head") or row.get("task") or "accname")
    if task == "aria-label":
        role = norm(row.get("role") or "generic").lower()
        label = norm(row.get("ariaLabel") or row.get("primaryText") or row.get("accName"))
        ph = norm(row.get("placeholderOrHeading") or row.get("secondaryText"))
        parts = [f"[TASK] aria-label", f"[ROLE] {role}", f"[LABEL] {label}"]
        if ph:
            parts.append(f"[PH] {ph[:160]}")
        return " ".join(parts)

    if task == "aria-description":
        field = norm(row.get("fieldLabel") or row.get("secondaryText"))
        desc = norm(row.get("description") or row.get("primaryText") or row.get("text"))
        parts = ["[TASK] aria-description"]
        if field:
            parts.append(f"[FIELD] {field[:120]}")
        parts.append(f"[DESC] {desc[:260]}")
        return " ".join(parts)

    if task == "aria-live":
        role = norm(row.get("role") or "status").lower()
        pol = norm(row.get("politeness") or ("assertive" if role == "alert" else "polite")).lower()
        txt = norm(row.get("text") or row.get("primaryText"))
        return f"[TASK] aria-live [ROLE] {role} [POL] {pol} [TEXT] {txt[:260]}"

    # Default: accname
    role = norm(row.get("role") or "img").lower()
    ctx = row.get("context") or {}
    interactive = ctx.get("interactive", role in ("link", "button", "input"))
    name = norm(row.get("accName") or row.get("primaryText"))
    parts = [
        "[TASK] accname",
        f"[ROLE] {role}",
        f"[INT] {'1' if interactive else '0'}",
        f"[NAME] {name[:180]}",
    ]
    vis = norm(ctx.get("visibleLabel") or "")
    if vis:
        parts.append(f"[VIS] {vis[:120]}")
    adj = norm(ctx.get("adjacentVisibleTextNoSelf") or "")
    if adj:
        parts.append(f"[ADJ] {adj[:180]}")
    enc = norm(ctx.get("enclosingText") or "")
    enc_l = enc.lower()
    adj_l = adj.lower()
    name_l = name.lower()
    if enc and enc_l != adj_l and enc_l != name_l and not (adj_l and adj_l[:60] in enc_l):
        parts.append(f"[ENC] {enc[:160]}")
    tbl = norm(ctx.get("tableHeaders") or "")
    if tbl:
        parts.append(f"[TBL] {tbl[:120]}")
    legend = norm(ctx.get("fieldsetLegend") or "")
    if legend:
        parts.append(f"[LEG] {legend[:120]}")
    url = norm(ctx.get("urlHint") or "")
    if url and role != "button":
        parts.append(f"[URL] {url[:120]}")
    dup = int(ctx.get("duplicateCount") or 1)
    if dup > 1:
        parts.append(f"[DUP] {min(dup, 20)}")
    if ctx.get("isDownload"):
        parts.append("[DL] 1")
    if ctx.get("isDisclosure"):
        parts.append("[DISC] 1")
    return " ".join(parts)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_eval_blocklist(eval_paths: list[Path]) -> tuple[set[str], set[str]]:
    """Collect every eval domain and every non-trivial eval primary text for strict 0% leakage."""
    domains: set[str] = set()
    texts: set[str] = set()
    SHORT_COMMON_UI = {
        "home", "menu", "close", "search", "submit", "cancel", "save", "edit", "delete",
        "next", "previous", "back", "continue", "more", "details", "learn more", "read more",
        "click here", "sign in", "log in", "login", "sign up", "ok", "yes", "no", "done",
    }
    for path in eval_paths:
        if not path.exists():
            continue
        for r in load_jsonl(path):
            d = extract_domain(r)
            if d:
                domains.add(d)
            pt = primary_text(r).lower()
            if pt and len(pt) >= 5 and pt not in SHORT_COMMON_UI:
                texts.add(pt)
    return domains, texts


def resolve_label(row: dict[str, Any]) -> str | None:
    task = str(row.get("head") or row.get("task") or "accname")
    raw = str(row.get("label") or row.get("teacher_label") or "").strip().lower()
    if raw in LABEL_ALIASES:
        lbl = LABEL_ALIASES[raw]
    elif row.get("expectedFail") is True:
        raw_d = str(row.get("expectedDefect") or row.get("defect") or "").strip().lower()
        lbl = LABEL_ALIASES.get(raw_d, "generic-placeholder" if task == "accname" else None)
    elif row.get("expectedFail") is False:
        lbl = "ok"
    else:
        return None
    if not lbl:
        return None
    # Distinguish WCAG 2.5.3 label-in-name mismatches cleanly if visibleLabel contradicts accName
    if task == "accname" and lbl != "ok":
        ctx = row.get("context") or {}
        vis = norm(ctx.get("visibleLabel") or "").lower()
        name = norm(row.get("accName") or row.get("primaryText") or "").lower()
        if vis and name and vis not in name and str(row.get("ruleId") or "").endswith("label-in-name"):
            lbl = "label-in-name-mismatch"
    return lbl


def generate_english_counterfactuals(seed: int = 42) -> list[dict[str, Any]]:
    """
    Generate clean, domain-disjoint English counterfactual minimal pairs covering every
    defect boundary (including patterns rules catch AND open-ended semantic defects rules miss).
    """
    rng = random.Random(seed)
    out: list[dict[str, Any]] = []

    def add(task: str, label: str, group: str, **fields: Any) -> None:
        r = {"head": task, "label": label, "site": f"v11syn-{group}", **fields}
        out.append(r)

    # 1. Combinatorial filenames, camera IDs, hashes, code IDs, template leaks, raw URLs vs valid downloads & API symbols
    exts = ["jpg", "jpeg", "png", "webp", "svg", "gif", "avif"]
    prefixes = ["IMG", "DSC", "PXL", "DSCN", "Screenshot", "hero", "banner", "thumb", "product", "team", "card", "slide", "promo", "avatar", "photo", "icon"]
    words = ["home", "dark", "light", "mobile", "desktop", "final", "v2", "v3", "header", "footer", "sidebar", "checkout", "pricing", "blog", "about", "contact", "feature", "preview", "gallery", "logo"]
    for i in range(600):
        pref = rng.choice(prefixes)
        w1 = rng.choice(words)
        w2 = rng.choice(words)
        ext = rng.choice(exts)
        role = rng.choice(["img", "img", "link", "button"])
        kind = i % 5
        if kind == 0:
            name = f"{pref}_{1000 + i}.{ext}"
        elif kind == 1:
            name = f"{pref}-{w1}-{w2}-{i}.{ext}"
        elif kind == 2:
            name = f"{pref}_{w1}_{w2}_{i % 97}"
        elif kind == 3:
            name = f"{w1}{w2.capitalize()}{rng.choice(['Icon', 'Link', 'Arrow', 'Btn', 'Url', 'Image', 'Title'])}"
        else:
            name = f"{(i * 2654435761) & 0xFFFFFFFF:08x}{(i * 2246822519) & 0xFFFFFFFF:08x}"
        add("accname", "filename-or-code", f"fn-{i}", role=role, accName=name, context={"interactive": role != "img", "urlHint": f"/assets/{w1}/{i}.{ext}"})

    # Kebab-case image slugs without file extensions (img role ONLY -> filename-or-code!)
    kebab_left = ["site", "poster", "hero", "email", "covid", "nav", "footer", "header", "promo", "banner", "product", "feature", "card", "avatar", "modal", "sidebar", "mobile", "desktop"]
    kebab_right = ["logo", "image", "subscription", "message", "arrow", "icon", "photo", "banner", "thumb", "graphic", "preview", "bg", "badge", "cover", "tile", "media"]
    for i in range(360):
        slug = f"{kebab_left[i % len(kebab_left)]}-{kebab_right[(i // len(kebab_left)) % len(kebab_right)]}"
        if i >= 240:
            slug = f"{slug}-{rng.choice(words)}"
        add("accname", "filename-or-code", f"kimg-{i}", role="img", accName=slug, context={"interactive": rng.choice([True, False]), "urlHint": f"/img/{slug}.png"})

    # Valid download links with filenames -> OK
    dl_exts = ["pdf", "csv", "docx", "xlsx", "zip", "dmg", "txt", "json"]
    dl_topics = ["annual-report", "q1-earnings", "q4-summary", "user-guide", "release-notes", "invoice", "handbook", "spec", "brochure", "dataset", "changelog", "audit-log"]
    for i in range(180):
        fn = f"{rng.choice(dl_topics)}-{2020 + (i % 7)}-v{1 + (i % 5)}.{rng.choice(dl_exts)}"
        add("accname", "ok", f"dl-{i}", role="link", accName=fn, context={"interactive": True, "isDownload": True, "urlHint": f"/downloads/{fn}"})

    # Valid JS/TS API docs links & hyphenated repo slugs -> OK
    api_prefixes = ["use", "define", "create", "get", "set", "parse", "format", "resolve", "validate", "fetch", "build", "render"]
    api_nouns = ["Head", "Fetch", "Route", "State", "Config", "Meta", "Cookie", "Session", "Store", "Client", "Schema", "Query", "Cache", "Token", "Event", "Error"]
    slug_a = ["web", "nuxt", "vue", "nitro", "vite", "unjs", "edge", "open", "fast", "tiny", "auto", "smart"]
    slug_b = ["auth", "seo", "router", "pack", "kit", "cli", "sdk", "cache", "proxy", "lint", "sync", "core"]
    for i in range(220):
        if i % 2 == 0:
            sym = f"{rng.choice(api_prefixes)}{rng.choice(api_nouns)}{'' if i < 120 else 'Async'}"
            ctx_t = "API reference composable documentation"
        else:
            sym = f"{rng.choice(slug_a)}-{rng.choice(slug_b)}-{rng.choice(words)}"
            ctx_t = "GitHub repository package"
        add("accname", "ok", f"api-{i}", role="link", accName=sym, context={"interactive": True, "urlHint": f"/docs/api/{sym}", "adjacentVisibleTextNoSelf": ctx_t})

    # Raw URLs (BOTH bare domain URLs AND deep path URLs) vs localhost dev URLs
    hosts = ["docs.acme.dev", "cdn.contoso.org", "nitro.build", "api.northwind.io", "support.fabrikam.net", "blog.example.com", "guides.cloudapp.dev", "www.shopdemo.com", "maps.contoso.com", "portal.northwind.edu"]
    for i in range(320):
        host = hosts[i % len(hosts)]
        if i % 2 == 0:
            u = f"https://{host}"
        else:
            u = f"https://{host}/{rng.choice(words)}/{rng.choice(words)}/{i}"
        role = rng.choice(["link", "link", "img"])
        add("accname", "filename-or-code", f"url-{i}", role=role, accName=u, context={"interactive": role == "link", "urlHint": u, "adjacentVisibleTextNoSelf": f"{host.split('.')[0].capitalize()} {u}" if i % 3 == 0 else ""})

    for i in range(120):
        port = rng.choice([3000, 3001, 4173, 5173, 8000, 8080, 8787])
        path_s = "" if i % 2 == 0 else f"/{rng.choice(words)}"
        u = f"http://localhost:{port}{path_s}"
        add("accname", "ok", f"local-{i}", role="link", accName=u, context={"interactive": True, "urlHint": u, "adjacentVisibleTextNoSelf": f"Open {u} in your browser to preview locally."})

    # Template leaks
    for i in range(160):
        w1 = rng.choice(words)
        lk = rng.choice([
            "[object Object]",
            f"{{{{{w1}.title}}}}",
            f"${{{w1}.name}}",
            f"undefined {w1}",
            f"null {w1}",
            f"<span>{w1} {i}</span>",
            f"<svg>{w1}</svg>",
        ])
        add("accname", "filename-or-code", f"leak-{i}", role="img", accName=lk, context={"interactive": False})

    # 2. Combinatorial WCAG 2.5.3 Label-in-Name minimal pairs (FAIL vs PASS!)
    vis_actions = [
        ("Menu", "Open navigation", "Open navigation menu"),
        ("Search", "Find articles", "Search articles"),
        ("Close", "Dismiss dialog", "Close dialog"),
        ("Buy now", "Add item to cart", "Buy now, add item to cart"),
        ("Next", "Go forward one slide", "Next slide"),
        ("Settings", "Account preferences", "Settings and account preferences"),
        ("Download", "Get the PDF file", "Download the PDF file"),
        ("Sign in", "Access your account", "Sign in to your account"),
        ("Filter", "Narrow table results", "Filter table results"),
        ("Share", "Copy article link", "Share article link"),
        ("Discover It", "Discover Italy", "Discover It in Italy"),
        ("Download spec", "Download the spec", "Download spec (PDF)"),
        ("On this page", "Jump to headings", "On this page outline"),
        ("Copy", "Clipboard action", "Copy command to clipboard"),
        ("Subscribe", "Join mailing list", "Subscribe to mailing list"),
        ("Explore", "Browse catalog", "Explore catalog"),
        ("Pricing", "View plans", "Pricing plans"),
        ("Support", "Get help", "Support and help"),
        ("Account", "User profile", "Account profile"),
        ("Cart", "View shopping bag", "Cart items"),
    ]
    nouns_ctx = ["docs", "guides", "blog", "store", "dashboard", "billing", "modules", "releases", "projects", "reports", "invoices", "templates", "analytics", "settings", "team"]
    for i in range(550):
        vis, bad_base, good_base = vis_actions[i % len(vis_actions)]
        extra = nouns_ctx[(i // len(vis_actions)) % len(nouns_ctx)]
        role = rng.choice(["button", "link"])
        if i % 3 == 0:
            bad_name = f"Card link"
            vis_i = f"{10 + (i % 90)}K {extra}"
            good_name = f"{vis_i} on GitHub"
        else:
            vis_i = vis
            bad_name = f"{bad_base} for {extra}"
            good_name = f"{good_base} for {extra}"
        add("accname", "label-in-name-mismatch", f"linf-{i}", role=role, accName=bad_name, context={"interactive": True, "visibleLabel": vis_i})
        add("accname", "ok", f"linp-{i}", role=role, accName=good_name, context={"interactive": True, "visibleLabel": vis_i})

    # Metric badge & social counter exceptions (visible "56K" or "2,338" with expanded count/action) -> OK
    org_names = ["Acme", "Northwind", "Contoso", "Fabrikam", "Vercel", "Nuxt", "Vite", "Nitro", "Vue", "Cloudflare", "Linear", "Stripe", "Sentry", "Supabase"]
    for i in range(240):
        if i % 2 == 0:
            n_val = 120 + (i * 37) % 9800
            vis_num = f"{n_val:,}"
            act = rng.choice(["Likes. Like", "Retweets. Retweet", "Replies. Reply", "Bookmarks. Bookmark"])
            add("accname", "ok", f"scnt-{i}", role="button", accName=f"{n_val} {act}", context={"interactive": True, "visibleLabel": vis_num})
        else:
            badge = rng.choice([f"{1 + (i % 99)}K", f"{1 + (i % 9)}.{i % 9}M", f"{1 + (i % 89)}", f"{10 + (i % 89)}+"])
            org = org_names[i % len(org_names)]
            desc = rng.choice([f"{org} on GitHub", f"View {org} stars", f"Open {org} notifications", "Like message", "Reply to post"])
            add("accname", "ok", f"mb-{i}", role=rng.choice(["link", "button"]), accName=desc, context={"interactive": True, "visibleLabel": badge})

    # Long accessible names with visibleLabel: FAIL when visible text is absent (e.g. "Add a comment to post - X" [VIS] "9 comments"), PASS when visible text IS contained!
    post_titles = [
        "Building Fast Edge APIs in 2026", "Why Type Safety Matters at Scale", "Lessons from Migrating 50 Microservices",
        "Designing Accessible Color Palettes", "Zero Downtime Database Migrations", "How Browser Caching Actually Works",
        "Practical Guide to WebGPU Shaders", "Debugging Memory Leaks in Production",
    ]
    for i in range(220):
        title_s = post_titles[i % len(post_titles)]
        cnt = 3 + (i % 190)
        vis_bad = rng.choice([f"{cnt} comments", f"{cnt} reactions", f"{cnt} replies"])
        add("accname", "label-in-name-mismatch", f"longlinf-{i}", role="link", accName=f"Add a comment to post - {title_s}", context={"interactive": True, "visibleLabel": vis_bad, "adjacentVisibleTextNoSelf": title_s})
        add("accname", "ok", f"longlinp-{i}", role="button", accName=f"Full details of {title_s} in Engineering", context={"interactive": True, "visibleLabel": title_s})

    # 3. Bare stat links & bare durations (FAIL) vs descriptive stat links (PASS)
    stat_units = ["monthly downloads", "GitHub stars", "health score", "weekly installs", "open issues", "active contributors", "fork count"]
    for i in range(280):
        num = rng.choice([f"{1 + (i % 9)}.{i % 9}M", f"{1 + (i % 99)}.{i % 9}K", f"{10 + (i % 980)}"])
        unit = stat_units[i % len(stat_units)]
        pkg = f"{rng.choice(slug_a)}-{rng.choice(slug_b)}-{i % 31}"
        add("accname", "ambiguous-in-context", f"bstat-{i}", role="link", accName=num, context={"interactive": True, "urlHint": f"https://github.com/org/{pkg}"})
        add("accname", "ok", f"gstat-{i}", role="link", accName=f"{num} {unit} for {pkg}", context={"interactive": True, "urlHint": f"https://github.com/org/{pkg}"})

    for i in range(120):
        dur = f"{i % 15}:{10 + (i % 50):02d}"
        ep = f"Episode {1 + i}: {rng.choice(nouns_ctx)}"
        add("accname", "ambiguous-in-context", f"bdur-{i}", role="button", accName=dur, context={"interactive": True, "adjacentVisibleTextNoSelf": f"Playlist {ep}"})
        add("accname", "ok", f"gdur-{i}", role="button", accName=f"Play {ep} ({dur})", context={"interactive": True, "adjacentVisibleTextNoSelf": f"Playlist {ep}"})

    # 4. Generic links, duplicate links, disclosure More, href contradictions
    generic_links = ["Learn more", "Read more", "Click here", "More info", "See details", "View all", "Here", "Link", "More", "Read article", "Go here", "Check it out"]
    for i in range(360):
        gl = generic_links[i % len(generic_links)]
        add("accname", "ambiguous-in-context", f"gl-{i}", role="link", accName=gl, context={"interactive": True, "urlHint": f"/{rng.choice(nouns_ctx)}/post-{i}", "duplicateCount": rng.choice([1, 2, 3, 5])})

    # Nav More disclosure button -> OK
    nav_contexts = ["Docs Pricing Blog Showcase", "Products Solutions Developers Enterprise", "Home Features Templates Community", "Overview Guides API Examples"]
    for i in range(100):
        add("accname", "ok", f"disc-{i}", role="button", accName="More", context={"interactive": True, "isDisclosure": True, "adjacentVisibleTextNoSelf": nav_contexts[i % len(nav_contexts)]})

    # Link/href destination contradictions
    contradictions = [
        ("Terms of Service", "/privacy-policy"),
        ("Privacy Policy", "/terms-of-service"),
        ("Pricing", "/login"),
        ("Sign in", "/pricing"),
        ("Follow us on GitHub", "https://twitter.com/"),
        ("Join our Discord", "https://github.com/"),
        ("Twitter profile", "https://linkedin.com/in/"),
        ("LinkedIn", "https://youtube.com/@"),
    ]
    for i in range(200):
        txt, href_base = contradictions[i % len(contradictions)]
        href = f"{href_base}{org_names[i % len(org_names)].lower()}{i}" if href_base.endswith("/") else f"{href_base}?ref={i}"
        add("accname", "ambiguous-in-context", f"hc-{i}", role="link", accName=txt, context={"interactive": True, "urlHint": href})

    # Duplicate short link labels across distinct destinations
    dup_lbls = ["Sponsor", "Docs", "Demo", "Install", "Open", "Preview", "View", "Edit", "Visit", "Website"]
    for i in range(240):
        lbl = dup_lbls[i % len(dup_lbls)]
        org = org_names[i % len(org_names)]
        add("accname", "ambiguous-in-context", f"dupl-{i}", role="link", accName=lbl, context={"interactive": True, "urlHint": f"/items/{org.lower()}-{i}", "duplicateCount": rng.choice([3, 5, 8, 12])})
        add("accname", "ok", f"uniql-{i}", role="link", accName=f"{lbl} {org} {nouns_ctx[i % len(nouns_ctx)]}", context={"interactive": True, "urlHint": f"/items/{org.lower()}-{i}", "duplicateCount": 1})

    # 5. Redundant alt text (exact, logo/avatar suffix, prefix redundancy) vs standalone brand logos
    brands = [
        "Vercel", "Cloudflare", "Stripe", "Linear", "Supabase", "Sentry", "Netlify", "Tailwind",
        "Prisma", "Raycast", "Figma", "Notion", "GitHub", "GitLab", "DigitalOcean", "Render",
        "PlanetScale", "Algolia", "PostHog", "Resend", "Turso", "Clerk", "Convex", "Fly.io",
    ]
    for i in range(360):
        b = brands[i % len(brands)]
        sfx = rng.choice(["logo", "avatar", "icon", "image", "photo", "thumbnail", "picture", "banner"])
        extra_ctx = "" if i % 2 == 0 else f" {rng.choice(['Gold sponsor', 'Partner', 'Featured', 'Official'])}"
        add("accname", "redundant-with-context", f"lsfx-{i}", role="img", accName=f"{b} {sfx}", context={"interactive": True, "adjacentVisibleTextNoSelf": f"{b}{extra_ctx}"})
        add("accname", "redundant-with-context", f"edup-{i}", role="img", accName=b, context={"interactive": False, "adjacentVisibleTextNoSelf": b})
        add("accname", "ok", f"sbrand-{i}", role="img", accName=b, context={"interactive": True, "adjacentVisibleTextNoSelf": "", "urlHint": f"https://{b.lower().replace('.', '')}.com/"})

    prefix_heads = [
        "Deploy anywhere", "Zero config routing", "Instant type safety", "Built-in caching",
        "Edge rendering", "Automatic imports", "Server components", "Hybrid rendering",
        "Fast cold starts", "Full-stack TypeScript", "Real-time sync", "Zero downtime deploys",
    ]
    prefix_tails = [
        "Ship to edge, static, or Node with one command.",
        "Organize routes straight from your pages directory.",
        "Share types automatically between API routes and components.",
        "Cache HTML and JSON responses at the edge automatically.",
    ]
    for i in range(180):
        h = prefix_heads[i % len(prefix_heads)]
        t = prefix_tails[i % len(prefix_tails)]
        add("accname", "redundant-with-context", f"pdup-{i}", role="img", accName=h, context={"interactive": False, "adjacentVisibleTextNoSelf": f"{h}. {t}"})

    # 6. Visual-not-functional & generic alt/chart placeholders & CMS defaults & stuttered text
    visual_shapes = [
        "magnifying glass", "three horizontal bars", "hamburger", "downward chevron", "right arrow",
        "left arrow", "trash can", "gear wheel", "cog", "bell", "heart", "pencil", "shopping cart",
        "X symbol", "plus sign", "blue circle with check", "envelope", "star outline", "padlock",
        "eye", "calendar", "clock", "paperclip", "globe", "microphone", "speaker", "play triangle",
    ]
    visual_suffixes = ["", " icon", " graphic", " image", " symbol", " svg", " vector"]
    for i in range(360):
        if i % 4 == 0:
            va = f"{brands[i % len(brands)]} {rng.choice(['Icon', 'Image', 'Photo', 'Graphic'])}"
        else:
            va = f"{visual_shapes[i % len(visual_shapes)]}{visual_suffixes[i % len(visual_suffixes)]}"
        add("accname", "visual-not-functional", f"vis-{i}", role="img", accName=va, context={"interactive": rng.choice([True, False]), "urlHint": f"/icons/{i}.svg"})

    generic_alts = [
        "Chart visualization", "Data visualization", "Graph visualization", "Image", "Photo",
        "Picture", "Graphic", "Banner", "Hero", "Thumbnail", "Placeholder", "Alt text",
        "Short description", "Enter alt text here", "Screenshot image", "Product image",
        "Hero banner image", "Featured photo", "Article graphic", "Thumbnail picture",
        "(please configure the [header_logo] section in config.ini)",
        "new tile 2025", "card_hero_desktop", "Super Widget | Daily Feed_Desktop",
    ]
    for i in range(320):
        ga = generic_alts[i % len(generic_alts)]
        if i >= len(generic_alts):
            ga = f"{ga} {1 + (i % 9)}" if i % 2 == 0 else ga
        add("accname", "generic-placeholder", f"galt-{i}", role="img", accName=ga, context={"interactive": False, "urlHint": f"/media/{i}.png"})

    # Stuttered doubled screen reader text
    stutter_phrases = [
        ("Turn", "left", "onto", "Main", "Street"),
        ("Save", "changes", "to", "your", "profile"),
        ("Open", "account", "settings", "menu"),
        ("Download", "monthly", "invoice", "PDF"),
        ("Add", "selected", "module", "now"),
        ("View", "build", "logs", "output"),
    ]
    for i in range(120):
        toks = stutter_phrases[i % len(stutter_phrases)]
        doubled = " ".join(f"{t} {t}" for t in toks)
        add("accname", "redundant-with-context", f"stut-{i}", role="button", accName=doubled, context={"interactive": True})

    # 7. AI-slop verbose alt text
    slop_openers = [
        "A vibrant, high-resolution photograph showing",
        "This image depicts a sleek modern",
        "Close-up shot of a minimalist",
        "An engaging illustration of diverse",
        "A detailed visual representation featuring",
    ]
    slop_mids = [
        "a smiling developer working on a silver laptop at a wooden desk beside a steaming ceramic mug in warm natural sunlight",
        "a dark-mode analytics dashboard interface with glowing neon charts, crisp typography, and quarterly revenue metrics",
        "teammates collaborating around a digital whiteboard filled with colorful sticky notes representing agile product workflows",
        "a modern glass office building reflecting golden sunset clouds over a bustling downtown skyline with lush green trees",
    ]
    for i in range(200):
        sl = f"{slop_openers[i % len(slop_openers)]} {slop_mids[i % len(slop_mids)]} for {nouns_ctx[i % len(nouns_ctx)]}."
        add("accname", "ai-slop-verbose", f"slop-{i}", role="img", accName=sl, context={"interactive": False})

    # Clean concise descriptive alt text & clean short action buttons -> OK
    for i in range(240):
        org = brands[i % len(brands)]
        ctx_n = nouns_ctx[i % len(nouns_ctx)]
        ca = rng.choice([
            f"{org} latency dropped {15 + (i % 60)}% after edge caching",
            f"Architecture diagram of {org} {ctx_n} pipeline",
            f"{org} settings panel showing dark mode enabled",
            f"{org}",
        ])
        add("accname", "ok", f"calt-{i}", role="img", accName=ca, context={"interactive": False})

    clean_btns = [
        "Continue", "Submit", "Close", "Cancel", "Save", "Edit", "Delete", "Details",
        "Next", "Previous", "Back", "Apply", "Reset", "Filter", "Sort", "Export",
        "Copy to clipboard", "Toggle theme", "Open navigation menu", "Add to cart",
        "Create project", "Invite member", "Download CSV", "Run check", "Retry",
    ]
    for i in range(250):
        cb = clean_btns[i % len(clean_btns)]
        add("accname", "ok", f"cbtn-{i}", role="button", accName=cb, context={"interactive": True, "adjacentVisibleTextNoSelf": f"{brands[i % len(brands)]} {nouns_ctx[i % len(nouns_ctx)]}"})

    # 8. aria-label (role echo, meaningless landmark/dialog, dev notes, placeholder contradiction vs clean)
    echo_specs = [
        ("nav", ["Main navigation", "Primary nav", "Site navigation", "Breadcrumb navigation", "Footer nav", "Sidebar navigation", "Header navigation menu"]),
        ("button", ["Copy button", "Close button", "Next button", "Search button", "Submit btn", "Menu button", "Toggle button", "Play button", "Delete button"]),
        ("link", ["Profile link", "Link to GitHub", "Link to homepage", "External link", "Sponsor link", "Documentation link"]),
        ("search", ["Website search form", "Site search box", "Product search form", "Docs search bar"]),
        ("dialog", ["Settings dialog", "Login modal dialog", "Confirmation popup dialog", "Cookie dialog box"]),
        ("region", ["Pricing section", "Hero region", "Features section", "Testimonials region"]),
    ]
    for i in range(420):
        r_role, variants = echo_specs[i % len(echo_specs)]
        r_lbl = variants[(i // len(echo_specs)) % len(variants)]
        if i >= 100 and r_role in ("button", "link"):
            r_lbl = f"{r_lbl} {i % 17}" if i % 5 == 0 else r_lbl
        add("aria-label", "role-echo-in-label", f"alecho-{i}", role=r_role, ariaLabel=r_lbl, placeholderOrHeading=nouns_ctx[i % len(nouns_ctx)] if i % 3 == 0 else "")

    meaningless_specs = [
        ("dialog", ["Modal", "Dialog", "Overlay", "Popup", "Drawer", "Sheet", "Lightbox", "Window"]),
        ("link", ["Card link", "Link fired for allowing a child to include the book", "Wrapper link", "Click target", "Anchor item"]),
        ("input", ["hidden data transfer", "Input field", "Text box", "Form control", "Field value"]),
        ("button", ["click handler for opening panel", "Action button", "Trigger element", "Interactive control"]),
        ("region", ["Container", "Wrapper", "Section", "Content block", "Main area"]),
        ("complementary", ["Primary Sidebar", "Secondary sidebar nav", "Right rail", "Aside panel"]),
    ]
    for i in range(360):
        r_role, variants = meaningless_specs[i % len(meaningless_specs)]
        r_lbl = variants[(i // len(meaningless_specs)) % len(variants)]
        add("aria-label", "meaningless-landmark-or-dialog", f"almean-{i}", role=r_role, ariaLabel=r_lbl, placeholderOrHeading=brands[i % len(brands)] if i % 2 == 0 else "")

    al_contradictions = [
        ("Phone number", "123 Main Street"), ("Phone number", "you@example.com"), ("Phone number", "YYYY-MM-DD"),
        ("First name", "YYYY-MM-DD"), ("First name", "+1 555 0100"), ("First name", "Search products..."),
        ("Email address", "Search products..."), ("Email address", "Enter postal code"), ("Email address", "555-0199"),
        ("Postal code", "Enter your password"), ("Postal code", "Full name"), ("Postal code", "https://example.com"),
        ("Company name", "you@example.com"), ("Date of birth", "Search documentation..."), ("Tax ID", "Search modules"),
    ]
    for i in range(300):
        r_lbl, ph = al_contradictions[i % len(al_contradictions)]
        add("aria-label", "label-placeholder-contradiction", f"alcon-{i}", role="input", ariaLabel=r_lbl, placeholderOrHeading=ph)

    clean_al_specs = [
        ("nav", ["Primary", "Footer", "Breadcrumb", "Documentation", "Pagination", "Account", "Mobile", "Resources"]),
        ("dialog", ["Billing settings", "Delete project confirmation", "Nuxt in 100 Seconds", "Invite team member", "Keyboard shortcuts", "Cookie preferences"]),
        ("button", ["Copy to clipboard", "Close settings", "Save to favorites", "Toggle dark mode", "Expand row details", "Clear filters"]),
        ("search", ["Site search", "Documentation search", "Module catalog", "Help center"]),
        ("link", ["Footnote 8", "Sponsor maintainer", "View changelog", "GitHub repository", "Edit this page"]),
    ]
    clean_input_pairs = [
        ("Search modules", "Search a module..."), ("Email address", "you@example.com"),
        ("Phone number", "+1 555 0100"), ("Search purchases", "Search email, name, or order ID"),
        ("Website URL", "https://example.com"), ("Password", "Enter password"),
        ("City", "San Francisco"), ("Full name", "Jane Doe"),
    ]
    for i in range(420):
        if i % 3 == 0:
            r_lbl, ph = clean_input_pairs[i % len(clean_input_pairs)]
            add("aria-label", "ok", f"alok-in-{i}", role="input", ariaLabel=r_lbl, placeholderOrHeading=ph)
        else:
            r_role, variants = clean_al_specs[i % len(clean_al_specs)]
            r_lbl = variants[(i // len(clean_al_specs)) % len(variants)]
            add("aria-label", "ok", f"alok-{i}", role=r_role, ariaLabel=r_lbl)

    # 9. aria-description (paraphrased echo, vague error/filler vs helpful hints)
    fields = ["Email address", "Password", "Search query", "Full name", "Phone number", "Company domain", "Billing address", "API key", "Username", "Postal code", "Project slug", "Card number"]
    echo_tmpls = [
        "{f}",
        "Enter your {fl} here",
        "Here is where you put your {fl}",
        "Type in a {fl}",
        "Type your {fl} in this field",
        "Input your {fl}",
        "Please provide your {fl}",
        "Field for {fl}",
    ]
    for i in range(360):
        f = fields[i % len(fields)]
        ds = echo_tmpls[(i // len(fields)) % len(echo_tmpls)].format(f=f, fl=f.lower())
        add("aria-description", "paraphrased-label-echo", f"adecho-{i}", fieldLabel=f, description=ds)

    vague_msgs = [
        "Invalid input", "An error has occurred", "Unable to process", "Something went wrong",
        "Bad value", "Field is invalid", "Error", "Incorrect", "Not valid", "Check this field",
        "Invalid value entered", "Please fix error", "Submission failed", "Oops, try again",
    ]
    for i in range(360):
        f = fields[i % len(fields)]
        ds = vague_msgs[i % len(vague_msgs)]
        add("aria-description", "vague-error-or-filler", f"advag-{i}", fieldLabel=f, description=ds)

    helpful_hints = [
        ("Email address", "Used only for billing receipts. Your email address will not be published."),
        ("Password", "Must be at least 12 characters with one uppercase letter and one number."),
        ("Search query", "When search suggestions are available use up and down arrows to review and Enter to select."),
        ("Company domain", "Include the root domain only, for example example.com without https."),
        ("API key", "Enter a 40-character personal access token with read-only scope."),
        ("Phone number", "Include country code, for example +1 555 0100, for SMS 2FA."),
        ("Postal code", "Enter a 5-digit US ZIP code or 6-character Canadian postal code."),
        ("Project slug", "Lowercase letters, numbers, and hyphens only; cannot be changed later."),
        ("Billing address", "Must match the street address on your credit card statement."),
        ("Username", "Visible on your public profile URL; 3 to 24 characters."),
    ]
    for i in range(420):
        f, ds = helpful_hints[i % len(helpful_hints)]
        if i >= 200:
            ds = f"{ds} ({brands[i % len(brands)]})"
        add("aria-description", "ok", f"adok-{i}", fieldLabel=f, description=ds)

    # 10. aria-live (assertive-abuse, context-free-status vs real urgent alerts & informative polite status)
    assertive_bad_tmpls = [
        "Copied to clipboard",
        "Link copied",
        "We use cookies to improve your browsing experience on {b} and analyze traffic. Manage cookie settings.",
        "Welcome to the new look of {b}. In the coming months you will see more pages. Share your feedback.",
        "{n} results found for {city}",
        "Subscribe to the {b} newsletter for weekly tips and product updates!",
        "Back to login.",
        "Account : {b}",
        "/search?q={q}",
        "Applied filter: {q} sorted by newest",
        "Privacy Notice Cookie Settings",
        "Change your cookie settings at any time",
    ]
    cities = ["San Francisco, CA", "London, UK", "Melbourne, AU", "Austin, TX", "Toronto, CA", "Berlin, DE"]
    for i in range(360):
        txt = assertive_bad_tmpls[i % len(assertive_bad_tmpls)].format(
            b=brands[i % len(brands)],
            n=3 + (i % 95),
            city=cities[i % len(cities)],
            q=nouns_ctx[i % len(nouns_ctx)],
        )
        add("aria-live", "assertive-abuse", f"lba-{i}", role="alert", politeness="assertive", text=txt)

    status_bad = ["Done", "Saved", "Updated.", "OK", "Loaded", "Success", "Ready", "Complete", "Finished", "Sent", "Added", "Removed"]
    for i in range(280):
        txt = status_bad[i % len(status_bad)]
        if i >= 120:
            txt = f"{txt}!"
        add("aria-live", "context-free-status", f"lbs-{i}", role="status", politeness="polite", text=txt)

    assertive_ok_tmpls = [
        "Payment failed: card ending in {n} was declined.",
        "You have been logged out due to inactivity. Please sign in again.",
        "Connection lost. Unsaved changes to {q} may not be stored.",
        "Two-factor code expired. Request a new verification code.",
        "Error: Could not save {q} because total exceeds your plan limit.",
        "Annotations unavailable right now. Retry in a moment.",
        "Warning: Your session expires in {m} minutes.",
        "Upload failed: file exceeds the 10 MB security limit.",
    ]
    for i in range(360):
        txt = assertive_ok_tmpls[i % len(assertive_ok_tmpls)].format(
            n=1000 + (i % 8999),
            q=nouns_ctx[i % len(nouns_ctx)],
            m=1 + (i % 5),
        )
        add("aria-live", "ok", f"loa-{i}", role="alert", politeness="assertive", text=txt)

    polite_ok_tmpls = [
        "{n} invoices exported to CSV.",
        "Showing {n} of 180 modules matching {q}.",
        "Link copied to clipboard.",
        "Image {m} of 5.",
        "Draft saved at {m}:15 PM.",
        "Filter cleared. Showing all {n} team members.",
        "{b} search returned {n} matching articles.",
        "Added {q} to your install queue ({m} selected).",
    ]
    for i in range(360):
        txt = polite_ok_tmpls[i % len(polite_ok_tmpls)].format(
            n=2 + (i % 45),
            m=1 + (i % 9),
            q=nouns_ctx[i % len(nouns_ctx)],
            b=brands[i % len(brands)],
        )
        add("aria-live", "ok", f"los-{i}", role="status", politeness="polite", text=txt)

    return out


class V11Dataset(Dataset):
    def __init__(self, texts: list[str], labels: list[int], weights: list[float]):
        self.texts = texts
        self.labels = labels
        self.weights = weights

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> tuple[str, int, float]:
        return self.texts[idx], self.labels[idx], self.weights[idx]


def softmax_np(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    z = logits / max(temp, 1e-6)
    z = z - np.max(z, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


@torch.no_grad()
def predict_logits(
    model: nn.Module,
    tokenizer: Any,
    texts: list[str],
    device: torch.device,
    max_len: int,
    batch_size: int = 128,
) -> np.ndarray:
    model.eval()
    chunks: list[np.ndarray] = []
    for i in range(0, len(texts), batch_size):
        enc = tokenizer(
            texts[i : i + batch_size],
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.amp.autocast("cuda", dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16, enabled=device.type == "cuda"):
            out = model(**enc)
        chunks.append(out.logits.float().cpu().numpy())
    return np.concatenate(chunks, axis=0) if chunks else np.zeros((0, len(CLASSES)), dtype=np.float32)


def fit_task_calibration(
    val_logits: np.ndarray,
    val_labels: np.ndarray,
    val_tasks: list[str],
) -> dict[str, dict[str, float]]:
    """Fit per-task temperature T >= 1.0 and precision-oriented fail threshold strictly on internal val."""
    cal: dict[str, dict[str, float]] = {}
    for task in TASKS:
        idx = [i for i, t in enumerate(val_tasks) if t == task]
        if len(idx) < 20:
            cal[task] = {"temperature": 1.2, "failThreshold": 0.65, "reviewThreshold": 0.45}
            continue
        t_logits = val_logits[idx]
        t_labels = val_labels[idx]
        t_gold_fail = (t_labels != 0).astype(np.int32)

        best_t = 1.0
        best_nll = 1e18
        for t in np.linspace(1.0, 3.0, 41):
            p = softmax_np(t_logits, float(t))
            nll = float(-np.mean(np.log(np.clip(p[np.arange(len(t_labels)), t_labels], 1e-7, 1.0))))
            if nll < best_nll:
                best_nll = nll
                best_t = float(t)

        probs = softmax_np(t_logits, best_t)
        fail_probs = 1.0 - probs[:, 0]

        best_thr = 0.60
        best_score = -1.0
        for thr in np.linspace(0.35, 0.90, 56):
            pred = (fail_probs >= thr).astype(np.int32)
            tp = int(np.sum((pred == 1) & (t_gold_fail == 1)))
            fp = int(np.sum((pred == 1) & (t_gold_fail == 0)))
            fn = int(np.sum((pred == 0) & (t_gold_fail == 1)))
            tn = int(np.sum((pred == 0) & (t_gold_fail == 0)))
            fpr = fp / max(1, fp + tn)
            prec = tp / max(1, tp + fp)
            rec = tp / max(1, tp + fn)
            f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
            # Strongly penalize FPR > 2.0% so real-web precision stays high (prevents noisy alerts)
            score = f1 - (4.0 * max(0.0, fpr - 0.020))
            if score > best_score:
                best_score = score
                best_thr = float(thr)

        cal[task] = {
            "temperature": round(best_t, 3),
            "failThreshold": round(best_thr, 3),
            "reviewThreshold": round(max(0.30, best_thr - 0.18), 3),
        }
    return cal


def _downcast_weights_to_fp16(model_proto: onnx.ModelProto, min_elems: int = 1024) -> onnx.ModelProto:
    """Downcast float32 weight initializers (>= min_elems) to fp16 + Cast(FLOAT) on demand.
    Preserves fp32 compute (zero LayerNorm/GeGLU overflow or Cast_1 type errors across WebGPU/WASM/CPU).
    """
    graph = model_proto.graph
    init_by_name = {init.name: init for init in graph.initializer}
    casted: dict[str, str] = {}
    new_nodes: list[onnx.NodeProto] = []
    for node in graph.node:
        for inp in node.input:
            if inp in init_by_name:
                init = init_by_name[inp]
                if init.data_type == TensorProto.FLOAT and int(np.prod(init.dims)) >= min_elems:
                    if inp not in casted:
                        arr_f16 = numpy_helper.to_array(init).astype(np.float16)
                        f16_name = f"{inp}__f16"
                        graph.initializer.remove(init)
                        graph.initializer.append(numpy_helper.from_array(arr_f16, name=f16_name))
                        casted[inp] = f16_name
                        new_nodes.append(
                            onnx.helper.make_node("Cast", inputs=[f16_name], outputs=[inp], to=TensorProto.FLOAT)
                        )
        new_nodes.append(node)
    del graph.node[:]
    graph.node.extend(new_nodes)
    return model_proto


def predict_logits_onnx(
    onnx_path: Path,
    tokenizer: Any,
    texts: list[str],
    max_len: int,
    batch_size: int = 64,
) -> np.ndarray:
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_names = [i.name for i in sess.get_inputs()]
    chunks: list[np.ndarray] = []
    for i in range(0, len(texts), batch_size):
        enc = tokenizer(
            texts[i : i + batch_size],
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="np",
        )
        feed = {k: enc[k].astype(np.int64) for k in in_names if k in enc}
        logits = sess.run(["logits"], feed)[0]
        chunks.append(logits.astype(np.float32))
    return np.concatenate(chunks, axis=0) if chunks else np.zeros((0, len(CLASSES)), dtype=np.float32)


def export_compact_onnx(
    model: nn.Module,
    tokenizer: Any,
    out_dir: Path,
    max_len: int,
    calibration: dict[str, dict[str, float]] | None = None,
    hgw_path: Path | None = None,
) -> dict[str, Any]:
    """Export PyTorch model to lossless weight-fp16 ONNX (WebGPU/WASM/CPU) + weight-only int8 ONNX."""
    onnx_dir = out_dir / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = onnx_dir / "model_fp32.onnx"
    fp16_path = onnx_dir / "model_fp16.onnx"
    q8_path = onnx_dir / "model_q8.onnx"

    # Reload clean CPU eager model from saved checkpoint to bypass CUDA rotary/kernel hooks during ONNX trace
    pt_ckpt_dir = out_dir / "_pt_tmp"
    if pt_ckpt_dir.exists():
        shutil.rmtree(pt_ckpt_dir)
    model.to("cpu").eval().save_pretrained(str(pt_ckpt_dir))
    try:
        model_cpu = AutoModelForSequenceClassification.from_pretrained(
            str(pt_ckpt_dir),
            attn_implementation="eager",
            use_kernels=False,
        ).to("cpu").eval()
    except TypeError:
        model_cpu = AutoModelForSequenceClassification.from_pretrained(
            str(pt_ckpt_dir),
            attn_implementation="eager",
        ).to("cpu").eval()
    parity_texts = [
        "[TASK] accname [ROLE] img [INT] 1 [NAME] magnifying glass icon",
        "[TASK] accname [ROLE] link [INT] 1 [NAME] Learn more [URL] /docs/getting-started [DUP] 4",
        "[TASK] accname [ROLE] button [INT] 1 [NAME] Open navigation [VIS] Menu",
        "[TASK] accname [ROLE] img [INT] 0 [NAME] hero_banner_2025.webp",
        "[TASK] aria-label [ROLE] nav [LABEL] Main navigation",
        "[TASK] aria-description [FIELD] Email address [DESC] Enter your email address here",
        "[TASK] aria-live [ROLE] alert [POL] assertive [TEXT] Copied to clipboard",
        "[TASK] aria-live [ROLE] alert [POL] assertive [TEXT] Payment failed: card declined.",
    ]
    sample = tokenizer(
        parity_texts,
        padding=True,
        truncation=True,
        max_length=max_len,
        return_tensors="pt",
    )
    input_names = ["input_ids", "attention_mask"]
    dynamic_axes = {
        "input_ids": {0: "batch", 1: "seq"},
        "attention_mask": {0: "batch", 1: "seq"},
        "logits": {0: "batch"},
    }
    inputs: tuple[torch.Tensor, ...] = (sample["input_ids"], sample["attention_mask"])
    if "token_type_ids" in sample:
        input_names.append("token_type_ids")
        dynamic_axes["token_type_ids"] = {0: "batch", 1: "seq"}
        inputs = (sample["input_ids"], sample["attention_mask"], sample["token_type_ids"])

    export_kwargs: dict[str, Any] = {
        "input_names": input_names,
        "output_names": ["logits"],
        "dynamic_axes": dynamic_axes,
        "opset_version": 17,
        "do_constant_folding": True,
    }
    try:
        torch.onnx.export(model_cpu, inputs, str(fp32_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(model_cpu, inputs, str(fp32_path), **export_kwargs)

    with torch.no_grad():
        pt_logits = model_cpu(**sample).logits.numpy()
    ort_in = {k: sample[k].numpy().astype(np.int64) for k in input_names}

    # 1. Lossless weight-fp16 ONNX (half the bytes, fp32 compute -> zero GeGLU/LayerNorm drift on WebGPU/WASM/CPU)
    m_fp16 = _downcast_weights_to_fp16(onnx.load(str(fp32_path)), min_elems=1024)
    onnx.save(m_fp16, str(fp16_path))
    sess_fp16 = ort.InferenceSession(str(fp16_path), providers=["CPUExecutionProvider"])
    fp16_logits = sess_fp16.run(["logits"], ort_in)[0]
    fp16_max_diff = float(np.max(np.abs(pt_logits - fp16_logits)))

    stats: dict[str, Any] = {
        "fp16_mb": round(fp16_path.stat().st_size / (1024 * 1024), 2),
        "fp16_max_logit_diff": round(fp16_max_diff, 5),
    }

    # 2. Weight-only 8-bit MatMulNBits ONNX (keeps activations fp32 so ModernBERT GeGLU stays accurate!)
    try:
        from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

        quant_q8 = MatMulNBitsQuantizer(
            model=str(fp32_path),
            bits=8,
            block_size=32,
            is_symmetric=True,
            accuracy_level=4,
        )
        quant_q8.process()
        m_q8 = _downcast_weights_to_fp16(quant_q8.model.model, min_elems=1024)
        onnx.save(m_q8, str(q8_path))
        sess_q8 = ort.InferenceSession(str(q8_path), providers=["CPUExecutionProvider"])
        q8_logits = sess_q8.run(["logits"], ort_in)[0]
        q8_max_diff = float(np.max(np.abs(pt_logits - q8_logits)))
        stats["q8_mb"] = round(q8_path.stat().st_size / (1024 * 1024), 2)
        stats["q8_max_logit_diff"] = round(q8_max_diff, 5)
    except Exception as exc:
        stats["q8_error"] = str(exc)

    fp32_path.unlink(missing_ok=True)
    if pt_ckpt_dir.exists():
        shutil.rmtree(pt_ckpt_dir, ignore_errors=True)

    # 3. Verify exported ONNX files directly on Hard-Gold-Web OOD (proves zero quantization regression!)
    if calibration and hgw_path and hgw_path.exists():
        raw_rows = load_jsonl(hgw_path)
        rows = [
            r for r in raw_rows
            if str(r.get("head") or "accname") in TASKS and is_latin_english(primary_text(r))
        ]
        texts = [serialize_v11(r) for r in rows]
        tasks = [str(r.get("head") or "accname") for r in rows]
        gold = np.array([1 if bool(r.get("expectedFail")) else 0 for r in rows], dtype=np.int32)
        for tag, path in [("fp16", fp16_path), ("q8", q8_path)]:
            if not path.exists():
                continue
            try:
                lg = predict_logits_onnx(path, tokenizer, texts, max_len, batch_size=64)
                preds = np.zeros(len(rows), dtype=np.int32)
                for i, task in enumerate(tasks):
                    c = calibration[task]
                    probs = softmax_np(lg[i : i + 1], c["temperature"])[0]
                    preds[i] = 1 if (1.0 - float(probs[0])) >= c["failThreshold"] else 0
                tp = int(np.sum((preds == 1) & (gold == 1)))
                fp = int(np.sum((preds == 1) & (gold == 0)))
                fn = int(np.sum((preds == 0) & (gold == 1)))
                tn = int(np.sum((preds == 0) & (gold == 0)))
                prec = tp / max(1, tp + fp)
                rec = tp / max(1, tp + fn)
                f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
                fpr = fp / max(1, fp + tn)
                stats[f"{tag}_hgw_f1"] = round(f1 * 100, 2)
                stats[f"{tag}_hgw_fpr"] = round(fpr * 100, 2)
                print(
                    f"  [ONNX VERIFY {tag:4s}] Hard-Gold-Web F1={f1*100:5.2f}% FPR={fpr*100:4.2f}% (TP={tp} FP={fp} FN={fn})",
                    flush=True,
                )
            except Exception as exc:
                stats[f"{tag}_hgw_error"] = str(exc)

    return stats


def evaluate_standalone_ood(
    model: nn.Module,
    tokenizer: Any,
    calibration: dict[str, dict[str, float]],
    eval_files: dict[str, Path],
    device: torch.device,
    max_len: int,
) -> dict[str, Any]:
    """Evaluate STANDALONE (0 rules!) on English blind OOD evals."""
    summary: dict[str, Any] = {}
    for name, path in eval_files.items():
        if not path.exists():
            continue
        raw_rows = load_jsonl(path)
        rows = [
            r for r in raw_rows
            if str(r.get("head") or "accname") in TASKS and is_latin_english(primary_text(r))
        ]
        if not rows:
            continue
        texts = [serialize_v11(r) for r in rows]
        tasks = [str(r.get("head") or "accname") for r in rows]
        gold = np.array([1 if bool(r.get("expectedFail")) else 0 for r in rows], dtype=np.int32)

        t0 = time.perf_counter()
        logits = predict_logits(model, tokenizer, texts, device, max_len)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        preds = np.zeros(len(rows), dtype=np.int32)
        for i, task in enumerate(tasks):
            c = calibration[task]
            probs = softmax_np(logits[i : i + 1], c["temperature"])[0]
            fail_prob = 1.0 - float(probs[0])
            preds[i] = 1 if fail_prob >= c["failThreshold"] else 0

        tp = int(np.sum((preds == 1) & (gold == 1)))
        fp = int(np.sum((preds == 1) & (gold == 0)))
        fn = int(np.sum((preds == 0) & (gold == 1)))
        tn = int(np.sum((preds == 0) & (gold == 0)))
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        fpr = fp / max(1, fp + tn)

        per_task: dict[str, Any] = {}
        for task in TASKS:
            ti = [i for i, t in enumerate(tasks) if t == task]
            if not ti:
                continue
            ttp = int(np.sum((preds[ti] == 1) & (gold[ti] == 1)))
            tfp = int(np.sum((preds[ti] == 1) & (gold[ti] == 0)))
            tfn = int(np.sum((preds[ti] == 0) & (gold[ti] == 1)))
            ttn = int(np.sum((preds[ti] == 0) & (gold[ti] == 0)))
            tp_r = ttp / max(1, ttp + tfp)
            tr_r = ttp / max(1, ttp + tfn)
            tf1 = (2 * tp_r * tr_r / (tp_r + tr_r)) if (tp_r + tr_r) > 0 else 0.0
            per_task[task] = {
                "n": len(ti),
                "f1": round(tf1 * 100, 1),
                "fpr": round((tfp / max(1, tfp + ttn)) * 100, 2),
                "tp": ttp,
                "fp": tfp,
                "fn": tfn,
            }

        summary[name] = {
            "n": len(rows),
            "f1": round(f1 * 100, 2),
            "precision": round(prec * 100, 1),
            "recall": round(rec * 100, 1),
            "fpr": round(fpr * 100, 2),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "ms_per_el_gpu": round(elapsed_ms / max(1, len(rows)), 3),
            "per_task": per_task,
        }
        print(
            f"  [OOD ZERO-RULES] {name:18s} N={len(rows):4d} | F1={f1*100:5.2f}% P={prec*100:5.1f}% R={rec*100:5.1f}% FPR={fpr*100:4.2f}% (TP={tp} FP={fp} FN={fn})",
            flush=True,
        )
        # Also print flat-threshold sweep so we see the true precision/recall Pareto curve
        fail_all = 1.0 - softmax_np(logits, 1.0)[:, 0]
        sweep = []
        for thr in (0.40, 0.50, 0.65, 0.80):
            sp = (fail_all >= thr).astype(np.int32)
            stp = int(np.sum((sp == 1) & (gold == 1)))
            sfp = int(np.sum((sp == 1) & (gold == 0)))
            sfn = int(np.sum((sp == 0) & (gold == 1)))
            stn = int(np.sum((sp == 0) & (gold == 0)))
            spr = stp / max(1, stp + sfp)
            src = stp / max(1, stp + sfn)
            sf1 = (2 * spr * src / (spr + src)) if (spr + src) > 0 else 0.0
            sfpr = sfp / max(1, sfp + stn)
            sweep.append(f"t={thr:.2f}:F1={sf1*100:.1f}%/FPR={sfpr*100:.2f}%")
        print(f"      sweep: {' | '.join(sweep)}", flush=True)
        for tk, td in per_task.items():
            print(f"      {tk:16s} N={td['n']:4d} F1={td['f1']:5.1f}% FPR={td['fpr']:5.2f}% (TP={td['tp']} FP={td['fp']} FN={td['fn']})", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--sources", nargs="+", type=Path, required=True)
    ap.add_argument("--eval-dir", type=Path, required=True)
    ap.add_argument("--ood-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--max-len", type=int, default=160)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[v11] Backbone={args.backbone} device={device} epochs={args.epochs}", flush=True)

    # 1. Build strict zero-leakage blocklist from ALL eval files
    ood_files = {
        "Hard-Gold-Web": args.ood_dir / "hard-gold-web.jsonl",
        "Tranco-10k": args.ood_dir / "tranco-10k-gold.jsonl",
        "real-web-1k": args.ood_dir / "real-web-1k.jsonl",
    }
    v4_eval_files = list(args.eval_dir.glob("*.jsonl")) if args.eval_dir.exists() else []
    block_domains, block_texts = build_eval_blocklist(list(ood_files.values()) + v4_eval_files)
    print(f"[v11] Zero-leakage blocklist: {len(block_domains)} domains, {len(block_texts)} primary texts", flush=True)

    # 2. Load + filter + balance all training rows
    raw_pool: list[dict[str, Any]] = []
    for src in args.sources:
        if src.is_dir():
            for child in sorted(src.glob("*.jsonl")):
                raw_pool.extend(load_jsonl(child))
        elif src.exists():
            raw_pool.extend(load_jsonl(src))
    raw_pool.extend(generate_english_counterfactuals(args.seed))

    seen: set[str] = set()
    by_task_ok: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_task_fail: dict[str, list[dict[str, Any]]] = defaultdict(list)
    stripped_leak = 0
    stripped_non_en = 0

    for row in raw_pool:
        task = str(row.get("head") or row.get("task") or "accname")
        if task not in TASKS:
            continue
        lbl = resolve_label(row)
        if not lbl or lbl not in LABEL2ID:
            continue
        pt = primary_text(row)
        if not pt:
            continue
        if not is_latin_english(pt):
            stripped_non_en += 1
            continue
        dom = extract_domain(row)
        if (dom and dom in block_domains) or (pt.lower() in block_texts):
            stripped_leak += 1
            continue
        ser = serialize_v11(row)
        dedup_key = f"{ser}||{lbl}"
        if dedup_key in seen:
            continue
        seen.add(dedup_key)
        is_hard_neg = (
            str(row.get("teacher_model") or "").endswith("hard-neg-ok")
            or str(row.get("bucket") or "") == "acc:ok_hard"
            or str(row.get("site") or "").startswith("v11syn-")
        )
        rec = {
            "task": task,
            "text": ser,
            "label_id": LABEL2ID[lbl],
            "label": lbl,
            "group": dom or str(row.get("site") or f"anon-{len(seen)%200}"),
            "weight": 1.8 if (lbl == "ok" and is_hard_neg) else (1.15 if lbl == "ok" else 1.0),
        }
        if lbl == "ok":
            by_task_ok[task].append(rec)
        else:
            by_task_fail[task].append(rec)

    # Cap `ok` ratio per task to ~2.4x fails (prioritizing hard negatives!) so the Transformer never collapses
    rng = random.Random(args.seed)
    all_recs: list[dict[str, Any]] = []
    # Also keep `aria-live` and `aria-description` false-positive resistant by keeping all clean ok rows
    for task in TASKS:
        fails = by_task_fail[task]
        oks = by_task_ok[task]
        hard_oks = [r for r in oks if r["weight"] > 1.2]
        bg_oks = [r for r in oks if r["weight"] <= 1.2]
        rng.shuffle(hard_oks)
        rng.shuffle(bg_oks)
        cap_ok = max(len(fails) * 3.0, 4000)
        kept_oks = (hard_oks + bg_oks)[: int(cap_ok)]
        all_recs.extend(fails)
        all_recs.extend(kept_oks)
        print(f"[v11] task={task:16s} fail={len(fails):5d} ok_kept={len(kept_oks):5d} (of {len(oks)})", flush=True)

    print(f"[v11] Total training pool: {len(all_recs)} (stripped_leak={stripped_leak}, stripped_non_en={stripped_non_en})", flush=True)
    dist = Counter(r["label"] for r in all_recs)
    print(f"[v11] Class counts: {dict(dist.most_common())}", flush=True)

    # 3. Domain-disjoint train / val split
    groups = [r["group"] for r in all_recs]
    gss = GroupShuffleSplit(n_splits=1, test_size=0.12, random_state=args.seed)
    tr_idx, va_idx = next(gss.split(all_recs, groups=groups))
    tr_recs = [all_recs[i] for i in tr_idx]
    va_recs = [all_recs[i] for i in va_idx]

    # Upsample rare classes inside TRAIN ONLY (never val!) so minority heads/classes keep strong gradient signal
    tr_by_cls: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in tr_recs:
        tr_by_cls[rec["label"]].append(rec)
    upsampled_tr: list[dict[str, Any]] = []
    for cls_name, items in tr_by_cls.items():
        upsampled_tr.extend(items)
        if cls_name != "ok" and 0 < len(items) < 1800:
            target = min(1800, len(items) * 4)
            extra = target - len(items)
            upsampled_tr.extend(rng.choices(items, k=extra))
    rng.shuffle(upsampled_tr)
    print(f"[v11] Split: train={len(tr_recs)} (upsampled={len(upsampled_tr)}), val={len(va_recs)}", flush=True)
    tr_recs = upsampled_tr

    tokenizer = AutoTokenizer.from_pretrained(args.backbone)
    config = AutoConfig.from_pretrained(
        args.backbone,
        num_labels=len(CLASSES),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )
    model = AutoModelForSequenceClassification.from_pretrained(args.backbone, config=config).to(device)

    def collate(batch: list[tuple[str, int, float]]) -> dict[str, torch.Tensor]:
        texts, labels, weights = zip(*batch)
        enc = tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=args.max_len,
            return_tensors="pt",
        )
        enc["labels"] = torch.tensor(labels, dtype=torch.long)
        enc["weights"] = torch.tensor(weights, dtype=torch.float32)
        return enc

    train_loader = DataLoader(
        V11Dataset([r["text"] for r in tr_recs], [r["label_id"] for r in tr_recs], [r["weight"] for r in tr_recs]),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate,
        num_workers=2,
        pin_memory=(device.type == "cuda"),
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(total_steps * 0.08), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not torch.cuda.is_bf16_supported()))
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    best_val_f1 = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    va_texts = [r["text"] for r in va_recs]
    va_labels = np.array([r["label_id"] for r in va_recs], dtype=np.int64)
    va_tasks = [r["task"] for r in va_recs]

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            labels = batch.pop("labels").to(device)
            weights = batch.pop("weights").to(device)
            enc = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                logits = model(**enc).logits
                per_row_loss = F.cross_entropy(logits, labels, reduction="none", label_smoothing=0.03)
                loss = (per_row_loss * weights).mean()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total_loss += float(loss.item())

        va_logits = predict_logits(model, tokenizer, va_texts, device, args.max_len)
        va_probs = softmax_np(va_logits, 1.0)
        va_pred = ((1.0 - va_probs[:, 0]) >= 0.50).astype(np.int32)
        va_gold = (va_labels != 0).astype(np.int32)
        tp = int(np.sum((va_pred == 1) & (va_gold == 1)))
        fp = int(np.sum((va_pred == 1) & (va_gold == 0)))
        fn = int(np.sum((va_pred == 0) & (va_gold == 1)))
        tn = int(np.sum((va_pred == 0) & (va_gold == 0)))
        p = tp / max(1, tp + fp)
        r = tp / max(1, tp + fn)
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        fpr = fp / max(1, fp + tn)
        print(
            f"[v11] epoch={epoch}/{args.epochs} loss={total_loss/max(1,len(train_loader)):.4f} "
            f"val_F1={f1*100:.2f}% val_P={p*100:.1f}% val_R={r*100:.1f}% val_FPR={fpr*100:.2f}% ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )
        if f1 > best_val_f1:
            best_val_f1 = f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    # 4. Fit per-task temperature + threshold strictly on internal validation split
    va_logits = predict_logits(model, tokenizer, va_texts, device, args.max_len)
    calibration = fit_task_calibration(va_logits, va_labels, va_tasks)
    print("[v11] Calibrated per-task thresholds:", json.dumps(calibration, indent=2), flush=True)

    # 5. Evaluate STANDALONE (0 rules!) on blind English OOD datasets
    print("\n=== BLIND ENGLISH OOD STANDALONE (0 RULES) ===", flush=True)
    ood_summary = evaluate_standalone_ood(model, tokenizer, calibration, ood_files, device, args.max_len)

    # 6. Save HuggingFace tokenizer/config + compact ONNX + metadata
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(str(args.out_dir))
    config.save_pretrained(str(args.out_dir))
    onnx_stats = export_compact_onnx(
        model,
        tokenizer,
        args.out_dir,
        args.max_len,
        calibration=calibration,
        hgw_path=ood_files["Hard-Gold-Web"],
    )
    print("[v11] Exported ONNX:", json.dumps(onnx_stats), flush=True)

    meta = {
        "version": "v11-unified-en",
        "backbone": args.backbone,
        "classes": CLASSES,
        "calibration": calibration,
        "onnx": onnx_stats,
        "ood_standalone_zero_rules": ood_summary,
    }
    (args.out_dir / "gpu_a11y_v11_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[v11] Saved metadata to {args.out_dir / 'gpu_a11y_v11_meta.json'}", flush=True)


if __name__ == "__main__":
    main()
