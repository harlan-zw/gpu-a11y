"""Shared v4 multi-head feature extractor (28 deterministic features + UTF-16 FNV-1a char hashes).

Keep strictly aligned with src/features.ts when integrating v4 weights.
"""
from __future__ import annotations

import math
import re

HEAD_ORDER = ("accname", "aria-label", "aria-description", "aria-live")

HEAD_CLASSES: dict[str, list[str]] = {
    "accname": [
        "ok",
        "generic-placeholder",
        "redundant-with-context",
        "visual-not-functional",
        "ai-slop-verbose",
    ],
    "aria-label": [
        "ok",
        "role-echo-in-label",
        "meaningless-landmark-or-dialog",
        "label-placeholder-contradiction",
    ],
    "aria-description": [
        "ok",
        "paraphrased-label-echo",
        "vague-error-or-filler",
    ],
    "aria-live": [
        "ok",
        "assertive-abuse",
        "context-free-status",
    ],
}

NUM_RULE_FEATURES = 28

WORD_RE = re.compile(r"[a-z0-9\u00c0-\u024f\u3040-\u9fff]+")
FILE_EXT_RE = re.compile(r"\.(?:jpe?g|png|gif|bmp|svg|webp|tiff?|ico|avif|heic|pdf)\b", re.I)
CAMERA_RE = re.compile(r"^(?:img|dsc|dscn|dcim|photo|image|pic|screen\s*shot|capture|pxl|mvimg)[_\-\s]?\d{2,}", re.I)
RAW_URL_RE = re.compile(r"^(?:https?://|www\.)\S+$", re.I)
SNAKE_RE = re.compile(r"^[a-z0-9]+(?:_[a-z0-9]+)+$")
KEBAB_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)+$")
CAMEL_CODE_RE = re.compile(r"^(?:[a-z]{2,}[A-Z][a-z][A-Za-z0-9]*|[A-Z][a-z]+[A-Z][A-Za-z0-9]*(?:Icon|Img|Image|Logo|Banner|Btn|Button))$")
INTERNAL_UPPER_BRAND_RE = re.compile(r"\b[A-Z][a-z]+[A-Z][a-z]+\b")

GENERIC_WORDS = {
    "image", "img", "photo", "picture", "pic", "graphic", "banner", "hero",
    "logo", "icon", "thumbnail", "thumb", "placeholder", "untitled", "blank",
    "spacer", "null", "undefined", "none", "alt", "click here", "read more",
    "learn more", "more", "here", "go", "link", "details", "continue",
}
STOPWORDS = {"a", "an", "the", "of", "in", "on", "at", "to", "for", "and", "or", "with", "by", "is", "are"}

LANDMARK_ROLES = {"navigation", "nav", "region", "section", "complementary", "aside", "banner", "contentinfo", "main", "search", "table"}
DIALOG_ROLES = {"dialog", "alertdialog"}

ROLE_ECHO_TERMS: dict[str, set[str]] = {
    "nav": {"nav", "navigation", "navbar", "menu"},
    "navigation": {"nav", "navigation", "navbar", "menu"},
    "button": {"button", "btn"},
    "link": {"link", "hyperlink"},
    "table": {"table", "grid"},
    "dialog": {"dialog", "modal", "popup", "popover", "window"},
    "alertdialog": {"dialog", "modal", "popup", "alert"},
    "section": {"section", "region", "area", "container", "panel"},
    "region": {"section", "region", "area", "container", "panel"},
    "aside": {"aside", "sidebar", "complementary"},
    "complementary": {"aside", "sidebar", "complementary"},
    "banner": {"banner", "header"},
    "contentinfo": {"footer", "contentinfo"},
    "search": {"search"},
}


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


def get_primary_secondary(row: dict) -> tuple[str, str]:
    """Return canonical (primaryText, secondaryText) pair across all 4 heads."""
    primary = row.get("primaryText")
    if primary is None:
        primary = row.get("accName", "")
    secondary = row.get("secondaryText")
    if secondary is None:
        ctx = row.get("context") or {}
        secondary = ctx.get("adjacentVisibleTextNoSelf", "")
    return str(primary or ""), str(secondary or "")


def extract_v4_features(row: dict) -> list[float]:
    """Exact 28 deterministic shared features for all 4 v4 heads."""
    role = str(row.get("role", "img")).lower()
    primary_raw, secondary_raw = get_primary_secondary(row)
    name = re.sub(r"\s+", " ", primary_raw).strip()
    lower = name.lower()
    ctx = row.get("context") or {}
    adj = re.sub(r"\s+", " ", secondary_raw).strip()
    adj_lower = adj.lower()
    url = re.sub(r"\s+", " ", str(ctx.get("urlHint") or "")).strip()
    visible = re.sub(r"\s+", " ", str(ctx.get("visibleLabel") or "")).strip().lower()
    politeness = str(ctx.get("politeness") or "").lower()

    is_download = bool(ctx.get("isDownload"))
    is_filename = (not is_download) and bool(FILE_EXT_RE.search(name) or CAMERA_RE.match(name) or RAW_URL_RE.match(name))
    is_code_id = bool(SNAKE_RE.match(name) or CAMEL_CODE_RE.match(name) or (role == "img" and KEBAB_RE.match(name)))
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

    is_landmark_or_table = 1.0 if role in LANDMARK_ROLES else 0.0
    is_dialog = 1.0 if role in DIALOG_ROLES else 0.0
    is_assertive = 1.0 if (politeness == "assertive" or role == "alert") else 0.0

    echo_terms = ROLE_ECHO_TERMS.get(role)
    name_all_toks = set(tokenize_words(lower))
    has_role_word = 1.0 if (echo_terms and bool(name_all_toks & echo_terms)) else 0.0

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
        is_landmark_or_table,
        is_dialog,
        is_assertive,
        has_role_word,
    ]
