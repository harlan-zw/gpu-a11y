"""Exact 40-dim v9 Neural Arbiter feature extractor matching `src/features-v4.ts` (`extractV9RuleFeatures`)."""
from __future__ import annotations

import re
from typing import Any

from features_v4 import (
    CAMEL_CODE_RE,
    CAMERA_RE,
    FILE_EXT_RE,
    GENERIC_WORDS,
    HEAD_ORDER,
    KEBAB_RE,
    RAW_URL_RE,
    SNAKE_RE,
    extract_char_hashes,
    extract_v4_features,
    get_primary_secondary,
    tokenize_words,
)

NUM_RULE_FEATURES_V9 = 40

HEAD_CLASSES_V9: dict[str, list[str]] = {
    "accname": [
        "ok",
        "filename-or-code",
        "generic-placeholder",
        "ambiguous-in-context",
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

WS_RE = re.compile(r"\s+")
URL_SPLIT_RE = re.compile(r"[a-z0-9]+")
URL_STOPWORDS = {
    "a", "an", "the", "of", "in", "on", "at", "to", "for", "and", "or", "with", "by", "is", "are",
    "http", "https", "www", "com", "org", "net", "html", "htm", "php", "png", "jpg", "jpeg", "svg",
    "webp", "gif", "assets", "images", "img", "static", "cdn",
}

DATE_SEQ_RE_V9 = re.compile(r"^\d{6,8}[_-]\d{1,4}$")
HEX_HASH_RE_V9 = re.compile(r"^(?:[0-9a-f]{16,}|[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})$", re.I)
WORD_CHAR_RE_V9 = re.compile(r"[^\W_]", re.UNICODE)
OBJECT_LEAK_RE_V9 = re.compile(r"\[object\s+object\]", re.I)
RAW_HTML_TAG_RE_V9 = re.compile(r"</?(?:em|strong|span|div|[abip]|br|img|svg|h[1-6])\b[^>]*>", re.I)
USER_PROFILE_URL_RE_V9 = re.compile(r"(?:^|/)(?:user\?id=|users?/|u/|@|profile/)", re.I)
REDUNDANT_PREFIX_RE_V9 = re.compile(
    r"^(?:(?:a|an)\s+|this\s+contains\s+an?\s+)?(?:image\s+(?:of|for)|picture\s+(?:of|for)|photo(?:graph)?\s+(?:of|for)|graphic\s+of|icon\s+of|illustration\s+of|screenshot\s+of)\b",
    re.I,
)
AI_SLOP_OPENER_RE_V9 = re.compile(
    r"^(?:a\s+(?:high[- ]resolution|photorealistic|minimalist|vibrant|detailed|stunning|close[- ]up|wide[- ]angle)\s+(?:photo(?:graph)?|image|illustration|render|depiction)|the\s+image\s+(?:shows|depicts|features|captures)|this\s+(?:image|photograph|picture)\s+(?:shows|depicts|features))",
    re.I,
)
COMPACT_METRIC_RE_V9 = re.compile(r"^\d+(?:[.,]\d+)?[kmb]\+?$", re.I)
BARE_NUMERIC_RE_V9 = re.compile(r"^\d{1,3}(?:,\d{3})*$")
ANY_SNAKE_RE_V9 = re.compile(r"^[A-Za-z0-9]+(?:_[A-Za-z0-9]+)+$")
TRAILING_PUNCT_RE_V9 = re.compile(r"[:*]+$")
HTML_ENTITY_RE_V9 = re.compile(r"&(?:#\d+|#x[0-9a-f]+|[a-z]+);", re.I)
NON_ALNUM_CLEAN_RE_V9 = re.compile(r"[^a-z0-9\u00C0-\u024F\s]+")

GENERIC_INTERACTIVE_V9 = {
    "click here", "click", "here", "read more", "learn more", "more", "see more", "view more",
    "more info", "link", "go", "info", "this link", "website", "page",
}
GENERIC_LINK_ONLY_V9 = {"details", "continue", "download"}
GENERIC_HEADING_V9 = {
    "heading", "title", "untitled", "placeholder", "blank", "null", "undefined", "none",
    "text", "header", "section", "content",
}
GENERIC_INPUT_V9 = {
    "info", "menu", "data", "value", "text", "enter", "item", "detail", "details", "input",
    "field", "search here", "heading", "title",
}


def tokenize_url_v9(url: str) -> list[str]:
    return [t for t in URL_SPLIT_RE.findall((url or "").lower()) if len(t) >= 2 and t not in URL_STOPWORDS]


def extract_v9_rule_features(r: dict[str, Any]) -> list[float]:
    """Exact 40-dim float feature list matching `extractV9RuleFeatures` in `src/features-v4.ts`."""
    base28 = extract_v4_features(r)
    ctx = r.get("context") or {}
    pt, st = get_primary_secondary(r)
    role = str(r.get("role") or "img").lower()
    name = WS_RE.sub(" ", pt).strip()
    lower = name.lower()
    stripped_lower = TRAILING_PUNCT_RE_V9.sub("", lower).strip()
    adj = WS_RE.sub(" ", st).strip()
    legend = str(ctx.get("fieldsetLegend") or "").strip()
    tbl = str(ctx.get("tableHeaders") or "").strip()
    url = WS_RE.sub(" ", str(ctx.get("urlHint") or "")).strip()
    visible_raw = WS_RE.sub(" ", str(ctx.get("visibleLabel") or "")).strip()
    dup = max(1, int(ctx.get("duplicateCount") or 1))
    wc = len(name.split(" ")) if name else 0
    is_download = bool(ctx.get("isDownload"))

    has_legend = 1.0 if legend else 0.0
    leg_toks = set(tokenize_words(legend))
    pt_toks = set(tokenize_words(pt))
    leg_overlap = (len(leg_toks & pt_toks) / max(1, len(pt_toks))) if (leg_toks and pt_toks) else 0.0
    has_tbl = 1.0 if tbl else 0.0
    is_img_url = 1.0 if (role == "img" and len(url) >= 4) else 0.0

    is_user_handle = (role == "link") and bool(USER_PROFILE_URL_RE_V9.search(url))
    soft_code_id = (
        (bool(ANY_SNAKE_RE_V9.match(name)) and not is_user_handle)
        or bool(CAMEL_CODE_RE.match(name))
        or (role == "img" and bool(KEBAB_RE.match(name)))
    )

    soft_label_in_name = False
    if visible_raw and not COMPACT_METRIC_RE_V9.match(visible_raw) and not BARE_NUMERIC_RE_V9.match(visible_raw):
        n_clean = WS_RE.sub(" ", NON_ALNUM_CLEAN_RE_V9.sub(" ", HTML_ENTITY_RE_V9.sub(" ", lower))).strip()
        v_clean = WS_RE.sub(" ", NON_ALNUM_CLEAN_RE_V9.sub(" ", HTML_ENTITY_RE_V9.sub(" ", visible_raw.lower()))).strip()
        is_headline_prefix = len(n_clean.split(" ")) >= 3 and v_clean.startswith(f"{n_clean} ")
        if len(v_clean) >= 2 and (f" {v_clean} " not in f" {n_clean} ") and not is_headline_prefix:
            soft_label_in_name = True

    soft_generic_interactive = (role in ("link", "button")) and (
        lower in GENERIC_INTERACTIVE_V9 or (role == "link" and lower in GENERIC_LINK_ONLY_V9)
    )

    soft_duplicate_interactive = (
        (role == "link" and len(url) > 0 and ((dup >= 3 and wc <= 3) or (dup >= 2 and wc == 1)))
        or (role == "button" and dup >= 3 and wc <= 2 and not adj and not tbl)
    )

    soft_ai_slop = (role == "img") and (bool(AI_SLOP_OPENER_RE_V9.match(name)) or len(name) > 180)

    soft_filename_url = (not is_download) and bool(
        FILE_EXT_RE.search(name)
        or CAMERA_RE.match(name)
        or DATE_SEQ_RE_V9.match(name)
        or HEX_HASH_RE_V9.match(name)
        or RAW_URL_RE.match(name)
    )

    soft_generic_label = (
        (role == "heading" and stripped_lower in GENERIC_HEADING_V9)
        or (role == "input" and (stripped_lower in GENERIC_WORDS or stripped_lower in GENERIC_INPUT_V9))
    )

    symbols_only = bool(name) and (WORD_CHAR_RE_V9.search(name) is None)
    hard_det_signal = (
        symbols_only
        or bool(OBJECT_LEAK_RE_V9.search(name))
        or bool(RAW_HTML_TAG_RE_V9.search(name))
        or (role == "img" and (base28[16] > 0.5 or lower in GENERIC_WORDS or bool(REDUNDANT_PREFIX_RE_V9.match(name))))
    )

    return list(base28) + [
        has_legend,
        leg_overlap,
        has_tbl,
        is_img_url,
        1.0 if soft_code_id else 0.0,
        1.0 if soft_label_in_name else 0.0,
        1.0 if soft_generic_interactive else 0.0,
        1.0 if soft_duplicate_interactive else 0.0,
        1.0 if soft_ai_slop else 0.0,
        1.0 if soft_filename_url else 0.0,
        1.0 if soft_generic_label else 0.0,
        1.0 if hard_det_signal else 0.0,
    ]
