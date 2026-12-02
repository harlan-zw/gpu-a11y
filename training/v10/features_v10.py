"""Exact 40-dim v10 Neural Arbiter feature extractor matching `src/features-v4.ts` (`extractV10RuleFeatures`)."""
from __future__ import annotations

import re
import unicodedata
from typing import Any

from features_v4 import (
    CAMEL_CODE_RE,
    CAMERA_RE,
    FILE_EXT_RE,
    GENERIC_WORDS,
    HEAD_ORDER,
    KEBAB_RE,
    RAW_URL_RE,
    extract_char_hashes,
    extract_v4_features,
    get_primary_secondary,
    tokenize_words,
)

NUM_RULE_FEATURES_V10 = 40

HEAD_CLASSES_V10: dict[str, list[str]] = {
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
INVISIBLE_FORMAT_RE = re.compile(r"[\u00AD\u200B-\u200D\u2060\uFEFF]")
URL_SPLIT_RE = re.compile(r"[a-z0-9]+")
URL_STOPWORDS = {
    "a", "an", "the", "of", "in", "on", "at", "to", "for", "and", "or", "with", "by", "is", "are",
    "http", "https", "www", "com", "org", "net", "html", "htm", "php", "png", "jpg", "jpeg", "svg",
    "webp", "gif", "assets", "images", "img", "static", "cdn",
}

FILE_NAME_RE_V10 = re.compile(
    r"^[^\s<>]+\.(?:jpe?g|png|gif|bmp|svg|webp|tiff?|ico|avif|heic|pdf)(?:[?#]\S*)?$",
    re.I,
)
API_SYMBOL_RE_V10 = re.compile(r"^(?:use|define|create|on|get|set|is|has|to|with)[A-Z][a-zA-Z0-9]*$")
UI_CODE_SUFFIX_RE_V10 = re.compile(r"(?:Icon|Img|Image|Logo|Banner|Btn|Button|Modal|Sidebar|Nav|Header|Footer)$")
DATE_SEQ_RE_V10 = re.compile(r"^\d{6,8}[_-]\d{1,4}$")
HEX_HASH_RE_V10 = re.compile(r"^(?:[0-9a-f]{16,}|[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})$", re.I)
WORD_CHAR_RE_V10 = re.compile(r"[^\W_]", re.UNICODE)
OBJECT_LEAK_RE_V10 = re.compile(r"\[object\s+object\]", re.I)
RAW_HTML_TAG_RE_V10 = re.compile(r"</?(?:em|strong|span|div|[abip]|br|img|svg|h[1-6])\b[^>]*>", re.I)
USER_PROFILE_URL_RE_V10 = re.compile(r"(?:^|/)(?:user\?id=|users?/|u/|@|profile/)", re.I)
REDUNDANT_PREFIX_RE_V10 = re.compile(
    r"^(?:(?:a|an)\s+|this\s+contains\s+an?\s+)?(?:image\s+(?:of|for)|picture\s+(?:of|for)|photo(?:graph)?\s+(?:of|for)|graphic\s+of|icon\s+of|illustration\s+of|screenshot\s+of)\b",
    re.I,
)
AI_SLOP_OPENER_RE_V10 = re.compile(
    r"^(?:a\s+(?:high[- ]resolution|photorealistic|minimalist|vibrant|detailed|stunning|close[- ]up|wide[- ]angle)\s+(?:photo(?:graph)?|image|illustration|render|depiction)|the\s+image\s+(?:shows|depicts|features|captures)|this\s+(?:image|photograph|picture)\s+(?:shows|depicts|features))",
    re.I,
)
COMPACT_METRIC_RE_V10 = re.compile(r"^\d+(?:[.,]\d+)?[kmb]\+?$", re.I)
BARE_NUMERIC_RE_V10 = re.compile(r"^\d{1,3}(?:,\d{3})*$")
TRAILING_COUNT_BADGE_RE_V10 = re.compile(r"\s+\d{1,3}$")
HAS_DIGIT_RE_V10 = re.compile(r"\d")
ANY_SNAKE_RE_V10 = re.compile(r"^[A-Za-z0-9]+(?:_[A-Za-z0-9]+)+$")
TRAILING_PUNCT_RE_V10 = re.compile(r"[:*]+$")
HTML_ENTITY_RE_V10 = re.compile(r"&(?:#\d+|#x[0-9a-f]+|[a-z]+);", re.I)
PAREN_HINT_RE_V10 = re.compile(r"\([^)]*\)")
DIGIT_COMMA_RE_V10 = re.compile(r"(\d),(\d)")
AMPERSAND_RE_V10 = re.compile(r"\s*&\s*")
NON_ALNUM_CLEAN_RE_V10 = re.compile(r"[^a-z0-9\u00C0-\u024F\u3040-\u9FFF\s]+")
KBD_SHORTCUT_SUFFIX_RE_V10 = re.compile(r"(?:\s+(?:ctrl|cmd|command|meta|alt|shift|[⌘⌃⌥])(?:\s?\+)?){1,3}\s*[a-z0-9/]$", re.I)
TRAILING_SLASH_KEY_RE_V10 = re.compile(r"\s+/$")
SINGLE_ALPHA_RE_V10 = re.compile(r"[a-z]")

# Cleaned ROLE_ECHO_TERMS for v10: removes 'menu' from nav/navigation, removes 'search' from search, removes 'header' from banner.
ROLE_ECHO_TERMS_V10: dict[str, set[str]] = {
    "nav": {"nav", "navigation", "navbar"},
    "navigation": {"nav", "navigation", "navbar"},
    "button": {"button", "btn"},
    "link": {"link", "hyperlink"},
    "table": {"table", "grid"},
    "dialog": {"dialog", "modal", "popup", "popover", "window"},
    "alertdialog": {"dialog", "modal", "popup", "alert"},
    "section": {"section", "region", "area", "container", "panel"},
    "region": {"section", "region", "area", "container", "panel"},
    "aside": {"aside", "sidebar", "complementary"},
    "complementary": {"aside", "sidebar", "complementary"},
    "banner": {"banner"},
    "contentinfo": {"footer", "contentinfo"},
}

GENERIC_INTERACTIVE_V10 = {
    "click here", "click", "here", "read more", "learn more", "more", "see more", "view more",
    "more info", "link", "go", "info", "this link", "website", "page",
}
GENERIC_LINK_ONLY_V10 = {"details", "continue", "download"}
STANDARD_CHROME_BUTTONS_V10 = {
    "close", "cancel", "submit", "search", "ok", "back", "next", "previous",
    "prev", "save", "done", "dismiss", "menu", "play", "pause", "close (esc)",
}
GENERIC_HEADING_V10 = {
    "heading", "title", "untitled", "placeholder", "blank", "null", "undefined", "none",
    "text", "header", "section", "content",
}
GENERIC_INPUT_V10 = {
    "info", "menu", "data", "value", "text", "enter", "item", "detail", "details", "input",
    "field", "search here", "heading", "title",
}


def norm_v10(s: str | None) -> str:
    return WS_RE.sub(" ", INVISIBLE_FORMAT_RE.sub("", unicodedata.normalize("NFKC", s or ""))).strip()


def tokenize_url_v10(url: str) -> list[str]:
    return [t for t in URL_SPLIT_RE.findall((url or "").lower()) if len(t) >= 2 and t not in URL_STOPWORDS]


def _deduplicate_doubled_label(s: str) -> str:
    words = s.split(" ")
    if len(words) >= 2 and len(words) % 2 == 0:
        half = len(words) // 2
        first = " ".join(words[:half])
        second = " ".join(words[half:])
        if first == second:
            return first
    return s


def _normalize_label_in_name_v10(raw: str, strip_extras: bool) -> str:
    s = norm_v10(raw).lower()
    s = HTML_ENTITY_RE_V10.sub(" ", s)
    s = DIGIT_COMMA_RE_V10.sub(r"\1\2", s)
    s = AMPERSAND_RE_V10.sub(" and ", s)
    if strip_extras:
        s = PAREN_HINT_RE_V10.sub(" ", s)
        s = KBD_SHORTCUT_SUFFIX_RE_V10.sub("", s)
        s = TRAILING_SLASH_KEY_RE_V10.sub("", s)
    s = NON_ALNUM_CLEAN_RE_V10.sub(" ", s)
    s = WS_RE.sub(" ", s).strip()
    return _deduplicate_doubled_label(s) if strip_extras else s


def _is_label_in_name_mismatch_v10(name: str, visible_raw: str) -> bool:
    if not visible_raw:
        return False
    vis = norm_v10(visible_raw)
    if not vis:
        return False
    is_desc = len(name.split(" ")) >= 2 and bool(name) and name[0].isalpha()
    if COMPACT_METRIC_RE_V10.match(vis) and (bool(HAS_DIGIT_RE_V10.search(name)) or is_desc):
        return False
    if BARE_NUMERIC_RE_V10.match(vis) and is_desc:
        return False
    n_clean = _normalize_label_in_name_v10(name, False)
    v_full = _normalize_label_in_name_v10(vis, False)
    v_strip = _normalize_label_in_name_v10(vis, True)
    v_no_count = TRAILING_COUNT_BADGE_RE_V10.sub("", v_strip).strip()
    if not v_strip:
        return False
    if len(v_strip) == 1 and bool(SINGLE_ALPHA_RE_V10.match(v_strip)):
        return False
    if v_full and f" {v_full} " in f" {n_clean} ":
        return False
    if v_strip and f" {v_strip} " in f" {n_clean} ":
        return False
    if len(v_no_count) >= 2 and bool(HAS_DIGIT_RE_V10.search(n_clean)) and f" {v_no_count} " in f" {n_clean} ":
        return False
    if len(n_clean.split(" ")) >= 3 and v_full.startswith(f"{n_clean} "):
        return False
    return True


def extract_v10_rule_features(r: dict[str, Any]) -> list[float]:
    """Exact 40-dim float feature list matching `extractV10RuleFeatures` in `src/features-v4.ts`."""
    base28 = list(extract_v4_features(r))
    ctx = r.get("context") or {}
    pt, st = get_primary_secondary(r)
    role = str(r.get("role") or "img").lower()
    name = norm_v10(pt)
    lower = name.lower()
    stripped_lower = TRAILING_PUNCT_RE_V10.sub("", lower).strip()
    adj = norm_v10(st)
    legend = norm_v10(str(ctx.get("fieldsetLegend") or ""))
    tbl = norm_v10(str(ctx.get("tableHeaders") or ""))
    url = norm_v10(str(ctx.get("urlHint") or ""))
    visible_raw = norm_v10(str(ctx.get("visibleLabel") or ""))
    dup = max(1, int(ctx.get("duplicateCount") or 1))
    wc = len(name.split(" ")) if name else 0
    is_download = bool(ctx.get("isDownload"))
    has_link_purpose = bool(ctx.get("linkPurpose"))

    # Align base28 shortcut slots with rules.ts exemptions (P0-2)
    is_user_handle = (role == "link") and bool(USER_PROFILE_URL_RE_V10.search(url))
    is_docs_api = (role != "img") and bool(API_SYMBOL_RE_V10.match(name)) and not bool(UI_CODE_SUFFIX_RE_V10.search(name))
    filename_hit = bool(FILE_NAME_RE_V10.match(name)) if (role == "link" and "<" not in name) else bool(FILE_EXT_RE.search(name))
    is_filename_v10 = (not is_download) and (filename_hit or bool(CAMERA_RE.match(name)) or bool(RAW_URL_RE.match(name)))
    is_code_id_v10 = (
        (bool(ANY_SNAKE_RE_V10.match(name)) and not is_user_handle)
        or (bool(CAMEL_CODE_RE.match(name)) and not is_docs_api)
        or (role == "img" and bool(KEBAB_RE.match(name)))
    )
    is_label_mismatch_v10 = _is_label_in_name_mismatch_v10(name, visible_raw)
    echo_terms = ROLE_ECHO_TERMS_V10.get(role)
    name_toks = set(tokenize_words(lower))
    has_role_word_v10 = bool(echo_terms and any(t in echo_terms for t in name_toks))

    base28[13] = 1.0 if is_filename_v10 else 0.0
    base28[14] = 1.0 if is_code_id_v10 else 0.0
    base28[17] = 1.0 if is_label_mismatch_v10 else 0.0
    base28[27] = 1.0 if has_role_word_v10 else 0.0

    has_legend = 1.0 if legend else 0.0
    leg_toks = set(tokenize_words(legend))
    pt_toks = set(tokenize_words(name))
    leg_overlap = (len(leg_toks & pt_toks) / max(1, len(pt_toks))) if (leg_toks and pt_toks) else 0.0
    has_tbl = 1.0 if tbl else 0.0
    is_img_url = 1.0 if (role == "img" and len(url) >= 4) else 0.0

    soft_generic_interactive = (not has_link_purpose) and (role in ("link", "button")) and (
        lower in GENERIC_INTERACTIVE_V10 or (role == "link" and lower in GENERIC_LINK_ONLY_V10)
    )

    soft_duplicate_interactive = (not has_link_purpose) and (
        (role == "link" and len(url) > 0 and ((dup >= 3 and wc <= 3) or (dup >= 2 and wc == 1)))
        or (role == "button" and dup >= 3 and wc <= 2 and not adj and not tbl and lower not in STANDARD_CHROME_BUTTONS_V10)
    )

    soft_ai_slop = (role == "img") and (bool(AI_SLOP_OPENER_RE_V10.match(name)) or len(name) > 180)

    soft_filename_url = (not is_download) and (
        filename_hit
        or bool(CAMERA_RE.match(name))
        or bool(DATE_SEQ_RE_V10.match(name))
        or bool(HEX_HASH_RE_V10.match(name))
        or bool(RAW_URL_RE.match(name))
    )

    soft_generic_label = (
        (role == "heading" and stripped_lower in GENERIC_HEADING_V10)
        or (role == "input" and (stripped_lower in GENERIC_WORDS or stripped_lower in GENERIC_INPUT_V10))
    )

    symbols_only = bool(name) and (WORD_CHAR_RE_V10.search(name) is None)
    hard_det_signal = (
        symbols_only
        or bool(OBJECT_LEAK_RE_V10.search(name))
        or bool(RAW_HTML_TAG_RE_V10.search(name))
        or (role == "img" and (base28[16] > 0.5 or lower in GENERIC_WORDS or bool(REDUNDANT_PREFIX_RE_V10.match(name))))
    )

    return base28 + [
        has_legend,
        leg_overlap,
        has_tbl,
        is_img_url,
        1.0 if is_code_id_v10 else 0.0,
        1.0 if is_label_mismatch_v10 else 0.0,
        1.0 if soft_generic_interactive else 0.0,
        1.0 if soft_duplicate_interactive else 0.0,
        1.0 if soft_ai_slop else 0.0,
        1.0 if soft_filename_url else 0.0,
        1.0 if soft_generic_label else 0.0,
        1.0 if hard_det_signal else 0.0,
    ]
