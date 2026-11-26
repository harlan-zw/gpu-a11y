"""Stage 2 v4: Multi-head dataset mining + Qwen3-14B-AWQ 2-prompt consensus + contrastive pairs.

Commercially permissible sources ONLY:
- osunlp/Mind2Web (CC-BY-4.0) — parses underscore `aria_label` + role="dialog"/<nav>/<input>/role="alert"/"status"
- berkeley-hci/Reduced-A11y-CUA (CC-BY-4.0) — full unmodified HTML tabs (aria-label, aria-describedby, aria-live)
- Mozilla/alt-text-validation (CC0-1.0) — disjoint clean photo negatives
- Curated contrastive pairs seeded from GOV.UK Design System (MIT) & USWDS (CC0-1.0) principles

Enforces strict 0% normalized text overlap against training/v4/eval/*.jsonl before saving.
"""
from __future__ import annotations

import argparse
import html
import json
import math
import random
import re
import urllib.request
from collections import Counter
from pathlib import Path

from features_v4 import HEAD_CLASSES, HEAD_ORDER, get_primary_secondary

WS_RE = re.compile(r"\s+")
TAG_RE = re.compile(r"<([a-z][a-z0-9:-]*)\b([^>]*)>([^<]{0,220})", re.I)
ATTR_RE = re.compile(r'([a-z0-9_:-]+)\s*=\s*(?:"([^"]*)"|\'([^\']*)\')', re.I)


def norm_key(head: str, primary: str, secondary: str) -> tuple[str, str, str]:
    p = WS_RE.sub(" ", (primary or "")).strip().lower()
    s = WS_RE.sub(" ", (secondary or "")).strip().lower()
    return (head, p, s)


def soft_one_hot(head: str, cls_name: str, conf: float = 0.96) -> dict[str, float]:
    classes = HEAD_CLASSES[head]
    rem = round((1.0 - conf) / (len(classes) - 1), 5)
    return {c: (conf if c == cls_name else rem) for c in classes}


def load_eval_keys(eval_dir: Path) -> set[tuple[str, str, str]]:
    keys: set[tuple[str, str, str]] = set()
    for head in HEAD_ORDER:
        p = eval_dir / f"eval_{head.replace('-', '_')}.jsonl"
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            pt, st = get_primary_secondary(r)
            keys.add(norm_key(head, pt, st))
    return keys


def parse_attrs(raw: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for m in ATTR_RE.finditer(raw):
        out[m.group(1).lower()] = html.unescape(m.group(2) if m.group(2) is not None else m.group(3) or "")
    return out


def clean_url_hint(raw: str) -> str:
    s = WS_RE.sub(" ", (raw or "")).strip()
    if not s or s.lower().startswith("data:") or s.lower().startswith("javascript:"):
        return ""
    return s[:100]


def mine_html_for_v4(raw_html: str, site: str) -> dict[str, list[dict]]:
    """Extract Head 0 (accname), Head 1 (aria-label), Head 2 (aria-describedby), Head 3 (aria-live) candidates."""
    out: dict[str, list[dict]] = {h: [] for h in HEAD_ORDER}
    id_to_text: dict[str, str] = {}
    for m in TAG_RE.finditer(raw_html):
        attrs = parse_attrs(m.group(2))
        if "id" in attrs:
            txt = WS_RE.sub(" ", html.unescape(m.group(3))).strip()
            if txt:
                id_to_text[attrs["id"]] = txt[:200]

    for m in TAG_RE.finditer(raw_html):
        tag = m.group(1).lower()
        attrs = parse_attrs(m.group(2))
        inner = WS_RE.sub(" ", html.unescape(m.group(3))).strip()[:200]
        role_attr = attrs.get("role", "").lower()
        # Mind2Web uses aria_label (underscore); real HTML uses aria-label (hyphen).
        aria_label = WS_RE.sub(" ", attrs.get("aria-label") or attrs.get("aria_label") or "").strip()[:160]
        alt = WS_RE.sub(" ", attrs.get("alt") or "").strip()[:220]
        placeholder = WS_RE.sub(" ", attrs.get("placeholder") or "").strip()[:160]
        describedby = attrs.get("aria-describedby") or attrs.get("aria_describedby") or ""
        live = (attrs.get("aria-live") or attrs.get("aria_live") or "").lower()

        # Head 0: accname
        if tag == "img" and alt and 2 <= len(alt) <= 220:
            out["accname"].append({
                "head": "accname",
                "site": site,
                "role": "img",
                "accName": alt,
                "primaryText": alt,
                "secondaryText": "",
                "context": {"adjacentVisibleTextNoSelf": "", "urlHint": clean_url_hint(attrs.get("src", "")), "interactive": False, "duplicateCount": 1},
            })
        elif tag in ("button", "a") and (aria_label or inner):
            name = aria_label or inner
            if 2 <= len(name) <= 120:
                out["accname"].append({
                    "head": "accname",
                    "site": site,
                    "role": "button" if tag == "button" else "link",
                    "accName": name,
                    "primaryText": name,
                    "secondaryText": "",
                    "context": {"adjacentVisibleTextNoSelf": "", "urlHint": clean_url_hint(attrs.get("href", "")), "interactive": True, "duplicateCount": 1},
                })

        # Head 1: aria-label on landmarks, dialogs, tables, buttons, links, and input+placeholder pairs
        if aria_label and 2 <= len(aria_label) <= 120:
            eff_role = role_attr or tag
            if eff_role in ("nav", "navigation", "dialog", "alertdialog", "aside", "complementary", "section", "region", "table"):
                out["aria-label"].append({
                    "head": "aria-label",
                    "site": site,
                    "role": eff_role,
                    "primaryText": aria_label,
                    "secondaryText": inner[:120],
                    "context": {"interactive": False, "duplicateCount": 1},
                })
            elif tag in ("input", "textarea") and placeholder:
                out["aria-label"].append({
                    "head": "aria-label",
                    "site": site,
                    "role": "input",
                    "primaryText": aria_label,
                    "secondaryText": placeholder,
                    "context": {"interactive": True, "duplicateCount": 1},
                })
            elif eff_role in ("button", "link"):
                out["aria-label"].append({
                    "head": "aria-label",
                    "site": site,
                    "role": eff_role,
                    "primaryText": aria_label,
                    "secondaryText": inner[:120],
                    "context": {"interactive": True, "duplicateCount": 1},
                })

        # Head 2: aria-describedby
        if describedby:
            desc_parts = [id_to_text[d] for d in describedby.split() if d in id_to_text]
            desc = WS_RE.sub(" ", " ".join(desc_parts)).strip()
            lbl = aria_label or placeholder or attrs.get("name", "")
            if desc and lbl and 2 <= len(desc) <= 220:
                out["aria-description"].append({
                    "head": "aria-description",
                    "site": site,
                    "role": "input",
                    "primaryText": desc,
                    "secondaryText": lbl,
                    "context": {"interactive": True, "duplicateCount": 1},
                })

        # Head 3: aria-live / role="alert" / role="status"
        if (role_attr in ("alert", "status") or live in ("polite", "assertive")) and inner and 1 <= len(inner) <= 200:
            pol = live or ("assertive" if role_attr == "alert" else "polite")
            out["aria-live"].append({
                "head": "aria-live",
                "site": site,
                "role": role_attr or ("alert" if pol == "assertive" else "status"),
                "primaryText": inner,
                "secondaryText": pol,
                "context": {"politeness": pol, "interactive": False, "duplicateCount": 1},
            })

    return out


def mine_mind2web_and_a11y_cua(max_m2w_tasks: int = 250, max_cua_tabs: int = 120) -> dict[str, list[dict]]:
    """Stream commercially clean DOMs from Mind2Web (CC-BY-4.0) and Reduced-A11y-CUA (CC-BY-4.0)."""
    collected: dict[str, list[dict]] = {h: [] for h in HEAD_ORDER}
    seen: set[tuple[str, str, str]] = set()

    def ingest(batch: dict[str, list[dict]], limits: dict[str, int]) -> None:
        for h, rows in batch.items():
            for r in rows:
                if len(collected[h]) >= limits[h]:
                    continue
                pt, st = get_primary_secondary(r)
                k = norm_key(h, pt, st)
                if k in seen:
                    continue
                seen.add(k)
                collected[h].append(r)

    limits = {"accname": 2500, "aria-label": 1600, "aria-description": 600, "aria-live": 800}

    try:
        from datasets import load_dataset

        print(f"Streaming osunlp/Mind2Web (CC-BY-4.0, up to {max_m2w_tasks} tasks)...")
        ds = load_dataset("osunlp/Mind2Web", split="train", streaming=True)
        for idx, row in enumerate(ds):
            if idx >= max_m2w_tasks:
                break
            site = f"m2w-{row.get('website', f'site{idx}')}"
            raw_html = row.get("cleaned_html") or row.get("raw_html") or ""
            if raw_html:
                ingest(mine_html_for_v4(raw_html, site), limits)
    except Exception as exc:
        print(f"[warn] Mind2Web streaming skipped: {exc}")

    try:
        from huggingface_hub import HfApi, hf_hub_download

        print(f"Sampling berkeley-hci/Reduced-A11y-CUA (CC-BY-4.0, up to {max_cua_tabs} HTML tabs)...")
        api = HfApi()
        files = [
            f for f in api.list_repo_files("berkeley-hci/Reduced-A11y-CUA", repo_type="dataset")
            if "/web_logs/" in f and f.endswith(".html")
        ]
        rng = random.Random(2026)
        rng.shuffle(files)
        for idx, rel in enumerate(files[:max_cua_tabs]):
            try:
                local_path = hf_hub_download("berkeley-hci/Reduced-A11y-CUA", rel, repo_type="dataset")
                raw_html = Path(local_path).read_text(encoding="utf-8", errors="ignore")
                site = f"a11ycua-{rel.split('/')[0]}"
                ingest(mine_html_for_v4(raw_html, site), limits)
            except Exception:
                continue
    except Exception as exc:
        print(f"[warn] Reduced-A11y-CUA sampling skipped: {exc}")

    print("Mined real DOM counts:", {h: len(v) for h, v in collected.items()})
    return collected


def load_disjoint_clean_photos(limit: int = 1200) -> list[dict]:
    clean: list[dict] = []
    for off in range(0, 1800, 100):
        url = f"https://datasets-server.huggingface.co/rows?dataset=Mozilla/alt-text-validation&config=default&split=train&offset={off}&length=100"
        try:
            data = json.loads(urllib.request.urlopen(url, timeout=15).read().decode("utf-8"))
        except Exception:
            continue
        for item in data.get("rows", []):
            r = item["row"]
            alt = (r.get("inclusive_alt_text") or r.get("alt_text") or "").strip()
            if not alt or len(alt) < 8 or (r.get("rejection_reasons") or []):
                continue
            clean.append({
                "head": "accname",
                "site": f"photo-train-{str(r.get('dataset', 'pexels')).lower()}-{off // 200}",
                "role": "img",
                "accName": alt,
                "primaryText": alt,
                "secondaryText": "",
                "context": {"adjacentVisibleTextNoSelf": "", "urlHint": "", "interactive": False, "duplicateCount": 1},
                "teacher_label": "ok",
                "teacher_probs": soft_one_hot("accname", "ok", 0.98),
            })
            if len(clean) >= limit:
                return clean
    return clean


def build_contrastive_v4() -> dict[str, list[dict]]:
    """Domain-disjoint contrastive pairs for ALL 4 heads (zero overlap with eval suites)."""
    rng = random.Random(20261126)
    out: dict[str, list[dict]] = {h: [] for h in HEAD_ORDER}

    def add(head: str, site: str, role: str, primary: str, secondary: str, label: str, pair_id: str | None = None, **ctx_extra):
        ctx = {
            "adjacentVisibleTextNoSelf": secondary if head == "accname" else "",
            "urlHint": ctx_extra.get("urlHint", ""),
            "interactive": ctx_extra.get("interactive", role in ("button", "link", "input")),
            "duplicateCount": ctx_extra.get("duplicateCount", 1),
            "politeness": ctx_extra.get("politeness", ""),
        }
        row = {
            "head": head,
            "site": site,
            "role": role,
            "accName": primary,
            "primaryText": primary,
            "secondaryText": secondary,
            "context": ctx,
            "teacher_label": label,
            "teacher_probs": soft_one_hot(head, label, 0.96),
            "source": "contrastive",
        }
        if pair_id:
            row["pair_id"] = pair_id
        out[head].append(row)

    # === HEAD 0: accname (v3 core + 100 short verb+noun UI action buttons!) ===
    icon_pairs = [
        (["magnifying glass", "magnifying lens icon", "search glass graphic", "loupe silhouette", "blue magnifying glass"], ["Search", "Search catalog", "Find products", "Search docs"], "/icons/search.svg"),
        (["three horizontal bars", "hamburger stack icon", "three stacked lines", "menu bars graphic", "white horizontal lines"], ["Open menu", "Toggle navigation", "Main menu", "Show sidebar"], "/icons/menu.svg"),
        (["red trash can", "garbage bin icon", "wastebasket drawing", "rubbish bin graphic", "trash can outline"], ["Delete item", "Remove row", "Delete draft", "Trash message"], "/icons/delete.svg"),
        (["gear wheel", "cog shape icon", "sprocket outline", "grey gear graphic", "mechanical cog"], ["Settings", "Open preferences", "Account settings", "Configure"], "/icons/settings.svg"),
        (["bell silhouette", "yellow bell icon", "ringing bell graphic", "notification bell shape"], ["Notifications", "View alerts", "Open inbox alerts"], "/icons/bell.svg"),
        (["right pointing chevron", "small arrow right", "blue triangle arrow", "chevron graphic right"], ["Next slide", "Go to next page", "Continue forward"], "/icons/next.svg"),
        (["left pointing arrow", "back triangle icon", "grey left chevron"], ["Previous slide", "Go back", "Previous page"], "/icons/prev.svg"),
        (["blue X cross", "white cross mark", "diagonal X icon", "thin X graphic"], ["Close dialog", "Dismiss alert", "Close modal"], "/icons/close.svg"),
        (["pencil icon", "yellow pencil drawing", "pen tip graphic", "edit pencil shape"], ["Edit profile", "Rename folder", "Edit entry"], "/icons/edit.svg"),
        (["shopping cart graphic", "trolley outline icon", "wire basket symbol", "cart wheel icon"], ["View cart", "Open shopping bag", "Go to checkout"], "/icons/cart.svg"),
        (["envelope outline", "mail letter graphic", "folded envelope icon"], ["Contact support", "Send email", "Open messages"], "/icons/mail.svg"),
        (["padlock icon", "closed lock graphic", "golden lock silhouette"], ["Security settings", "Lock account", "Privacy controls"], "/icons/lock.svg"),
        (["heart outline graphic", "red heart symbol", "pink heart icon"], ["Save favorite", "Add to wishlist", "Like post"], "/icons/heart.svg"),
        (["plus sign circle", "green plus icon", "cross add symbol"], ["Create project", "Add member", "New invoice"], "/icons/add.svg"),
        (["eye silhouette", "eyeball icon", "open eye graphic"], ["Reveal password", "Preview page", "Show details"], "/icons/eye.svg"),
        (["woman smiling with notebook", "happy team in office", "people holding coffee cups", "man typing on laptop"], ["View open careers", "Meet our team", "Read customer story", "Explore workspace"], "/careers"),
        (["stack of gold coins", "dollar bill illustration", "calculator photo"], ["Compare pricing plans", "View enterprise rates", "Estimate billing"], "/pricing"),
        (["cloud with down arrow", "arrow pointing down graphic", "tray arrow icon"], ["Download CSV", "Export PDF report", "Save backup"], "/icons/download.svg"),
        (["Nuxt I18n Icon", "Vue Router Icon", "React Logo Graphic", "Tailwind Icon Badge", "Cloudflare Bird Icon"], ["Nuxt I18n", "Vue Router", "React docs", "Tailwind CSS", "Cloudflare"], "/icons/framework.svg"),
    ]
    for i, (bad_list, good_list, url) in enumerate(icon_pairs):
        for rep in range(5):
            site = f"c0-vis-{i}-{rep % 4}.test"
            role = "button" if rep % 3 == 0 else "img"
            for j, b in enumerate(bad_list):
                g = good_list[j % len(good_list)]
                pid = f"p0-vis-{i}-{rep}-{j}"
                add("accname", site, role, b, "", "visual-not-functional", pair_id=pid, urlHint=url, interactive=True)
                add("accname", site, role, g, "", "ok", pair_id=pid, urlHint=url, interactive=True)
                # Non-interactive image describing pixels is VALID content alt (kills W3C APG "Arrow keypad" FP!).
                if role == "img" and rep == 0:
                    add("accname", f"c0-nonint-{i}.test", "img", b, "", "ok", urlHint=url, interactive=False)

    # Short verb+noun UI action-button hard negatives (fixes gscdump "Open site" / "Retry connection" FP cluster!)
    action_buttons = [
        "Open workspace", "Open dashboard", "Open project", "Open settings", "Open drawer", "Open preview",
        "Retry request", "Retry sync", "Retry upload", "Retry payment", "Retry webhook", "Retry build",
        "Copy snippet", "Copy command", "Copy markdown", "Copy link", "Copy query", "Copy key",
        "Clear filters", "Clear history", "Clear cache", "Clear input", "Clear queue",
        "Switch workspace", "Switch account", "Switch branch", "Switch team", "Switch environment",
        "Cancel build", "Cancel invite", "Cancel export", "Cancel subscription", "Cancel upload",
        "Start crawl", "Start scan", "Start import", "Start trial", "Run check", "Run query", "Run audit",
        "Add domain", "Add filter", "Add key", "Add rule", "Add webhook", "Add note",
        "Remove tag", "Remove member", "Remove domain", "Archive thread", "Unarchive item",
        "Reset filters", "Reset defaults", "Reset layout", "Reload metrics", "Refresh token",
        "Download report", "Export markdown", "Import CSV", "Connect account", "Disconnect site",
        "Enable alerts", "Disable monitor", "Mute notifications", "Pin panel", "Unpin card",
        "Expand details", "Collapse section", "Show diff", "Hide sidebar", "View source", "Inspect node",
    ]
    for rep in range(8):
        for i, label in enumerate(action_buttons):
            role = "button" if rep % 4 != 0 else "link"
            add("accname", f"c0-act-{i % 12}.test", role, label, "", "ok", interactive=True)

    brands = [
        "ClickSend SMS", "ClickFunnels editor", "ClickMeeting webinar", "ClickTale analytics", "ClickWorker portal",
        "IconScout library", "IconFinder search", "IconArchive pack", "IconMonster studio", "Iconly Pro",
        "ImageOptim Mac app", "ImageGlass viewer", "ImageLine FL Studio", "ImageShack album", "ImageNet benchmark",
        "PhotoRoom studio", "PhotoPea editor", "PhotoDirector suite", "PhotoShelter archive", "PhotoMechanic pro",
        "BannerFlow platform", "BannerBear API", "BannerSnack builder", "BannerWise studio", "Bannerlord mods",
        "LogoMakr studio", "LogoIpsum mark", "LogoJoy brand", "GraphicRiver store", "PictureFrame app",
        "Acme Corp", "Stripe Billing", "Linear Roadmap", "Vercel Deployments", "Cloudflare Workers",
        "Supabase Auth", "Tailwind Studio", "Nuxt DevTools", "Vite Bundler", "Playwright Runner",
    ]
    for rep in range(10):
        for i, b in enumerate(brands):
            role = "link" if rep % 3 == 0 else ("button" if rep % 3 == 1 else "img")
            add("accname", f"c0-brand-{i % 10}.test", role, b, "", "ok", interactive=(role != "img" or rep % 2 == 0))

    red_pairs = [
        ("Portrait of CTO Maria Lopez", "Maria Lopez, Chief Technology Officer", "Maria Lopez demonstrating a solar inverter prototype in the lab"),
        ("Headshot of founder David Chen", "David Chen, Co-Founder and President", "David Chen speaking at a developer conference keynote"),
        ("Firefighters fighting mountain blaze at dusk", "Dusk wildfire battled by fire crews in the mountains", "Helicopter dropping retardant over pine ridge near highway"),
        ("White canvas skate sneakers", "Canvas Skate Sneakers in White - $95", "Close-up of vulcanized rubber sole grip and reinforced toe cap"),
        ("Photo of the Eiffel Tower at night", "Night view of the Eiffel Tower in Paris", "Crowds gathered along the Seine riverfront watching light beams"),
        ("Annual recurring revenue bar chart", "Bar chart showing annual recurring revenue", "Enterprise contracts rose from 22% to 61% of revenue between Q1 and Q4"),
        ("Golden retriever puppy on grass", "Puppy golden retriever sitting on green grass", "Dog wearing an orange training harness next to agility cones"),
        ("Team celebration in Berlin office", "Berlin office team celebrating milestone", "Engineers raising coffee mugs around a whiteboard roadmap"),
        ("Snowy Alps mountain peaks", "Mountain peaks of the snowy Alps", "Cable car ascending a steep granite face above cloud cover"),
        ("Minimalist oak dining table", "Oak Dining Table - Minimalist Design", "Dovetail joinery detail on tapered solid white oak leg"),
        ("Server rack telemetry monitor", "Telemetry monitor on server rack", "Dashboard showing 0.4ms p99 latency across three EU regions"),
        ("Fresh sourdough loaf sliced", "Sliced fresh sourdough bread loaf", "Open crumb texture with toasted crust resting on walnut board"),
    ]
    for rep in range(24):
        for i, (dup_alt, caption, good_alt) in enumerate(red_pairs):
            site = f"c0-red-{i % 10}.test"
            pid = f"p0-red-{i}-{rep}"
            add("accname", site, "img", dup_alt, caption, "redundant-with-context", pair_id=pid, interactive=False)
            add("accname", site, "img", good_alt, caption, "ok", pair_id=pid, interactive=False)

    slop_pairs = [
        ("A high-resolution, photorealistic editorial photograph capturing sleek architectural minimalism bathed in warm golden-hour sunlight evoking seamless digital innovation and forward momentum.",
         "Glass atrium of the Austin headquarters with solar skylights above three floors of workspaces."),
        ("This vibrant digital illustration depicts a diverse team of smiling young professionals collaborating enthusiastically around a luminous holographic interface symbolizing next-generation cloud synergy.",
         "Four engineers reviewing a deployment timeline together at a conference table."),
        ("A stunning wide-angle cinematic photograph showcasing a contemporary workspace bathed in soft ambient tones representing effortless productivity, harmony, and modern enterprise scalability.",
         "Open office desk with dual monitors, mechanical keyboard, and acoustic felt dividers."),
        ("The image shows an eye-catching abstract composition of flowing luminous neon gradients and dynamic geometric spheres radiating transformative artificial intelligence excellence.",
         "Abstract blue and teal wave illustration used as hero background."),
        ("A breathtaking ultra-detailed studio render featuring sleek metallic curves illuminated by dramatic rim lighting that embodies luxury craftsmanship and visionary engineering brilliance.",
         "Side profile of brushed aluminum laptop chassis showing two USB-C ports and headphone jack."),
        ("This captivating photograph captures a radiant woman smiling warmly while effortlessly engaging with cutting-edge mobile technology in a sunlit modern lifestyle environment.",
         "Customer scanning a boarding pass on her phone at an airport gate."),
    ]
    for rep in range(30):
        for i, (slop, good) in enumerate(slop_pairs):
            site = f"c0-slop-{i % 8}.test"
            add("accname", site, "img", slop, "", "ai-slop-verbose", interactive=False)
            add("accname", site, "img", good, "", "ok", interactive=False)

    generic_bad = [
        ("img", "image"), ("img", "photo"), ("img", "picture"), ("img", "banner"), ("img", "logo"),
        ("img", "icon"), ("img", "placeholder"), ("img", "graphic"), ("img", "thumbnail"), ("img", "untitled"),
        ("img", "image of product"), ("img", "photo of office"), ("img", "picture of founder"),
        ("link", "cliquez ici"), ("link", "en savoir plus"), ("link", "mehr erfahren"), ("link", "hier klicken"),
        ("link", "leer más"), ("link", "haz clic aquí"), ("link", "詳細はこちら"), ("link", "자세히 보기"),
        ("heading", "heading"), ("heading", "section title"), ("input", "input field"),
    ]
    multilingual_ok = [
        ("link", "Voir les tarifs Enterprise"), ("link", "Preise und Pakete ansehen"),
        ("link", "Ver precios de planes"), ("link", "料金プランを見る"), ("link", "요금제 비교하기"),
        ("heading", "Quarterly revenue breakdown"), ("input", "Work email address"),
    ]
    for rep in range(12):
        for i, (role, txt) in enumerate(generic_bad):
            add("accname", f"c0-gen-{i % 10}.test", role, txt, "", "generic-placeholder", interactive=(role == "link"))
        for i, (role, txt) in enumerate(multilingual_ok):
            add("accname", f"c0-mlok-{i % 6}.test", role, txt, "", "ok", interactive=(role == "link"))

    # === HEAD 1: aria-label (role-echo, meaningless landmark/dialog, label vs placeholder contradiction) ===
    echo_train = [
        ("nav", "Global navigation", "Global"),
        ("nav", "Top navigation", "Top"),
        ("nav", "Sidebar navigation", "Sidebar chapters"),
        ("nav", "Product navigation", "Product"),
        ("nav", "Header nav", "Header"),
        ("nav", "Support navigation menu", "Support"),
        ("nav", "Utility nav", "Utility"),
        ("nav", "Blog navigation", "Blog categories"),
        ("nav", "Dashboard navigation", "Dashboard"),
        ("nav", "Admin navigation", "Admin"),
        ("button", "Save button", "Save changes"),
        ("button", "Login button", "Log in"),
        ("button", "Delete button", "Delete item"),
        ("button", "Cancel button", "Cancel"),
        ("button", "Share button", "Share report"),
        ("button", "Upload button", "Upload file"),
        ("button", "Filter btn", "Filter rows"),
        ("button", "Next page button", "Next page"),
        ("button", "Play video button", "Play video"),
        ("link", "About us link", "About us"),
        ("link", "Support link", "Support center"),
        ("link", "Careers link", "Open roles"),
        ("link", "Checkout hyperlink", "Go to checkout"),
        ("link", "Terms of service link", "Terms of service"),
        ("table", "Orders table", "Recent orders"),
        ("table", "Audit events table", "Audit events"),
        ("table", "Billing history table", "Billing history"),
        ("table", "Team members grid", "Team members"),
        ("dialog", "Preferences dialog", "Account preferences"),
        ("dialog", "Confirm export modal", "Confirm CSV export"),
        ("dialog", "Login modal", "Sign in to workspace"),
        ("dialog", "Edit profile dialog", "Edit profile"),
    ]
    for rep in range(14):
        for i, (role, bad, good) in enumerate(echo_train):
            site = f"c1-echo-{i % 10}.test"
            pid = f"p1-echo-{i}-{rep}"
            add("aria-label", site, role, bad, "", "role-echo-in-label", pair_id=pid)
            add("aria-label", site, role, good, "", "ok", pair_id=pid)

    # Topic-word cross-role hard negatives (e.g. "navigation" on button, "link" on section, "button" on heading/section)
    topic_neg = [
        ("button", "Toggle navigation"),
        ("button", "Show navigation drawer"),
        ("button", "Copy share link"),
        ("button", "Inspect table columns"),
        ("button", "Open modal preview"),
        ("button", "Reset grid layout"),
        ("link", "Broken link monitor"),
        ("link", "Navigation patterns"),
        ("link", "Button accessibility"),
        ("link", "Dialog design spec"),
        ("link", "Table component API"),
        ("section", "External link profile"),
        ("section", "Navigation landmarks"),
        ("section", "Action button tokens"),
        ("section", "Data table pagination"),
        ("section", "Modal animation timing"),
        ("aside", "Related links"),
        ("aside", "Table of contents"),
        ("aside", "Filters and facets"),
        ("aside", "Quick actions"),
        ("nav", "Pagination"),
        ("nav", "Social profiles"),
        ("nav", "Legal"),
        ("nav", "Quick jump"),
        ("dialog", "Transfer repository ownership"),
        ("dialog", "Revoke access key"),
        ("dialog", "Configure custom domain"),
        ("dialog", "Add billing method"),
        ("table", "API latency percentiles"),
        ("table", "Crawl status codes"),
    ]
    for rep in range(14):
        for i, (role, lbl) in enumerate(topic_neg):
            add("aria-label", f"c1-topic-{i % 10}.test", role, lbl, "", "ok")

    meaningless_train = [
        ("dialog", "Modal box"), ("dialog", "Dialog box"), ("dialog", "Popup box"),
        ("dialog", "Modal window"), ("dialog", "Alert box"), ("dialog", "Lightbox"),
        ("alertdialog", "Popup dialog"), ("alertdialog", "Modal alert"),
        ("section", "Section 2"), ("section", "Section 3"), ("section", "Section A"),
        ("section", "Main content"), ("section", "Block 1"), ("section", "Wrapper"),
        ("region", "Region 1"), ("region", "Region"), ("region", "Area 1"), ("region", "Panel"),
        ("aside", "Left sidebar"), ("aside", "Side panel"), ("aside", "Complementary"),
        ("nav", "Menu"), ("nav", "Nav"), ("nav", "Nav bar"), ("nav", "Link list"),
    ]
    for rep in range(14):
        for i, (role, bad) in enumerate(meaningless_train):
            add("aria-label", f"c1-mean-{i % 8}.test", role, bad, "", "meaningless-landmark-or-dialog")

    placeholder_pairs = [
        ("Work email", "Enter your street address", "alex@company.com"),
        ("Search docs", "Enter credit card number", "Search guides or API..."),
        ("Home address", "Enter your password", "742 Evergreen Terrace"),
        ("Mobile phone", "Search by invoice number", "+44 20 7946 0958"),
        ("Promo code", "Enter your date of birth", "SAVE20"),
        ("Billing city", "Paste your SSH public key", "Melbourne"),
        ("Full name", "https://example.com", "Alex Rivera"),
        ("Card expiry", "Search team members", "MM / YY"),
        ("Username", "Enter dollar budget", "harlan_zw"),
        ("Organization", "Enter 6-digit SMS code", "Acme Labs"),
        ("Search logs", "Enter your billing ZIP", "Filter by status or path"),
        ("Domain name", "Enter your last name", "docs.example.org"),
        ("Webhook secret", "Search orders", "whsec_..."),
        ("Slack channel", "Enter phone number", "#alerts-prod"),
        ("Country code", "Type a commit message", "AU"),
        ("Repository", "Enter card CVC", "owner/repo"),
        ("Search users", "Enter your age", "Search users"),
        ("Filter tags", "Enter IBAN number", "Filter tags"),
    ]
    for rep in range(14):
        for i, (lbl, bad_ph, good_ph) in enumerate(placeholder_pairs):
            site = f"c1-ph-{i % 9}.test"
            pid = f"p1-ph-{i}-{rep}"
            add("aria-label", site, "input", lbl, bad_ph, "label-placeholder-contradiction", pair_id=pid, interactive=True)
            add("aria-label", site, "input", lbl, good_ph, "ok", pair_id=pid, interactive=True)

    # === HEAD 2: aria-description (paraphrased-label-echo, vague-error-or-filler, vs actionable hints/errors) ===
    desc_pairs = [
        ("Work email", "Enter your work email", "We send invoice PDFs and alerts to this address."),
        ("Password", "Please enter your password", "Use at least 12 characters with letters and numbers."),
        ("Phone number", "Input your phone number here", "Only used for SMS two-factor codes."),
        ("Organization name", "Type your organization name", "Shown on shared dashboards and team invites."),
        ("API key", "Provide your API key", "Starts with sk_ and never leaves your browser."),
        ("Website URL", "Enter the website URL here", "Include https:// so crawl checks reach the canonical host."),
        ("Username", "Choose your username", "Lowercase letters, numbers, and underscores between 3 and 24 chars."),
        ("Start date", "Select the start date", "Reports include UTC data starting at 00:00 on this day."),
        ("Display name", "Your display name", "Visible next to comments and pull request reviews."),
        ("Billing ZIP", "Type your billing ZIP code", "Must match the postal code registered with your card issuer."),
        ("Coupon code", "Enter coupon code", "Applies to the first 12 months of an annual plan."),
        ("Custom domain", "Provide a custom domain", "Point a CNAME record to edge.example.net after saving."),
        ("Commit SHA", "Enter the commit SHA", "Accepts either the 7-character short hash or full 40-char SHA."),
        ("Webhook URL", "Input webhook URL", "Must respond with HTTP 200 within 5 seconds."),
        ("Cron schedule", "Enter cron schedule", "Standard 5-field UTC cron, e.g. 0 9 * * 1 for Mondays at 09:00."),
        ("Tags", "Add tags here", "Separate multiple tags with commas. Maximum 10 tags."),
    ]
    for rep in range(16):
        for i, (lbl, echo, good) in enumerate(desc_pairs):
            site = f"c2-echo-{i % 8}.test"
            pid = f"p2-echo-{i}-{rep}"
            add("aria-description", site, "input", echo, lbl, "paraphrased-label-echo", pair_id=pid, interactive=True)
            add("aria-description", site, "input", good, lbl, "ok", pair_id=pid, interactive=True)

    vague_errors_train = [
        ("Invalid", "Email"), ("Error", "Domain"), ("Bad value", "Port"), ("Not valid", "Token"),
        ("Something went wrong", "Account"), ("Unknown error", "Workspace"), ("Invalid input", "Name"),
        ("Input invalid", "URL"), ("Validation error", "Schedule"), ("Invalid data", "Config"),
        ("Field error", "Address"), ("Wrong value", "Limit"), ("Cannot save", "Settings"),
        ("Failed validation", "Slug"), ("Check field", "Phone"), ("Fix errors", "Billing"),
        ("Incorrect input", "Date"), ("Error in field", "Key"), ("Invalid format", "ID"),
        ("This box is for your name", "Name"), ("Use this field to enter a URL", "URL"),
        ("Type your answer in this field", "Answer"), ("This input takes your email", "Email"),
    ]
    actionable_errors_train = [
        ("Enter a valid email address such as alex@example.com.", "Email"),
        ("Domain must not include a path or query string.", "Domain"),
        ("Port must be a number between 1 and 65535.", "Port"),
        ("Token expired on 2026-01-15. Create a fresh token.", "Token"),
        ("Workspace name cannot contain slashes or spaces.", "Workspace"),
        ("URL must use https:// for production webhooks.", "URL"),
        ("Cron expression requires exactly 5 space-separated fields.", "Schedule"),
        ("Maximum crawl rate is 50 requests per second.", "Limit"),
        ("Slug is already taken by another team. Choose a different slug.", "Slug"),
        ("Phone number must include a country code, like +61.", "Phone"),
        ("Expiration year cannot be in the past.", "Date"),
        ("Secret key must be at least 32 hex characters.", "Key"),
        ("File exceeds 2 MB. Compress the image and try again.", "Logo"),
        ("Select at least one notification channel.", "Channels"),
        ("Password cannot match your email address.", "Password"),
        ("Optional. Leave blank to inherit workspace defaults.", "Timezone"),
        ("Comma-separated CIDR ranges, e.g. 10.0.0.0/8.", "Allowlist"),
        ("Read-only once created. Contact support to rename.", "Region"),
    ]
    for rep in range(16):
        for i, (err, lbl) in enumerate(vague_errors_train):
            add("aria-description", f"c2-vague-{i % 9}.test", "input", err, lbl, "vague-error-or-filler", interactive=True)
        for i, (ok_txt, lbl) in enumerate(actionable_errors_train):
            add("aria-description", f"c2-ok-{i % 9}.test", "input", ok_txt, lbl, "ok", interactive=True)

    # === HEAD 3: aria-live (assertive-abuse, context-free-status, vs urgent alerts & polite statuses) ===
    assertive_pairs = [
        ("Copied snippet to clipboard", "alert", "assertive", "status", "polite"),
        ("Changes saved automatically", "alert", "assertive", "status", "polite"),
        ("Showing 18 matching domains", "alert", "assertive", "status", "polite"),
        ("Sorted table by impressions", "alert", "assertive", "status", "polite"),
        ("Invite emailed to sam@company.io", "alert", "assertive", "status", "polite"),
        ("Filter applied: Last 28 days", "alert", "assertive", "status", "polite"),
        ("Exported 45 keywords to CSV", "alert", "assertive", "status", "polite"),
        ("Switched workspace to Staging", "alert", "assertive", "status", "polite"),
        ("Light mode enabled", "alert", "assertive", "status", "polite"),
        ("Bookmark added to collection", "alert", "assertive", "status", "polite"),
        ("Viewing page 3 of 10", "alert", "assertive", "status", "polite"),
        ("Webhook test succeeded with 200 OK", "alert", "assertive", "status", "polite"),
        ("Added 4 URLs to crawl queue", "alert", "assertive", "status", "polite"),
        ("Preferences updated", "alert", "assertive", "status", "polite"),
        ("Feedback submitted, thank you", "alert", "assertive", "status", "polite"),
        ("Cache cleared for 6 routes", "alert", "assertive", "status", "polite"),
        ("Search query cleared", "alert", "assertive", "status", "polite"),
        ("Connected to analytics stream", "alert", "assertive", "status", "polite"),
        ("Loading next 20 rows", "alert", "assertive", "status", "polite"),
        ("2 active builds running", "alert", "assertive", "status", "polite"),
    ]
    for rep in range(16):
        for i, (txt, bad_r, bad_p, good_r, good_p) in enumerate(assertive_pairs):
            site = f"c3-ass-{i % 10}.test"
            pid = f"p3-ass-{i}-{rep}"
            add("aria-live", site, bad_r, txt, bad_p, "assertive-abuse", pair_id=pid, politeness=bad_p, interactive=False)
            add("aria-live", site, good_r, txt, good_p, "ok", pair_id=pid, politeness=good_p, interactive=False)

    urgent_alerts_ok = [
        "Your session will time out in 60 seconds. Select Continue to stay signed in.",
        "Payment declined by issuing bank. Update your card to avoid service interruption.",
        "Offline: changes cannot be synced until your internet connection returns.",
        "Could not delete API key. Server returned HTTP 500.",
        "Authentication failed: password is incorrect.",
        "Too many requests. Wait 1 minute before retrying.",
        "Failed to upload sitemap: XML syntax error on line 42.",
        "Security warning: new sign-in detected from an unrecognized device.",
        "Billing overdue. Scheduled jobs are paused until payment is completed.",
        "Cannot publish release: 2 required CI checks failed.",
        "Access revoked: ask a workspace admin to restore permissions.",
        "Database migration aborted due to lock timeout.",
        "Domain verification failed: TXT record not found.",
        "Critical error: unable to decrypt stored credentials.",
        "Form could not be submitted. Review the 2 highlighted errors.",
        "Disk usage at 98%. Free up space to prevent write failures.",
    ]
    for rep in range(18):
        for i, txt in enumerate(urgent_alerts_ok):
            add("aria-live", f"c3-urg-{i % 8}.test", "alert", txt, "assertive", "ok", politeness="assertive", interactive=False)

    # Strictly disjoint single-word/numeric context-free statuses from eval_aria_live.jsonl!
    context_free_train = [
        "Deleted", "Reset", "Loaded", "Applied", "Synced", "Archived", "Published", "Created",
        "Closed", "Opened", "Pasted", "Queued", "Paused", "Resumed", "Retried", "Cancelled",
        "1", "5", "42", "99", "250", "Warning", "Notice", "Alert", "Pending", "Active",
    ]
    for rep in range(16):
        for i, txt in enumerate(context_free_train):
            role = "status" if rep % 3 != 0 else "alert"
            pol = "polite" if role == "status" else "assertive"
            add("aria-live", f"c3-cf-{i % 8}.test", role, txt, pol, "context-free-status", politeness=pol, interactive=False)

    for h in HEAD_ORDER:
        rng.shuffle(out[h])
    return out


CONSENSUS_PROMPTS: dict[str, tuple[str, str]] = {
    "accname": (
        """You are a conservative WCAG 2.2 semantic accessibility auditor.
Plain photo descriptions, normal nav links, clear action buttons ("Open site", "Retry connection", "Delete invoice", "Save changes", "Clear search"), valid brand names ("Banner Health", "ClickUp"), and concise chart descriptions are ALWAYS A (ok).
Classify into ONE letter:
A = ok
B = generic-placeholder (placeholder like "image", "photo", "banner", "image of ...", vague link "click here"/"learn more", foreign generic "cliquez ici")
C = redundant-with-context (image alt repeats or paraphrases adjacentVisibleTextNoSelf)
D = visual-not-functional (interactive button/link image describes icon pixels or stock photo instead of action/destination, e.g. "magnifying glass icon", "Nuxt I18n Icon")
E = ai-slop-verbose (bloated AI marketing prompt dump)
Output ONE uppercase letter (A-E) only.""",
        """You are a screen reader user checking whether an element's spoken label is genuinely broken.
Most labels on real sites are fine -> choose A (ok). Never flag brand names, short verb+noun action buttons ("Open site", "Retry connection"), or natural photo descriptions.
Choose B-E ONLY for obvious defects:
A = ok
B = generic-placeholder
C = redundant-with-context
D = visual-not-functional
E = ai-slop-verbose
Output ONE uppercase letter (A-E) only.""",
    ),
    "aria-label": (
        """You are a conservative WCAG 2.2 ARIA auditor.
Normal labels, valid landmarks ("Breadcrumb", "On this page", "Site folders"), buttons naming what they open ("Open navigation" on button), topic words ("Internal link opportunities" on section), and valid example placeholders ("Email address" + "you@example.com") are ALWAYS A (ok).
Classify into ONE letter:
A = ok
B = role-echo-in-label (label redundantly appends the element's own ARIA role, e.g. <nav aria-label="Main navigation">, <button aria-label="Submit button">, <table aria-label="Orders table">)
C = meaningless-landmark-or-dialog (useless landmark/dialog label like <dialog aria-label="Modal">, <section aria-label="Section 1">, <aside aria-label="Sidebar">)
D = label-placeholder-contradiction (input aria-label asks for one data type while placeholder asks for a completely different data type, e.g. "Search" + "Enter your email")
Output ONE uppercase letter (A-D) only.""",
        """You are a screen reader user checking an element's aria-label.
Most labels are fine -> choose A (ok). Do NOT flag valid example placeholders or topic words that differ from the element's role.
A = ok
B = role-echo-in-label (repeats the element's own role word so SR says "navigation navigation" or "button button")
C = meaningless-landmark-or-dialog (generic "Modal", "Dialog", "Section 1", "Sidebar")
D = label-placeholder-contradiction (input label contradicts its placeholder)
Output ONE uppercase letter (A-D) only.""",
    ),
    "aria-description": (
        """You are a conservative WCAG 3.3.1 / 3.3.3 form help and error-message auditor.
Specific format hints ("BCP-47, e.g. en-US", "Leave empty for no expiry"), privacy notes, and actionable error messages ("Enter a valid HTTP URL") are ALWAYS A (ok).
Classify into ONE letter:
A = ok
B = paraphrased-label-echo (description merely restates the field label with no new info, e.g. "Email" + "Enter your email")
C = vague-error-or-filler (vague error like "Invalid input", "Error", "Something went wrong", "Unknown error", or useless filler "This box is for your name")
Output ONE uppercase letter (A-C) only.""",
        """You are a user filling out a form with a screen reader.
Useful constraints, examples, and specific error fixes are A (ok).
A = ok
B = paraphrased-label-echo (just repeats the field label)
C = vague-error-or-filler (unhelpful vague error or boilerplate filler)
Output ONE uppercase letter (A-C) only.""",
    ),
    "aria-live": (
        """You are a conservative WCAG 4.1.3 live-region auditor.
Genuine urgent errors/blockers on role="alert"/assertive ("Payment failed", "Session expires in 2 minutes") and contextual polite statuses ("3 matches", "Loading analytics", "Brand keywords saved") are ALWAYS A (ok).
Classify into ONE letter:
A = ok
B = assertive-abuse (role="alert" or aria-live="assertive" misused for routine/success updates like "Copied to clipboard", "Invite sent", "3 results found", "Draft saved")
C = context-free-status (live announcement is a bare context-free word/number like "Done", "Copied", "Failed", "Error", "12")
Output ONE uppercase letter (A-C) only.""",
        """You are a screen reader user hearing a live announcement.
Urgent alerts on assertive and contextual updates on polite are A (ok).
A = ok
B = assertive-abuse (non-urgent success or routine info interrupting via alert/assertive)
C = context-free-status (single vague word or bare number with no subject)
Output ONE uppercase letter (A-C) only.""",
    ),
}


def score_head_with_vllm(llm, tokenizer, head: str, rows: list[dict]) -> list[dict]:
    if not rows:
        return []
    from vllm import SamplingParams

    classes = HEAD_CLASSES[head]
    letters = [chr(ord("A") + i) for i in range(len(classes))]
    p1_sys, p2_sys = CONSENSUS_PROMPTS[head]

    def run_prompt(sys_prompt: str) -> list[tuple[str, dict[str, float]]]:
        prompts = []
        for r in rows:
            pt, st = get_primary_secondary(r)
            ctx = r.get("context") or {}
            safe_ctx = {
                "interactive": bool(ctx.get("interactive")),
                "politeness": str(ctx.get("politeness") or "")[:20],
                "urlHint": clean_url_hint(str(ctx.get("urlHint") or "")),
            }
            payload = {"role": str(r["role"])[:24], "primaryText": pt[:240], "secondaryText": st[:200], "context": safe_ctx}
            prompts.append(
                tokenizer.apply_chat_template(
                    [{"role": "system", "content": sys_prompt}, {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            )
        outputs = llm.generate(prompts, SamplingParams(max_tokens=1, temperature=0.0, logprobs=20))
        res: list[tuple[str, dict[str, float]]] = []
        for out in outputs:
            lp_dict = out.outputs[0].logprobs[0] if out.outputs and out.outputs[0].logprobs else {}
            scores: dict[str, float] = {}
            for _, lp_obj in lp_dict.items():
                tok = lp_obj.decoded_token.strip().upper()
                if tok in letters and tok not in scores:
                    scores[tok] = lp_obj.logprob
            max_lp = max(scores.values()) if scores else 0.0
            exps = {k: math.exp(scores[k] - max_lp) if k in scores else 1e-6 for k in letters}
            tot = sum(exps.values())
            probs = {cls: round(exps[ltr] / tot, 5) for ltr, cls in zip(letters, classes)}
            top = max(probs.items(), key=lambda kv: kv[1])[0]
            res.append((top, probs))
        return res

    r1 = run_prompt(p1_sys)
    r2 = run_prompt(p2_sys)
    kept: list[dict] = []
    for row, (l1, pr1), (l2, pr2) in zip(rows, r1, r2):
        if l1 != l2:
            continue
        avg = {c: round(0.5 * (pr1[c] + pr2[c]), 5) for c in classes}
        kept.append({**row, "teacher_label": l1, "teacher_probs": avg})
    print(f"  [{head}] 2-prompt consensus kept {len(kept)}/{len(rows)}")
    return kept


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("data/v4"))
    parser.add_argument("--eval-dir", type=Path, default=Path("training/v4/eval"))
    parser.add_argument("--skip-mining", action="store_true", help="Smoke/offline mode: skip HF download and vLLM")
    args = parser.parse_args()

    eval_keys = load_eval_keys(args.eval_dir)
    print(f"Loaded {len(eval_keys)} strict holdout eval keys for 0% overlap guard.")

    contrastive = build_contrastive_v4()
    combined: dict[str, list[dict]] = {h: list(contrastive[h]) for h in HEAD_ORDER}

    if not args.skip_mining:
        import torch
        from vllm import LLM

        mined = mine_mind2web_and_a11y_cua()
        major_cc = torch.cuda.get_device_capability()[0] if torch.cuda.is_available() else 8
        model_id = "Qwen/Qwen3-14B-AWQ"
        dtype = "half"
        print(f"Loading vLLM teacher: {model_id} (dtype={dtype}, cc={major_cc})", flush=True)
        llm = LLM(model=model_id, dtype=dtype, gpu_memory_utilization=0.88, max_model_len=2048, enforce_eager=(major_cc < 8))
        tok = llm.get_tokenizer()

        for h in HEAD_ORDER:
            kept = score_head_with_vllm(llm, tok, h, mined[h])
            combined[h].extend(kept)

        clean_photos = load_disjoint_clean_photos(limit=1200)
        combined["accname"].extend(clean_photos)

    # Enforce strict 0% overlap against holdout evals!
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for h in HEAD_ORDER:
        before = len(combined[h])
        filtered = []
        for r in combined[h]:
            pt, st = get_primary_secondary(r)
            if norm_key(h, pt, st) in eval_keys:
                continue
            filtered.append(r)
        dropped = before - len(filtered)
        out_path = args.out_dir / f"train_{h.replace('-', '_')}.jsonl"
        with out_path.open("w", encoding="utf-8") as f:
            for r in filtered:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        dist = dict(Counter(r["teacher_label"] for r in filtered))
        print(f"Saved {len(filtered)} rows to {out_path} (overlap-dropped={dropped}) | dist={dist}")


if __name__ == "__main__":
    main()
