"""
Build a 45,000+ row, 100% commercially clean (CC-BY-4.0 / MIT / Apache-2.0), zero-leakage
real-HTML + counterfactual training corpus for `accname-deep-v7` (`BAAI/bge-small-en-v1.5`).

Strict zero-leakage / train-eval separation:
  1. Mind2Web TRAIN shards ONLY (`data/train/train_0..6.json`) — zero overlap with `test.zip`!
  2. Reduced-A11y-CUA TRAIN subjects ONLY (`BLVU/*` + `Claude-Sonnet-4.5/Default/*`) — strictly
     subject-disjoint from eval (`SU/*`, `Magnifier/*`, `Screen Reader/*`, `Qwen3-VL-32B-Instruct/*`)!
  3. WebSRC_v1.0 `[:700]` ONLY — strictly disjoint from eval `[700:]`!
  4. HuggingFaceM4/WebSight `v0.2` (1,800 synthetic modern Tailwind/React pages, CC-BY-4.0).
  5. Excludes Siteimprove/alfa, IBMa/equal-access, alphagov, govuk-frontend, w3c/aria-practices,
     cognium/a11y-benchmark, and VeduisWeb so they remain 100% OOD eval.
  6. Strips any non-short-UI training row whose normalized accName overlaps `training/v4/eval/*.jsonl`.

New in v7:
  - Extracts real `<fieldset><legend>` (`[LEGEND]`), table `<th>` headers (`[TBL]`), and
    heading->next-section sibling bodies matching `src/html.ts` + `src/chrome.ts`.
  - Adds `<fieldset><legend>` grouped-vs-ungrouped form label counterfactual twins.
  - Adds authoring-tool placeholder alt & placeholder heading counterfactual twins.
  - Accepts optional `--extra-hard-negatives` JSONL for real-web FP guardrails.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup
from datasets import load_dataset
from huggingface_hub import HfApi, hf_hub_download

WS_RE = re.compile(r"\s+")
HEADING_TAGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
GENERIC_BAD = {
    "click here", "read more", "learn more", "more", "here", "go", "link", "details",
    "image", "img", "photo", "picture", "icon", "logo", "banner", "untitled", "none",
    "null", "undefined", "placeholder", "this link", "this product", "this page",
    "download", "continue", "info", "more info", "see more", "view more", "avatar",
    "thumbnail", "graphic", "hero", "spacer", "blank", "alt", "short description",
}
FILE_EXT_RE = re.compile(r"\.(?:jpe?g|png|gif|bmp|svg|webp|tiff?|ico|avif|heic|pdf)\b", re.I)
CAM_RE = re.compile(r"^(?:img|dsc|dscn|dcim|photo|image|pic|screen\s*shot|capture|pxl)[_\-\s]?\d{2,}", re.I)
CODE_ID_RE = re.compile(r"^(?:[a-z0-9]+_[a-z0-9_]+|[a-z]{2,}[A-Z][a-z][A-Za-z0-9]*)$")
URL_RE = re.compile(r"^(?:https?://|www\.)\S+$", re.I)
PREFIX_RE = re.compile(r"^(?:image|photo|photograph|picture|icon|graphic|illustration) of\b", re.I)


def norm(s: str | None) -> str:
    return WS_RE.sub(" ", (s or "")).strip()


def is_clean_real_name(role: str, text: str) -> bool:
    t = norm(text)
    if len(t) < 2 or len(t) > 140:
        return False
    low = t.lower()
    if low in GENERIC_BAD:
        return False
    if FILE_EXT_RE.search(low) or CAM_RE.match(low) or CODE_ID_RE.match(t) or URL_RE.match(low) or PREFIX_RE.match(low):
        return False
    if role == "img" and len(t.split()) == 1 and len(t) <= 3:
        return False
    return True


def make_row(
    role: str,
    acc_name: str,
    label: str,
    *,
    adj: str = "",
    enclosing: str = "",
    tbl: str = "",
    legend: str = "",
    url: str = "",
    interactive: bool | None = None,
    dup: int = 1,
    visible: str = "",
    is_download: bool = False,
    lang: str = "en",
    pair_id: str | None = None,
    site: str = "real",
    bucket: str = "real-clean",
    sample_weight: float = 1.0,
) -> dict[str, Any]:
    if interactive is None:
        interactive = role in ("link", "button", "input")
    return {
        "role": role,
        "accName": norm(acc_name),
        "label": label,
        "pair_id": pair_id,
        "site": site,
        "bucket": bucket,
        "sample_weight": sample_weight,
        "context": {
            "adjacentVisibleTextNoSelf": norm(adj)[:260],
            "enclosingText": norm(enclosing)[:260],
            "tableHeaders": norm(tbl)[:120],
            "fieldsetLegend": norm(legend)[:120],
            "urlHint": norm(url)[:120],
            "interactive": bool(interactive),
            "duplicateCount": int(dup),
            "visibleLabel": norm(visible)[:120],
            "isDownload": bool(is_download),
            "lang": lang,
        },
    }


def find_legend(el: Any) -> str:
    fs = el.find_parent("fieldset")
    if not fs:
        return ""
    leg = fs.find("legend")
    return norm(leg.get_text(" ", strip=True)) if leg else ""


def find_table_headers(el: Any) -> str:
    cell = el.find_parent(["td", "th"])
    row = el.find_parent("tr")
    table = el.find_parent("table")
    if not (cell and row and table):
        return ""
    row_cells = row.find_all(["td", "th"], recursive=False)
    try:
        col_idx = row_cells.index(cell)
    except ValueError:
        col_idx = -1
    headers: list[str] = []
    for c in row_cells:
        if c.name == "th" and c is not cell:
            t = norm(c.get_text(" ", strip=True))
            if t:
                headers.append(t)
    first_tr = table.find("tr")
    if first_tr and first_tr is not row and col_idx >= 0:
        hcells = first_tr.find_all(["th", "td"], recursive=False)
        if col_idx < len(hcells) and hcells[col_idx].name == "th":
            t = norm(hcells[col_idx].get_text(" ", strip=True))
            if t:
                headers.append(t)
    return " | ".join(headers)[:120]


def extract_elements_from_html(
    raw_html: str, site: str, max_per_doc: int = 55
) -> tuple[list[dict[str, Any]], list[tuple[str, str, str]], list[tuple[str, str, str]]]:
    rows: list[dict[str, Any]] = []
    heading_sections: list[tuple[str, str, str]] = []
    img_contexts: list[tuple[str, str, str]] = []
    try:
        soup = BeautifulSoup(raw_html, "lxml")
    except Exception:
        return rows, heading_sections, img_contexts

    for tag in soup(["script", "style", "noscript", "template"]):
        tag.decompose()

    labels_by_for: dict[str, str] = {}
    for lbl in soup.find_all("label"):
        for_id = lbl.get("for")
        if for_id:
            txt = norm(lbl.get_text(" ", strip=True))
            if txt:
                labels_by_for[str(for_id)] = txt

    page_title = norm(soup.title.get_text(" ", strip=True)) if soup.title else ""
    first_h1 = soup.find("h1")
    page_topic = norm(f"{page_title} {first_h1.get_text(' ', strip=True) if first_h1 else ''}")[:180]

    seen_local: set[tuple[str, str]] = set()
    for el in soup.find_all(["a", "button", "img", "h1", "h2", "h3", "h4", "input", "select", "textarea"]):
        if len(rows) >= max_per_doc:
            break
        if el.get("aria-hidden") == "true" or el.has_attr("hidden"):
            continue
        tname = el.name.lower()
        role = None
        acc = ""
        url = ""
        interactive = False
        visible = ""

        if tname == "img":
            role = "img"
            acc = norm(el.get("aria-label") or el.get("alt") or "")
            url = str(el.get("src") or "")
            if url.startswith("data:"):
                url = ""
            interactive = el.find_parent(["a", "button"]) is not None
        elif tname in ("a", "button"):
            role = "button" if tname == "button" else "link"
            interactive = True
            url = str(el.get("href") or "")
            vis = norm(el.get_text(" ", strip=True))
            al = norm(el.get("aria-label") or "")
            if al:
                acc = al
                if vis and vis.lower() in al.lower():
                    visible = vis
            else:
                acc = vis
        elif tname in ("h1", "h2", "h3", "h4"):
            role = "heading"
            acc = norm(el.get("aria-label") or el.get_text(" ", strip=True))
        elif tname in ("input", "select", "textarea"):
            itype = str(el.get("type") or "text").lower()
            if itype == "hidden":
                continue
            role = "input"
            interactive = True
            eid = str(el.get("id") or "")
            ename = str(el.get("name") or "")
            ac = str(el.get("autocomplete") or "")
            url = norm(" ".join(x for x in (ename, eid, ac) if x))
            lbl = labels_by_for.get(eid) or ""
            if not lbl:
                parent_lbl = el.find_parent("label")
                if parent_lbl:
                    lbl = norm(parent_lbl.get_text(" ", strip=True))
            al = norm(el.get("aria-label") or "")
            if al:
                acc = al
                if lbl and lbl.lower() in al.lower():
                    visible = lbl
            else:
                acc = norm(lbl or el.get("placeholder") or "")

        if not role or not is_clean_real_name(role, acc):
            continue
        key = (role, acc.lower())
        if key in seen_local:
            continue
        seen_local.add(key)

        parent = el.find_parent(["figure", "section", "article", "li", "tr", "div", "p", "form"]) or el.parent
        parent_txt = norm(parent.get_text(" ", strip=True)) if parent else ""
        adj = norm(parent_txt.replace(acc, "", 1))[:220] if parent_txt else ""

        if role == "img" and adj and (acc.lower() == adj.lower() or acc.lower() in adj.lower()):
            continue

        if role == "heading" and len(acc.split()) <= 10:
            sec_parts: list[str] = []
            for sib in el.find_next_siblings(["p", "ul", "ol", "div", "span"], limit=3):
                if (sib.name or "").lower() in HEADING_TAGS:
                    break
                st = norm(sib.get_text(" ", strip=True))
                if len(st) >= 25:
                    sec_parts.append(st)
                    break
            sec_body = norm(" ".join(sec_parts))[:220]
            if len(sec_body) >= 30:
                adj = sec_body
                heading_sections.append((acc, sec_body, site))

        if role == "img" and len(acc.split()) >= 3 and len(page_topic) >= 15:
            img_contexts.append((acc, norm(f"{page_topic} {adj}")[:220], site))

        legend = find_legend(el) if role == "input" else ""
        tbl = find_table_headers(el)
        enc_txt = norm(f"{legend} {parent_txt}")[:220] if legend else parent_txt[:220]

        rows.append(
            make_row(
                role, acc, "ok",
                adj=adj,
                enclosing=enc_txt,
                tbl=tbl,
                legend=legend,
                url=url,
                interactive=interactive,
                visible=visible,
                site=site,
                bucket="real-clean",
            )
        )
    return rows, heading_sections, img_contexts


def mine_all_real_sources(
    mind2web_shards: int, websrc_pages: int, websight_pages: int
) -> tuple[list[dict[str, Any]], list[tuple[str, str, str]], list[tuple[str, str, str]]]:
    docs: list[tuple[str, str]] = []

    # 1. osunlp/Mind2Web TRAIN shards ONLY (zero overlap with test.zip!)
    seen_sites: dict[str, int] = {}
    for idx in range(mind2web_shards):
        rel = f"data/train/train_{idx}.json"
        print(f"[mine-v7] Downloading Mind2Web {rel}...", flush=True)
        path = hf_hub_download("osunlp/Mind2Web", rel, repo_type="dataset")
        tasks = json.loads(Path(path).read_text(encoding="utf-8"))
        for task in tasks:
            site = str(task.get("website") or task.get("domain") or "mind2web")
            if seen_sites.get(site, 0) >= 7:
                continue
            actions = task.get("actions") or []
            if not actions:
                continue
            raw_html = actions[0].get("raw_html") or actions[0].get("cleaned_html") or ""
            if len(raw_html) < 200:
                continue
            seen_sites[site] = seen_sites.get(site, 0) + 1
            docs.append((f"m2w:{site}", raw_html.replace("aria_label=", "aria-label=")))
    print(f"[mine-v7] Mind2Web train docs: {len(docs)} across {len(seen_sites)} sites", flush=True)

    # 2. berkeley-hci/Reduced-A11y-CUA TRAIN subjects ONLY (`BLVU/*` + `Claude-Sonnet-4.5/Default/*`)
    print("[mine-v7] Listing Reduced-A11y-CUA train subjects (BLVU + Claude Default)...", flush=True)
    cua_files = sorted([
        f for f in HfApi().list_repo_files("berkeley-hci/Reduced-A11y-CUA", repo_type="dataset")
        if f.endswith(".html") and "/web_logs/" in f and f.startswith(("BLVU/", "Claude-Sonnet-4.5/Default/"))
    ])

    def fetch_cua(rel: str) -> tuple[str, str] | None:
        try:
            p = hf_hub_download("berkeley-hci/Reduced-A11y-CUA", rel, repo_type="dataset")
            raw = Path(p).read_text(encoding="utf-8", errors="ignore")
            return (f"cua:{Path(rel).parts[0]}/{Path(rel).parts[1]}", raw) if len(raw) >= 200 else None
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=16) as pool:
        cua_docs = [d for d in pool.map(fetch_cua, cua_files) if d is not None]
    docs.extend(cua_docs)
    print(f"[mine-v7] Reduced-A11y-CUA train docs: {len(cua_docs)}", flush=True)

    # 3. X-LANCE/WebSRC_v1.0 `[:700]` ONLY (eval uses `[700:]`)
    print("[mine-v7] Reading WebSRC train pages [:700]...", flush=True)
    try:
        zp = hf_hub_download("X-LANCE/WebSRC_v1.0", "WebSRC_v1.0_test.zip", repo_type="dataset")
        ws_cnt = 0
        with zipfile.ZipFile(zp) as zf:
            for name in zf.namelist():
                if not name.endswith(".html"):
                    continue
                raw = zf.read(name).decode("utf-8", errors="ignore")
                if len(raw) < 200:
                    continue
                site = Path(name).parts[1] if len(Path(name).parts) > 1 else "websrc"
                docs.append((f"websrc:{site}", raw))
                ws_cnt += 1
                if ws_cnt >= websrc_pages:
                    break
        print(f"[mine-v7] WebSRC train docs: {ws_cnt}", flush=True)
    except Exception as exc:
        print(f"[mine-v7] WebSRC skipped: {exc}", flush=True)

    # 4. HuggingFaceM4/WebSight v0.2 streaming (CC-BY-4.0)
    if websight_pages > 0:
        print(f"[mine-v7] Streaming {websight_pages} WebSight v0.2 pages...", flush=True)
        try:
            ds = load_dataset("HuggingFaceM4/WebSight", "v0.2", split="train", streaming=True)
            ws2 = 0
            for i, ex in enumerate(ds):
                raw = ex.get("text") or ""
                if len(raw) >= 200:
                    docs.append((f"websight:{i // 10}", raw))
                    ws2 += 1
                if ws2 >= websight_pages:
                    break
            print(f"[mine-v7] WebSight docs: {ws2}", flush=True)
        except Exception as exc:
            print(f"[mine-v7] WebSight skipped: {exc}", flush=True)

    print(f"[mine-v7] Parsing {len(docs)} real HTML documents...", flush=True)
    all_rows: list[dict[str, Any]] = []
    heading_sections: list[tuple[str, str, str]] = []
    img_contexts: list[tuple[str, str, str]] = []
    seen_global: set[tuple[str, str, str]] = set()

    for site, raw in docs:
        r, hs, ic = extract_elements_from_html(raw, site)
        for row in r:
            k = (row["role"], row["accName"].lower(), row["context"]["adjacentVisibleTextNoSelf"][:40].lower())
            if k not in seen_global:
                seen_global.add(k)
                all_rows.append(row)
        heading_sections.extend(hs)
        img_contexts.extend(ic)

    print(
        f"[mine-v7] Extracted {len(all_rows)} clean real elements | {len(heading_sections)} heading-section | {len(img_contexts)} img-context",
        flush=True,
    )
    return all_rows, heading_sections, img_contexts


def build_hard_counterfactuals_v7(
    heading_sections: list[tuple[str, str, str]],
    img_contexts: list[tuple[str, str, str]],
    rng: random.Random,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    pid = 0

    def next_pid(tag: str) -> str:
        nonlocal pid
        pid += 1
        return f"{tag}:{pid}"

    # 1. Heading vs Section Content Contradictions (real cross-domain swaps + placeholder headings!)
    GENERIC_MARKETING_HEADINGS = {
        "welcome", "overview", "introduction", "about", "about us", "features", "highlights",
        "benefits", "why us", "why choose us", "get started", "getting started", "how it works",
        "built for speed", "simple pricing", "ready to start", "learn more", "summary", "details",
        "faq", "frequently asked questions", "contact", "contact us", "support", "resources",
        "latest news", "recent updates", "testimonials", "what people say", "our mission", "our story",
        "next steps", "key takeaways", "at a glance", "quick start", "more information", "notes",
    }
    topical_hs = [
        (h, body, site)
        for h, body, site in heading_sections
        if 1 <= len(h.split()) <= 6
        and h.lower().strip(":?!.") not in GENERIC_MARKETING_HEADINGS
        and len(body.split()) >= 8
        and any(w in body.lower() for w in re.findall(r"[a-z]{4,}", h.lower()))
    ]
    rng.shuffle(topical_hs)
    for i in range(min(2800, len(topical_hs))):
        h, body, site = topical_hs[i]
        body_toks = set(re.findall(r"[a-z]{4,}", body.lower()))
        wrong_h = None
        for _ in range(15):
            cand_h, _, cand_site = topical_hs[rng.randrange(len(topical_hs))]
            if cand_site == site:
                continue
            cand_toks = set(re.findall(r"[a-z]{4,}", cand_h.lower()))
            if cand_toks and len(cand_toks & body_toks) == 0:
                wrong_h = cand_h
                break
        if not wrong_h:
            continue
        p = next_pid("headswap")
        out.append(make_row("heading", h, "ok", adj=body, enclosing=body, interactive=False, pair_id=p, site=site, bucket="heading-match"))
        out.append(make_row("heading", wrong_h, "generic-placeholder", adj=body, enclosing=body, interactive=False, pair_id=p, site=site, bucket="heading-mismatch"))

    # Placeholder/dummy headings (Hello world, Lorem ipsum, Test heading, Section 1, Heading goes here)
    placeholder_headings = [
        "Hello world", "Lorem ipsum", "Lorem ipsum dolor", "Test heading", "Sample heading",
        "Insert heading here", "Add title here", "Section 1", "Section 2", "Heading 1", "Subheading",
        "New section", "Placeholder title", "Default heading", "Content block",
    ]
    real_bodies = [
        "We are open Monday through Friday from 9:00 to 17:00 and closed on public holidays.",
        "Submit your completed reimbursement form within thirty days of travel.",
        "Two-factor authentication adds a one-time code check whenever you sign in.",
        "Standard ground delivery arrives in three to five business days across all regions.",
        "Cancel or downgrade your workspace plan at any time from the billing tab.",
        "Install Node.js 22 or newer before running the local development server.",
    ]
    for i, ph in enumerate(placeholder_headings):
        for j, body in enumerate(real_bodies):
            p = next_pid("phhead")
            good_h = ["Business hours", "Expense reimbursement", "Two-factor security", "Shipping times", "Plan cancellation", "Setup requirements"][j]
            out.append(make_row("heading", ph, "generic-placeholder", adj=body, enclosing=body, interactive=False, pair_id=p, site=f"phhead:{i}", bucket="placeholder-heading-bad"))
            out.append(make_row("heading", good_h, "ok", adj=body, enclosing=body, interactive=False, pair_id=p, site=f"phhead:{i}", bucket="placeholder-heading-ok"))

    # Valid creative/marketing headings (prevent FPs on landing pages!)
    marketing_ok = [
        ("Built for speed", "Deploy globally to 300 edge locations in under 30 seconds with zero cold starts."),
        ("Why developers switch", "Instant HMR, strict TypeScript inference, and zero config bundles out of the box."),
        ("Simple, transparent pricing", "Start free with 100k requests per month and upgrade only when traffic grows."),
        ("Ready to ship?", "Connect your GitHub repository and preview every pull request automatically."),
        ("What makes it different", "Every check runs locally in under two milliseconds without sending HTML to an API."),
        ("Trusted by engineering teams", "Over 40,000 repositories use automated checks on every commit."),
        ("How it works", "Install the package, add one line to your config, and review findings inline."),
        ("At a glance", "Compare latency, payload size, and recall across CPU and WebGPU backends."),
        ("Get started in minutes", "Run pnpm add in your project root and execute your first audit from the terminal."),
        ("Peace of mind", "Automatic rollbacks and hourly snapshots protect your production databases."),
        ("The bottom line", "Faster builds reduce CI spend by 42% across monorepos."),
        ("Everything you need", "Built-in analytics, error tracking, and instant alerts in one dashboard."),
        ("Opening hours", "We are open Monday through Friday from 9am to 5pm and Saturday from 10am to 2pm."),
        ("Store schedule", "Visit our downtown branch Monday to Friday between 8:30 and 17:30."),
        ("Contact details", "Reach our support desk by phone or email any weekday during business hours."),
    ]
    for idx_m, (mh, mb) in enumerate(marketing_ok * 15):
        out.append(make_row("heading", mh, "ok", adj=mb, enclosing=mb, interactive=False, site=f"mkt:{idx_m % 15}", bucket="marketing-heading-ok"))

    # 2. Explicit Chart/Diagram Topic Contradictions + Authoring-Tool Placeholder Alts + Real Editorial Photo OK Guardrails
    # (Dropped naive random img-topic-mismatch swaps: real editorial/stock photos rarely share words with adjacent marketing copy!)
    topic_charts = [
        ("Climate policy overview Global carbon emissions rose 1.2% across transport sectors in 2024.",
         "Bar chart showing global transport carbon emissions by region from 2015 to 2024.",
         "Pie chart showing quarterly smartphone market share by operating system."),
        ("Pediatric nutrition guide Balanced meals support healthy bone density during childhood.",
         "Infographic comparing daily calcium and vitamin D intake recommendations by age.",
         "Line graph tracking semiconductor fabrication yields across 3nm wafer lots."),
        ("Cybersecurity incident response Isolating compromised credentials stops lateral movement.",
         "Flowchart illustrating the five steps of credential revocation and network containment.",
         "Diagram of unrelated culinary utensils, gardening tools, and random geometric icons."),
        ("Urban transit expansion New light rail lines cut commuter travel times by 28%.",
         "Route map highlighting the twelve stations along the new Eastside light rail corridor.",
         "Scatter plot comparing annual rainfall levels with wheat harvest yields in Kansas."),
        ("Mental wellness resources Regular sleep schedules reduce workplace burnout symptoms.",
         "Chart illustrating average sleep duration versus self-reported stress scores.",
         "A diagram of unrelated objects and ideas showing car engines, musical notes, and abstract symbols."),
        ("Retirement savings strategies Compounding interest rewards early index fund contributions.",
         "Growth curve comparing portfolio balances starting at age 25 versus age 40.",
         "Anatomical illustration of the human respiratory tract and bronchial branches."),
        ("Ocean biodiversity report Coral bleaching events intensified during warm El Nino cycles.",
         "Map showing coral reef heat stress alerts across the Pacific basin.",
         "Floor plan of a three-bedroom suburban home with attached two-car garage."),
        ("Software release velocity Automated canary rollouts catch regressions before full traffic.",
         "Timeline showing canary traffic shifting from 5% to 100% after error rate checks pass.",
         "Photographic collage of medieval castles, pottery shards, and assorted botanical leaves."),
    ]
    for idx_t, (ctx, good_alt, bad_alt) in enumerate(topic_charts * 20):
        p = next_pid("chartswap")
        out.append(make_row("img", good_alt, "ok", adj=ctx, enclosing=ctx, interactive=False, pair_id=p, site=f"chart:{idx_t % 8}", bucket="img-chart-ok"))
        out.append(make_row("img", bad_alt, "generic-placeholder", adj=ctx, enclosing=ctx, interactive=False, pair_id=p, site=f"chart:{idx_t % 8}", bucket="img-chart-mismatch"))

    # Real editorial/stock/cartoon/product photos paired with NON-overlapping marketing blurbs -> ALWAYS OK!
    editorial_scenes = [
        ("A cartoon dog reading a book", "New here? Learn how to adopt a rescue pet in three steps."),
        ("A cartoon dog laying in a doghouse", "Need to rehome a pet? Explore local shelter support programs."),
        ("Mid adult cheerful couple cooking together in a kitchen", "Best Diets for 2026: Compare nutritionist rankings and meal plans."),
        ("Diverse group of young professionals smiling together", "Empowering communities to spot online scams and protect privacy."),
        ("Chef serving wood-fired pizzas in a low-lit restaurant", "Celebrating independent culinary founders across the Midwest."),
        ("Electric SUV driving alongside a rocky mountain outcrop", "Explore zero-emission lease offers and range estimates."),
        ("Woman typing on a laptop at a sunny cafe table", "Flexible cloud workspaces built for distributed product teams."),
        ("Runner lacing sneakers on a city bridge at sunrise", "Track training load, recovery scores, and weekly mileage."),
        ("Family unloading groceries from the trunk of a station wagon", "Save up to 15% on recurring household deliveries."),
        ("Hikers overlooking a pine valley under clear blue skies", "Plan your next weekend getaway with instant cabin booking."),
        ("Barista steaming milk behind a wooden espresso counter", "Join our loyalty program for free birthday drinks."),
        ("Engineer wearing a hard hat inspecting wind turbines", "Annual sustainability report and renewable grid milestones."),
        ("Child painting watercolors at a kitchen table", "Back-to-school creative kits with free two-day shipping."),
        ("Golden retriever catching a frisbee on a sandy beach", "Compare pet insurance plans with zero annual payout caps."),
        ("Person shrugging", "Residential property prices shifted 2.4% in Q3."),
        ("Winking face with tongue", "Share your favorite trivia question in the replies below."),
        ("Rare dramatic footage shows orcas hunting gray whales", "Top Stories by Weather Desk: Weekend coastal advisory."),
        ("Best Buy Totaltech", "Learn more about annual member benefits and 24/7 support."),
    ]
    for idx_ed, (scene_alt, blurb) in enumerate(editorial_scenes * 35):
        out.append(make_row("img", scene_alt, "ok", adj=blurb, enclosing=blurb, interactive=False, site=f"edphoto:{idx_ed % len(editorial_scenes)}", bucket="editorial-photo-unrelated-ctx-ok"))
        out.append(make_row("img", scene_alt, "ok", adj="", enclosing="", interactive=False, site=f"edphoto-bare:{idx_ed % len(editorial_scenes)}", bucket="editorial-photo-unrelated-ctx-ok"))

    # Real-world interactive shortcut, player, and map controls with noisy adjacent text -> ALWAYS OK!
    shortcut_controls = [
        ("button", "Play (SPACE)", "Top Stories 02:10 Autoplay next video"),
        ("button", "Pause (k)", "Now playing chapter 3 of 8"),
        ("button", "Unmute (m)", "00:21 / 04:15 HD captions on"),
        ("button", "Mute (m)", "Volume 80% Live broadcast"),
        ("button", "Fullscreen (f)", "Playback speed 1.25x Theater mode"),
        ("button", "Search (Cmd+K)", "Docs API Guides Changelog"),
        ("button", "Street View", "Turn left onto Oak Avenue 0.4 mi"),
        ("button", "Zoom in", "Map data copyright contributors"),
        ("button", "Zoom out", "Map data copyright contributors"),
        ("button", "Forward", "Hotels from $145 Flights from $210"),
        ("button", "Close dialog", "Drive worry-free for 90 days or 4,000 miles"),
        ("button", "close dialog", "Subscribe to weekly product updates"),
        ("button", "Microsoft Rewards", "Sign in Mobile apps and points"),
        ("button", "Next slide", "Featured collections spring lookbook"),
        ("button", "Previous slide", "Featured collections spring lookbook"),
        ("link", "See more information on Data safety", "Developer provided privacy practices"),
    ]
    for idx_sc, (r_sc, nm_sc, ctx_sc) in enumerate(shortcut_controls * 30):
        out.append(make_row(r_sc, nm_sc, "ok", adj=ctx_sc, enclosing=ctx_sc, interactive=True, site=f"scbtn:{idx_sc % len(shortcut_controls)}", bucket="shortcut-and-map-controls-ok"))

    authoring_placeholders = [
        "short description", "enter alt text", "insert alt text here", "image description here",
        "add description", "alt text goes here", "describe this image", "default alt text",
        "replace with alt text", "sample image description", "write alternative text", "no description available",
        "undefined logo", "null avatar", "undefined icon", "null image",
    ]
    for idx_ap, ap in enumerate(authoring_placeholders * 12):
        p = next_pid("authph")
        out.append(make_row("img", ap, "generic-placeholder", interactive=False, pair_id=p, site=f"authph:{idx_ap % len(authoring_placeholders)}", bucket="authoring-placeholder-bad"))
        out.append(make_row("img", "Product dashboard showing weekly revenue trend chart", "ok", interactive=False, pair_id=p, site=f"authph:{idx_ap % len(authoring_placeholders)}", bucket="authoring-placeholder-ok"))

    # 3. Visual-Not-Functional Interactive Icons (diverse colors/shapes -> functional URLs)
    visual_icon_specs = [
        (["magnifying glass", "blue magnifying glass", "black lens icon", "search glass graphic"], "Search", "/icons/search.svg"),
        (["trash bin", "red garbage can", "gray trash icon", "rubbish bin graphic"], "Delete item", "/icons/delete.svg"),
        (["cog icon", "gray cogwheel", "mechanical gear", "silver sprocket"], "Settings", "/icons/settings.svg"),
        (["shopping basket graphic", "trolley outline", "blue cart icon", "wheeled basket"], "Shopping cart", "/cart"),
        (["pencil outline", "yellow pencil icon", "angled pen graphic"], "Edit", "/icons/edit.svg"),
        (["three horizontal lines", "stacked bars graphic", "black hamburger lines"], "Open menu", "/icons/menu.svg"),
        (["yellow bell icon", "ringing bell graphic", "outline bell shape"], "Notifications", "/notifications"),
        (["closed padlock", "gold lock graphic", "security padlock icon"], "Security settings", "/security"),
        (["downward arrow", "tray with arrow icon", "blue down chevron graphic"], "Download file", "/download"),
        (["paper plane graphic", "folded airplane icon", "blue dart shape"], "Send message", "/send"),
        (["heart outline", "red heart shape", "pink heart graphic"], "Save to favorites", "/favorites"),
        (["curved arrow left", "bent backward arrow", "left U-turn graphic"], "Undo", "/undo"),
        (["circular arrows", "two curved arrows", "spinning loop graphic"], "Refresh", "/refresh"),
        (["envelope outline", "white mail envelope", "sealed letter graphic"], "Messages", "/inbox"),
        (["house silhouette", "blue roof outline", "small cottage graphic"], "Home", "/"),
        (["printer silhouette", "gray printer graphic", "paper printer icon"], "Print page", "/print"),
        (["plus sign in circle", "green cross graphic", "bold plus shape"], "Add item", "/new"),
        (["three connected dots", "branching nodes icon", "upward box arrow graphic"], "Share", "/share"),
        (["sliders icon", "horizontal toggle bars", "funnel outline graphic"], "Filter results", "/filter"),
        (["person silhouette", "head and shoulders outline", "gray user bust graphic"], "Account profile", "/profile"),
    ]
    for idx_v, (visuals, func_name, url_hint) in enumerate(visual_icon_specs):
        for vis in visuals:
            for role in ("img", "button"):
                p = next_pid("vis")
                out.append(make_row(role, vis, "visual-not-functional", url=url_hint, interactive=True, pair_id=p, site=f"vis:{idx_v}", bucket="visual-icon-bad"))
                out.append(make_row(role, func_name, "ok", url=url_hint, interactive=True, pair_id=p, site=f"vis:{idx_v}", bucket="visual-icon-ok"))
        out.append(make_row("img", f"A {visuals[0]} resting on a wooden desk in an antique shop", "ok", adj="Vintage hardware collection from 1950.", interactive=False, site=f"vis-ed:{idx_v}", bucket="editorial-photo-ok"))

    # 4. Semantic Paraphrase Redundancy vs Distinct Caption / Extended Description
    paraphrase_pairs = [
        ("Doctors examining MRI scans in a hospital lab", "Physicians reviewing brain imaging inside a medical clinic", "New diagnostic protocol reduces wait times by 40%."),
        ("Cyclists racing uphill through alpine fog", "Bike riders climbing a misty mountain pass", "Stage 14 covers 168 kilometers across two peaks."),
        ("Barista pouring steamed milk into espresso", "Coffee maker crafting latte art in a ceramic cup", "Single-origin beans roasted weekly in Melbourne."),
        ("Engineers inspecting solar panels on a rooftop", "Technicians checking photovoltaic arrays atop a building", "Commercial installations qualify for federal rebates."),
        ("Students collaborating around laptops in a library", "University learners working together on computers in a study hall", "Fall semester tutoring hours start September 4."),
        ("Chef slicing fresh salmon on a wooden board", "Cook preparing raw fish fillets on a butcher block", "Reserve a counter seat for our tasting menu."),
        ("Cargo ship docking at a container port at dusk", "Freight vessel arriving at a shipping terminal during twilight", "Q3 maritime import volume climbed 6.4% year over year."),
        ("Hiker standing on a granite ridge overlooking a valley", "Backpacker gazing down at a canyon from a rocky summit", "Trail permits are required from May through October."),
        ("Children planting saplings in a community park", "Kids putting young trees into soil at a neighborhood garden", "Volunteers planted 400 native oaks this weekend."),
        ("Musician tuning an acoustic guitar backstage", "Guitarist adjusting strings behind the concert curtain", "Doors open at 7:30 PM with local openers first."),
        ("Red wool winter coat with brass buttons", "Wool Winter Coat in Red with Brass Buttons - $189", "Dry clean only; ships free in 2 business days."),
        ("Stainless steel insulated travel mug", "Insulated Travel Mug in Stainless Steel - $34", "Keeps drinks hot for 12 hours; dishwasher safe lid."),
        ("Minimalist oak standing desk with cable tray", "Oak Standing Desk with Built-in Cable Tray - $649", "Dual motors adjust smoothly from 65 to 125 cm."),
        ("Wireless noise cancelling over-ear headphones", "Over-Ear Wireless Noise Cancelling Headphones - $299", "Up to 40 hours of battery life with fast USB-C charging."),
    ]
    for idx_p, (alt_txt, para_cap, good_cap) in enumerate(paraphrase_pairs * 14):
        p = next_pid("para")
        out.append(make_row("img", alt_txt, "redundant-with-context", adj=para_cap, enclosing=para_cap, interactive=False, pair_id=p, site=f"para:{idx_p % len(paraphrase_pairs)}", bucket="paraphrase-redundant"))
        out.append(make_row("img", alt_txt, "ok", adj=good_cap, enclosing=good_cap, interactive=False, pair_id=p, site=f"para:{idx_p % len(paraphrase_pairs)}", bucket="distinct-caption-ok"))
        ext_desc = f"{para_cap}. {good_cap} Additional detailed data table and full historical context explaining every single measurement, date, coordinate, source citation, and methodology note for readers who want an in-depth breakdown beyond the concise summary shown in the image alt text."
        out.append(make_row("img", alt_txt, "ok", adj=ext_desc, enclosing=ext_desc, interactive=False, site=f"ext:{idx_p % len(paraphrase_pairs)}", bucket="extended-desc-ok"))

    # 5. AI-Slop Verbose Alt Text
    slop_adjs = ["vibrant", "eye-catching", "stunning", "captivating", "sleek", "dynamic", "breathtaking", "ultra-detailed", "hyper-realistic", "luminous"]
    slop_nouns = ["digital illustration", "3D rendering", "editorial composition", "artistic depiction", "visual representation", "stock photograph"]
    slop_themes = [
        "symbolizing seamless cloud synergy and enterprise digital transformation",
        "evoking modern innovation, limitless collaboration, and next-generation productivity",
        "capturing the essence of holistic wellness and harmonious lifestyle balance",
        "representing interconnected global networks and transformative AI workflows",
        "conveying timeless sophistication, effortless elegance, and artisanal craftsmanship",
    ]
    for i in range(600):
        a1, a2 = rng.sample(slop_adjs, 2)
        bad_alt = f"A {a1}, {a2} {rng.choice(slop_nouns)} showcasing abstract geometric forms {rng.choice(slop_themes)} against a softly glowing gradient backdrop."
        good_alt = rng.choice([
            "Architecture diagram showing request flow from edge CDN to regional D1 database.",
            "Screenshot of the billing settings panel with monthly usage chart.",
            "Team photo taken outside the Sydney office after the v2 launch.",
            "Line chart comparing p95 response latency before and after edge caching.",
        ])
        p = next_pid("slop")
        out.append(make_row("img", bad_alt, "ai-slop-verbose", interactive=False, pair_id=p, site=f"slop:{i % 40}", bucket="ai-slop-bad"))
        out.append(make_row("img", good_alt, "ok", interactive=False, pair_id=p, site=f"slop:{i % 40}", bucket="ai-slop-ok"))

    # 6. Ambiguous In-Context Links (ONLY genuine ambiguous single-word links, NOT bare HTML/EPUB without bad context)
    ambig_links = [
        ("Workshop", "The committee held a summit in Vienna in June to collect feedback on open standards.", "/2024/summit-notes.html", "Vienna summit notes"),
        ("Report", "Our research team surveyed 500 engineers about build tool performance last autumn.", "/surveys/build-perf.html", "Build tool performance report"),
        ("Document", "Policy changes take effect next quarter for all enterprise workspace owners.", "/policy/q2-changes.html", "Q2 enterprise policy changes"),
        ("Article", "Security researchers published an analysis of supply chain attacks in npm packages.", "/blog/npm-supply-chain", "npm supply chain attack analysis"),
        ("Guide", "We added zero-downtime migration instructions for Postgres 17 upgrades.", "/docs/pg17-migration", "Postgres 17 migration guide"),
        ("Specs", "Hardware dimensions and thermal limits were updated for the Rev C enclosure.", "/hardware/rev-c-specs", "Rev C enclosure specs"),
        ("Slides", "Keynote talk on WebGPU compute shaders from Chrome Dev Summit.", "/talks/webgpu-slides", "WebGPU compute shaders slides"),
        ("Video", "Live walkthrough of debugging hydration mismatches in Nuxt 4.", "/videos/hydration-debug", "Debugging hydration mismatches video"),
    ]
    for idx_a, (bad_l, ctx, url, good_l) in enumerate(ambig_links * 28):
        p = next_pid("ambiglink")
        out.append(make_row("link", bad_l, "ambiguous-in-context", adj=ctx, enclosing=ctx, url=url, interactive=True, pair_id=p, site=f"ambig:{idx_a % len(ambig_links)}", bucket="ambig-link-bad"))
        out.append(make_row("link", good_l, "ok", adj=ctx, enclosing=ctx, url=url, interactive=True, pair_id=p, site=f"ambig:{idx_a % len(ambig_links)}", bucket="ambig-link-ok"))

    # 7. NEW in v7: Fieldset Legend Grouped (OK!) vs Ungrouped Duplicate Form Labels (FAIL!)
    fieldset_specs = [
        ("Street", "shipping-street", "Shipping address", "Shipping address Street City Billing address Street City"),
        ("Name", "billing-name", "Billing contact", "Shipping contact Name Phone Billing contact Name Phone"),
        ("Phone", "emergency-phone", "Emergency contact", "Primary contact Phone Email Emergency contact Phone Email"),
        ("Email", "billing-email", "Billing contact", "Account owner Email Phone Billing contact Email Phone"),
        ("City", "delivery-city", "Delivery address", "Pickup location City State Delivery location City State"),
        ("Postal code", "billing-zip", "Billing address", "Shipping address Postal code Billing address Postal code"),
    ]
    for idx_f, (short_lbl, fname, legend_txt, ungrouped_ctx) in enumerate(fieldset_specs * 45):
        p = next_pid("fslegend")
        # WITH <fieldset><legend>, a short label like "Street" is 100% WCAG compliant!
        out.append(make_row("input", short_lbl, "ok", adj=legend_txt, enclosing=f"{legend_txt} {short_lbl}", legend=legend_txt, url=fname, interactive=True, pair_id=p, site=f"fs:{idx_f % 6}", bucket="fieldset-legend-ok"))
        # WITHOUT <fieldset><legend> when two sections repeat the same bare label, it is ambiguous!
        out.append(make_row("input", f"{short_lbl}:", "generic-placeholder", adj=ungrouped_ctx, enclosing=ungrouped_ctx, legend="", url=fname, interactive=True, pair_id=p, site=f"fs:{idx_f % 6}", bucket="dup-form-bad"))

    # 8. Brand/logo alt vs filename src mismatch (generalizes to alt="BrandA" on src="brand-b-logo.png")
    brands = [
        ("Twitter", "twitter"), ("GitHub", "github"), ("Slack", "slack"), ("Stripe", "stripe"),
        ("Cloudflare", "cloudflare"), ("Google", "google"), ("Apple", "apple"), ("Microsoft", "microsoft"),
        ("Spotify", "spotify"), ("Netflix", "netflix"), ("Airbnb", "airbnb"), ("Shopify", "shopify"),
        ("Figma", "figma"), ("Linear", "linear"), ("Vercel", "vercel"), ("Netlify", "netlify"),
        ("BBC", "bbc"), ("Reuters", "reuters"), ("Mozilla", "mozilla"), ("Docker", "docker"),
    ]
    for i, (b_name, b_slug) in enumerate(brands):
        for j in range(4):
            _, other_slug = brands[(i + j + 1) % len(brands)]
            p = next_pid("brandsrc")
            out.append(make_row("img", b_name, "ok", url=f"/assets/logos/{b_slug}-dark.png", interactive=False, pair_id=p, site=f"brandsrc:{i}", bucket="brand-src-ok"))
            out.append(make_row("img", b_name, "generic-placeholder", url=f"/assets/logos/{other_slug}-dark.png", interactive=False, pair_id=p, site=f"brandsrc:{i}", bucket="brand-src-mismatch"))

    # 9. Valid short UI buttons & nav links (zero-FP anchor!)
    clean_short_ui = [
        ("button", "Save"), ("button", "Cancel"), ("button", "Close"), ("button", "Submit"),
        ("button", "Delete"), ("button", "Edit"), ("button", "Back"), ("button", "Next"),
        ("button", "Search"), ("button", "Filter"), ("button", "Copy"), ("button", "Share"),
        ("button", "Retry"), ("button", "Refresh"), ("button", "Login"), ("button", "Sign in"),
        ("button", "Subscribe"), ("button", "Apply"), ("button", "Reset"), ("button", "Confirm"),
        ("button", "Expand"), ("button", "Collapse"), ("button", "Hide"), ("button", "Show"),
        ("button", "Play"), ("button", "Pause"), ("button", "Mute"), ("button", "Print"),
        ("button", "Export"), ("button", "Import"), ("button", "Upload"), ("button", "Archive"),
        ("button", "Previous"), ("button", "Toggle"), ("button", "Dismiss"), ("button", "Approve"),
        ("button", "Menu"), ("button", "Options"), ("button", "Actions"), ("button", "Sort"),
        ("link", "Home"), ("link", "Docs"), ("link", "Pricing"), ("link", "Blog"),
        ("link", "About"), ("link", "Contact"), ("link", "GitHub"), ("link", "Changelog"),
        ("link", "Privacy"), ("link", "Terms"), ("link", "Status"), ("link", "Support"),
        ("link", "Dashboard"), ("link", "Settings"), ("link", "Billing"), ("link", "API"),
    ]
    for idx_s, (r_s, txt_s) in enumerate(clean_short_ui * 22):
        out.append(make_row(r_s, txt_s, "ok", adj="Header navigation bar", enclosing="Header navigation bar", interactive=True, dup=1, site=f"shortui:{idx_s % len(clean_short_ui)}", bucket="clean-short-ui"))
        out.append(make_row(r_s, txt_s, "ok", adj="", enclosing="", interactive=True, dup=1, site=f"shortui-bare:{idx_s % len(clean_short_ui)}", bucket="clean-short-ui"))

    print(f"[cf-v7] Built {len(out)} counterfactual & hard-negative examples.", flush=True)
    return out


def load_eval_blocklist(eval_dir: Path) -> set[str]:
    blocked: set[str] = set()
    if not eval_dir.exists():
        return blocked
    for p in eval_dir.glob("*.jsonl"):
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            for k in ("accName", "primaryText"):
                v = norm(r.get(k))
                if len(v) >= 4:
                    blocked.add(v.lower())
    return blocked


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="/content/train_accname_v7.jsonl")
    parser.add_argument("--eval-dir", default="/content/eval_v4")
    parser.add_argument("--extra-rows", default="")
    parser.add_argument("--mind2web-shards", type=int, default=7)
    parser.add_argument("--websrc-pages", type=int, default=700)
    parser.add_argument("--websight-pages", type=int, default=1800)
    parser.add_argument("--max-real-clean", type=int, default=34000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    real_rows, heading_sections, img_contexts = mine_all_real_sources(
        args.mind2web_shards, args.websrc_pages, args.websight_pages,
    )
    cf_rows = build_hard_counterfactuals_v7(heading_sections, img_contexts, rng)

    extra_rows: list[dict[str, Any]] = []
    if args.extra_rows and Path(args.extra_rows).exists():
        extra_rows = [json.loads(l) for l in Path(args.extra_rows).read_text(encoding="utf-8").splitlines() if l.strip()]
        print(f"[v7] Loaded {len(extra_rows)} extra curated rows from {args.extra_rows}", flush=True)

    rng.shuffle(real_rows)
    real_kept = real_rows[: args.max_real_clean]

    blocklist = load_eval_blocklist(Path(args.eval_dir))
    combined = real_kept + cf_rows + extra_rows
    filtered: list[dict[str, Any]] = []
    leaked = 0
    for r in combined:
        if r["accName"].lower() in blocklist and r["bucket"] != "clean-short-ui":
            leaked += 1
            continue
        filtered.append(r)

    rng.shuffle(filtered)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for r in filtered:
            fh.write(json.dumps(r) + "\n")

    labels = Counter(r["label"] for r in filtered)
    buckets = Counter(r["bucket"] for r in filtered)
    print(f"[done-v7] Wrote {len(filtered)} rows to {out_path} (stripped {leaked} eval overlaps)", flush=True)
    print(f"[done-v7] Labels: {dict(labels)}", flush=True)
    print(f"[done-v7] Buckets: {dict(buckets)}", flush=True)


if __name__ == "__main__":
    main()
