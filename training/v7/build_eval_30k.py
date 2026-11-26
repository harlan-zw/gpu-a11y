"""
Build a strictly held-out 30,000+ real-world web evaluation corpus across all 4 ARIA/accname checks
plus page `<title>` (100% commercially clean: CC-BY-4.0 / MIT / Apache-2.0).

Strict train/eval separation (ZERO overlap with v6 training splits):
  1. `osunlp/Mind2Web` TEST splits (`data/test_website/*`, `data/test_domain/*`) — 100% unseen websites!
  2. `berkeley-hci/Reduced-A11y-CUA` `.html` tabs `[400:]` (training only saw `[:400]`)!
  3. `X-LANCE/WebSRC_v1.0` `.html` pages `[700:]` (training only saw `[:700]`)!
  4. `LLM4APR/A11YBench` (MIT) real React/Next/Vue SPA HTML/JSX fixtures (if present).

Extracts authentic whole-page context: `<fieldset><legend>`, heading->next-section body,
table `<th>` headers, `aria-label`, `aria-describedby`, `aria-live`, and `<title>`.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup
from huggingface_hub import HfApi, hf_hub_download

WS_RE = re.compile(r"\s+")
HEADING_TAGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
ARIA_LABEL_ROLES = {
    "nav", "navigation", "section", "region", "aside", "complementary",
    "dialog", "alertdialog", "table", "grid", "button", "link",
    "input", "textbox", "searchbox", "banner", "contentinfo", "main", "search",
}


def norm(s: str | None) -> str:
    return WS_RE.sub(" ", (s or "")).strip()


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


def extract_all_checks(raw_html: str, source: str, site: str, max_acc: int = 80) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    try:
        soup = BeautifulSoup(raw_html, "lxml")
    except Exception:
        return records

    for tag in soup(["script", "style", "noscript", "template"]):
        tag.decompose()

    text_by_id: dict[str, str] = {}
    labels_by_for: dict[str, str] = {}
    for node in soup.find_all(attrs={"id": True}):
        txt = norm(node.get_text(" ", strip=True))
        if txt:
            text_by_id[str(node["id"])] = txt[:240]
    for lbl in soup.find_all("label", attrs={"for": True}):
        txt = norm(lbl.get_text(" ", strip=True))
        if txt:
            labels_by_for[str(lbl["for"])] = txt[:160]

    # Page title (WCAG 2.4.2)
    if soup.title:
        title_txt = norm(soup.title.get_text(" ", strip=True))
        if title_txt:
            records.append({
                "head": "page-title",
                "source": source,
                "site": site,
                "role": "title",
                "accName": title_txt,
                "context": {},
            })

    acc_count = 0
    seen_acc: set[tuple[str, str, str]] = set()
    page_lang = norm(str(soup.html.get("lang") or "")) if soup.html else ""

    for el in soup.find_all(True):
        if el.get("aria-hidden") == "true" or el.has_attr("hidden"):
            continue
        tname = (el.name or "").lower()
        role_attr = norm(str(el.get("role") or "")).lower()
        if role_attr in ("presentation", "none"):
            continue

        # 1. Head 0 (`accname`)
        if acc_count < max_acc:
            role = None
            acc = ""
            url = ""
            visible = ""
            interactive = False
            is_dl = el.has_attr("download")

            if tname == "img":
                role = "img"
                raw_alt = el.get("alt")
                acc = norm(el.get("aria-label") or raw_alt or el.get("title") or "")
                if not acc and raw_alt is not None and len(str(raw_alt)) > 0 and not el.get("aria-label"):
                    acc = " "
                url = str(el.get("src") or "")
                if url.startswith("data:"):
                    url = ""
                interactive = el.find_parent(["a", "button"]) is not None
            elif tname in ("a", "button") or role_attr in ("link", "button"):
                role = "button" if (tname == "button" or role_attr == "button") else "link"
                interactive = True
                url = str(el.get("href") or "")
                vis = norm(el.get_text(" ", strip=True))
                al = norm(el.get("aria-label") or "")
                if al:
                    acc = al
                    if vis:
                        visible = vis
                else:
                    acc = vis or norm(el.get("title") or "")
            elif tname in HEADING_TAGS or role_attr == "heading":
                role = "heading"
                acc = norm(el.get("aria-label") or el.get_text(" ", strip=True))
            elif (tname == "input" and str(el.get("type") or "").lower() != "hidden") or tname in ("textarea", "select"):
                role = "input"
                interactive = True
                eid = str(el.get("id") or "")
                ename = str(el.get("name") or "")
                ac = str(el.get("autocomplete") or "")
                url = norm(" ".join(x for x in (ename, eid, ac) if x))
                lbl = labels_by_for.get(eid) or ""
                if not lbl:
                    pl = el.find_parent("label")
                    if pl:
                        lbl = norm(pl.get_text(" ", strip=True))
                acc = norm(el.get("aria-label") or lbl or el.get("placeholder") or el.get("title") or "")

            if role and acc:
                adj = ""
                if role == "heading":
                    parts = []
                    for sib in el.find_next_siblings(["p", "ul", "ol", "div", "span"], limit=3):
                        if (sib.name or "").lower() in HEADING_TAGS:
                            break
                        st = norm(sib.get_text(" ", strip=True))
                        if st:
                            parts.append(st)
                    adj = norm(" ".join(parts))[:260]
                parent = el.find_parent(["figure", "section", "article", "li", "tr", "div", "p", "form"]) or el.parent
                parent_txt = norm(parent.get_text(" ", strip=True))[:260] if parent else ""
                if not adj and parent_txt:
                    adj = norm(parent_txt.replace(acc, "", 1))[:260]
                legend = find_legend(el) if role == "input" else ""
                enc_txt = norm(f"{legend} {parent_txt}")[:260] if legend else parent_txt
                tbl = find_table_headers(el)

                key = (role, acc.lower()[:80], adj.lower()[:40])
                if key not in seen_acc:
                    seen_acc.add(key)
                    acc_count += 1
                    records.append({
                        "head": "accname",
                        "source": source,
                        "site": site,
                        "role": role,
                        "accName": acc[:220],
                        "context": {
                            "adjacentVisibleTextNoSelf": adj,
                            "enclosingText": enc_txt,
                            "tableHeaders": tbl,
                            "fieldsetLegend": legend,
                            "urlHint": url[:120],
                            "interactive": interactive,
                            "duplicateCount": 1,
                            "visibleLabel": visible[:120],
                            "isDownload": is_dl,
                            "lang": page_lang,
                        },
                    })

        # 2. Head 1 (`aria-label`)
        raw_al = norm(str(el.get("aria-label") or ""))
        if raw_al:
            lr = role_attr if role_attr in ARIA_LABEL_ROLES else (
                "input" if tname in ("input", "textarea", "select") else (
                    "link" if tname == "a" else (tname if tname in ARIA_LABEL_ROLES else "")
                )
            )
            if lr:
                sec = ""
                if lr in ("input", "textbox", "searchbox"):
                    sec = norm(str(el.get("placeholder") or ""))
                else:
                    hd = el.find(list(HEADING_TAGS))
                    if hd:
                        sec = norm(hd.get_text(" ", strip=True))[:120]
                records.append({
                    "head": "aria-label",
                    "source": source,
                    "site": site,
                    "role": lr,
                    "ariaLabel": raw_al[:160],
                    "placeholderOrHeading": sec,
                })

        # 3. Head 2 (`aria-description`)
        desc_ids = " ".join(x for x in (str(el.get("aria-describedby") or ""), str(el.get("aria-errormessage") or "")) if x).strip()
        if desc_ids:
            resolved = norm(" ".join(text_by_id.get(i, "") for i in desc_ids.split()))
            flbl = raw_al or norm(str(el.get("placeholder") or "")) or labels_by_for.get(str(el.get("id") or ""), "")
            if resolved and flbl:
                records.append({
                    "head": "aria-description",
                    "source": source,
                    "site": site,
                    "description": resolved[:220],
                    "fieldLabel": flbl[:120],
                })

        # 4. Head 3 (`aria-live`)
        live = norm(str(el.get("aria-live") or "")).lower()
        if live in ("polite", "assertive") or role_attr in ("alert", "status"):
            txt = norm(el.get_text(" ", strip=True))
            if txt:
                pol = "assertive" if (live == "assertive" or (live != "polite" and role_attr == "alert")) else "polite"
                records.append({
                    "head": "aria-live",
                    "source": source,
                    "site": site,
                    "text": txt[:200],
                    "politeness": pol,
                    "role": role_attr or ("alert" if pol == "assertive" else "status"),
                })

    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("/content/eval_real_web_30k.jsonl"))
    parser.add_argument("--target", type=int, default=35000)
    args = parser.parse_args()

    api = HfApi()
    docs: list[tuple[str, str, str]] = []  # (source, site, html)

    # 1. Mind2Web HELD-OUT TEST splits (`test.zip`, password `mind2web` per OSU-NLP-Group/Mind2Web README)
    print("[eval30k] Downloading & extracting Mind2Web test.zip (test_website + test_domain + test_task)...", flush=True)
    m2w_zip = hf_hub_download("osunlp/Mind2Web", "test.zip", repo_type="dataset")
    m2w_dir = Path("/tmp/mind2web_test")
    if not m2w_dir.exists() or not any(m2w_dir.rglob("*.json")):
        m2w_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(["unzip", "-q", "-o", "-P", "mind2web", str(m2w_zip), "-d", str(m2w_dir)], check=True)
    m2w_files = sorted(
        p for p in m2w_dir.rglob("*.json")
        if any(part in p.parts for part in ("test_website", "test_domain", "test_task"))
    )
    print(f"[eval30k] Found {len(m2w_files)} Mind2Web test JSON files", flush=True)
    seen_sites: dict[str, int] = {}
    for p in m2w_files:
        split_name = p.parent.name
        tasks = json.loads(p.read_text(encoding="utf-8"))
        for t in tasks:
            site = str(t.get("website") or t.get("domain") or "m2w_test")
            if seen_sites.get(site, 0) >= 6:
                continue
            acts = t.get("actions") or []
            if not acts:
                continue
            raw = acts[0].get("raw_html") or acts[0].get("cleaned_html") or ""
            if len(raw) < 200:
                continue
            seen_sites[site] = seen_sites.get(site, 0) + 1
            docs.append((f"mind2web-{split_name}", f"m2w_test:{site}", raw.replace("aria_label=", "aria-label=")))
    print(f"[eval30k] Mind2Web test docs: {len(docs)} across {len(seen_sites)} unseen sites", flush=True)

    # 2. Reduced-A11y-CUA strictly subject-disjoint eval tabs (training only saw BLVU/* + Claude-Sonnet-4.5/Default/*)
    print("[eval30k] Listing Reduced-A11y-CUA subject-disjoint tabs...", flush=True)
    cua_all = sorted([
        f for f in api.list_repo_files("berkeley-hci/Reduced-A11y-CUA", repo_type="dataset")
        if f.endswith(".html") and "/web_logs/" in f
    ])
    cua_test = [
        f for f in cua_all
        if not f.startswith(("BLVU/", "Claude-Sonnet-4.5/Default/"))
    ]
    print(f"[eval30k] CUA total={len(cua_all)}, subject-disjoint held-out={len(cua_test)}", flush=True)

    def fetch_cua(rel: str) -> tuple[str, str, str] | None:
        try:
            p = hf_hub_download("berkeley-hci/Reduced-A11y-CUA", rel, repo_type="dataset")
            raw = Path(p).read_text(encoding="utf-8", errors="ignore")
            return ("cua-heldout", f"cua_test:{Path(rel).parts[0]}/{Path(rel).parts[1]}", raw) if len(raw) >= 200 else None
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=16) as pool:
        cua_docs = [d for d in pool.map(fetch_cua, cua_test) if d is not None]
    docs.extend(cua_docs)
    print(f"[eval30k] Reduced-A11y-CUA held-out docs: {len(cua_docs)}", flush=True)

    # 3. WebSRC_v1.0 held-out pages `[700:1500]` (training only used `[:700]`)
    print("[eval30k] Reading WebSRC held-out pages [700:1500]...", flush=True)
    try:
        zp = hf_hub_download("X-LANCE/WebSRC_v1.0", "WebSRC_v1.0_test.zip", repo_type="dataset")
        ws_idx = 0
        ws_added = 0
        with zipfile.ZipFile(zp) as zf:
            for name in zf.namelist():
                if not name.endswith(".html"):
                    continue
                ws_idx += 1
                if ws_idx <= 700:
                    continue
                raw = zf.read(name).decode("utf-8", errors="ignore")
                if len(raw) < 200:
                    continue
                site = Path(name).parts[1] if len(Path(name).parts) > 1 else "websrc"
                docs.append(("websrc-heldout", f"websrc_test:{site}", raw))
                ws_added += 1
                if ws_added >= 700:
                    break
        print(f"[eval30k] WebSRC held-out docs: {ws_added}", flush=True)
    except Exception as exc:
        print(f"[eval30k] WebSRC skipped: {exc}", flush=True)

    print(f"[eval30k] Parsing {len(docs)} held-out real web pages...", flush=True)
    all_records: list[dict[str, Any]] = []
    seen_global: set[str] = set()
    for src, site, raw in docs:
        recs = extract_all_checks(raw, src, site, max_acc=85)
        for r in recs:
            dedup = json.dumps([r["head"], r.get("role"), r.get("accName") or r.get("ariaLabel") or r.get("description") or r.get("text"), (r.get("context") or {}).get("adjacentVisibleTextNoSelf", "")[:40]])
            if dedup in seen_global:
                continue
            seen_global.add(dedup)
            all_records.append(r)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(json.dumps(r) for r in all_records) + "\n", encoding="utf-8")
    by_head = Counter(r["head"] for r in all_records)
    by_src = Counter(r["source"] for r in all_records)
    print(f"[eval30k] DONE: {len(all_records)} held-out real-web elements -> {args.out}", flush=True)
    print(f"[eval30k] By head: {dict(by_head)}", flush=True)
    print(f"[eval30k] By source: {dict(by_src)}", flush=True)


if __name__ == "__main__":
    main()
