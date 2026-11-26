"""
Fast, zero-S3-auth, zero-Arrow-crash real-HTML corpus miner for Tier-2 training.

Sources (100% commercially clean: CC-BY-4.0 / MIT / Apache-2.0):
  1. `osunlp/Mind2Web` (`data/train/train_*.json` via `hf_hub_download` -> full `raw_html` pages, ~30k+ els/shard)
  2. `berkeley-hci/Reduced-A11y-CUA` (`web_logs/web_tab*.html` via `hf_hub_download` -> 857 unmodified real HTML tabs)
  3. `X-LANCE/WebSRC_v1.0` (`WebSRC_v1.0_test.zip` `.html` files -> table/KV-heavy real web snapshots)
  4. Shallow-cloned MIT/Apache OSS UI libraries (`IBMa/equal-access`, `Siteimprove/alfa`, `nuxt/ui`, `govuk-frontend`, `uswds`)

Outputs a clean JSONL of real HTML documents (`{"source", "site", "html"}`) ready for `extractAllFromHtml`
or Chrome CDP extraction with authentic `[CTX]`, `<th>`, `href`, and `lang`.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download


def mine_mind2web(shards: int) -> list[dict[str, str]]:
    docs: list[dict[str, str]] = []
    seen_sites: dict[str, int] = {}
    for idx in range(shards):
        rel = f"data/train/train_{idx}.json"
        print(f"Downloading Mind2Web {rel}...", flush=True)
        path = hf_hub_download("osunlp/Mind2Web", rel, repo_type="dataset")
        tasks = json.loads(Path(path).read_text(encoding="utf-8"))
        for task in tasks:
            site = str(task.get("website") or task.get("domain") or "mind2web")
            if seen_sites.get(site, 0) >= 8:
                continue
            actions = task.get("actions") or []
            if not actions:
                continue
            raw_html = actions[0].get("raw_html") or actions[0].get("cleaned_html") or ""
            if len(raw_html) < 200:
                continue
            seen_sites[site] = seen_sites.get(site, 0) + 1
            docs.append({
                "source": "mind2web",
                "site": f"m2w:{site}",
                "html": raw_html.replace("aria_label=", "aria-label="),
            })
    print(f"Mined {len(docs)} Mind2Web full HTML pages across {len(seen_sites)} sites.", flush=True)
    return docs


def mine_reduced_a11y_cua(max_tabs: int) -> list[dict[str, str]]:
    print("Listing raw .html tabs in berkeley-hci/Reduced-A11y-CUA...", flush=True)
    files = [
        f for f in HfApi().list_repo_files("berkeley-hci/Reduced-A11y-CUA", repo_type="dataset")
        if f.endswith(".html")
    ][:max_tabs]

    def fetch_one(rel: str) -> dict[str, str] | None:
        try:
            p = hf_hub_download("berkeley-hci/Reduced-A11y-CUA", rel, repo_type="dataset")
            html = Path(p).read_text(encoding="utf-8", errors="ignore")
            if len(html) < 200:
                return None
            return {"source": "reduced-a11y-cua", "site": f"cua:{Path(rel).parent.name}", "html": html}
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=16) as pool:
        docs = [d for d in pool.map(fetch_one, files) if d is not None]
    print(f"Mined {len(docs)} unmodified Reduced-A11y-CUA HTML tabs.", flush=True)
    return docs


def mine_websrc(max_pages: int) -> list[dict[str, str]]:
    print("Downloading X-LANCE/WebSRC_v1.0 test zip...", flush=True)
    zp = hf_hub_download("X-LANCE/WebSRC_v1.0", "WebSRC_v1.0_test.zip", repo_type="dataset")
    docs: list[dict[str, str]] = []
    with zipfile.ZipFile(zp) as zf:
        for name in zf.namelist():
            if not name.endswith(".html"):
                continue
            html = zf.read(name).decode("utf-8", errors="ignore")
            if len(html) < 200:
                continue
            site = Path(name).parts[1] if len(Path(name).parts) > 1 else "websrc"
            docs.append({"source": "websrc", "site": f"websrc:{site}", "html": html})
            if len(docs) >= max_pages:
                break
    print(f"Mined {len(docs)} WebSRC table/KV HTML pages.", flush=True)
    return docs


def mine_oss_repos(oss_dir: Path) -> list[dict[str, str]]:
    repos = [
        "IBMa/equal-access",
        "alphagov/govuk-frontend",
        "uswds/uswds",
        "nuxt/ui",
        "Siteimprove/alfa",
    ]
    oss_dir.mkdir(parents=True, exist_ok=True)
    procs = []
    for repo in repos:
        dest = oss_dir / repo.split("/")[-1]
        if not dest.exists():
            procs.append(subprocess.Popen(["git", "clone", "--depth", "1", "--quiet", f"https://github.com/{repo}.git", str(dest)]))
    for proc in procs:
        proc.wait()

    docs: list[dict[str, str]] = []
    for repo in repos:
        name = repo.split("/")[-1]
        root = oss_dir / name
        for path in root.rglob("*.html"):
            if "node_modules" in path.parts:
                continue
            html = path.read_text(encoding="utf-8", errors="ignore")
            if len(html) >= 80:
                docs.append({"source": f"oss:{name}", "site": f"oss:{name}", "html": html})
    print(f"Mined {len(docs)} MIT/Apache OSS HTML fixtures.", flush=True)
    return docs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/v5/real_html_corpus.jsonl")
    parser.add_argument("--mind2web-shards", type=int, default=2)
    parser.add_argument("--cua-tabs", type=int, default=250)
    parser.add_argument("--websrc-pages", type=int, default=500)
    parser.add_argument("--oss-dir", default="/tmp/gpu_a11y_oss")
    args = parser.parse_args()

    docs: list[dict[str, str]] = []
    docs.extend(mine_mind2web(args.mind2web_shards))
    docs.extend(mine_reduced_a11y_cua(args.cua_tabs))
    docs.extend(mine_websrc(args.websrc_pages))
    docs.extend(mine_oss_repos(Path(args.oss_dir)))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for d in docs:
            fh.write(json.dumps(d) + "\n")
    print(f"Wrote {len(docs)} real HTML documents to {out_path}", flush=True)


if __name__ == "__main__":
    main()
