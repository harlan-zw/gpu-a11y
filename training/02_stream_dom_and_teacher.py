"""Stage 2 (Colab A100/H100): Stream Mind2Web DOMs (--group site split) + Qwen3-32B mode=probs teacher."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

from bs4 import BeautifulSoup

CLASSES = [
    ("A", "ok"),
    ("B", "filename-or-code"),
    ("C", "generic-placeholder"),
    ("D", "ambiguous-in-context"),
    ("E", "redundant-with-context"),
    ("F", "visual-not-functional"),
    ("G", "ai-slop-verbose"),
]

SYSTEM_PROMPT = """You are a strict WCAG 2.2 accessibility auditor judging accessible name quality.
Classify the single DOM element into ONE letter:
A = ok (clear, purposeful, valid brand/product name, valid solo logo link, or valid download filename)
B = filename-or-code (raw filename like IMG_042.jpg, raw URL, camelCase/snake_case identifier)
C = generic-placeholder (placeholder like "image", "photo", "image of ...", "cliquez ici", "heading")
D = ambiguous-in-context (generic or duplicated link/button like "Learn more", "Edit" repeated across targets, or WCAG 2.5.3 visible label mismatch)
E = redundant-with-context (image alt duplicates or paraphrases adjacentVisibleTextNoSelf)
F = visual-not-functional (interactive button/link image describes icon pixels like "magnifying glass" instead of action/destination)
G = ai-slop-verbose (bloated AI-generated visual prompt dump instead of concise alt text)

Respond with ONE single uppercase letter (A, B, C, D, E, F, or G) and nothing else."""


def normalize_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip()


def extract_dom_tuples(html: str, site: str, max_per_page: int = 80) -> list[dict]:
    soup = BeautifulSoup(html, "lxml")
    raw_items: list[dict] = []

    for tag in soup.find_all(["img", "a", "button", "h1", "h2", "h3", "h4", "input"]):
        name_tag = tag.name.lower()
        if name_tag == "img":
            acc = normalize_ws(tag.get("alt") or tag.get("aria-label") or "")
            if not acc:
                continue  # Non-empty V1 CI scope; handle alt="" in separate geometry check.
            parent_inter = tag.find_parent(["a", "button"])
            parent = parent_inter or tag.parent
            parent_text = normalize_ws(parent.get_text(" ")) if parent else ""
            adj = normalize_ws(parent_text.replace(acc, "")) if acc in parent_text else parent_text
            url_hint = (parent_inter.get("href") if parent_inter else None) or tag.get("src") or ""
            raw_items.append({
                "site": site,
                "role": "img",
                "accName": acc,
                "context": {
                    "adjacentVisibleTextNoSelf": adj[:240],
                    "urlHint": str(url_hint)[:160],
                    "interactive": bool(parent_inter),
                    "duplicateCount": 1,
                    "isDownload": bool(parent_inter and parent_inter.has_attr("download")),
                },
            })
        elif name_tag in ("a", "button"):
            aria = normalize_ws(tag.get("aria-label") or "")
            visible = normalize_ws(tag.get_text(" "))
            acc = aria or visible
            if not acc:
                continue
            parent = tag.parent
            parent_text = normalize_ws(parent.get_text(" ")) if parent else ""
            adj = normalize_ws(parent_text.replace(visible, "", 1)) if visible else parent_text
            raw_items.append({
                "site": site,
                "role": "link" if name_tag == "a" else "button",
                "accName": acc[:240],
                "context": {
                    "adjacentVisibleTextNoSelf": adj[:240],
                    "urlHint": str(tag.get("href") or "")[:160],
                    "interactive": True,
                    "duplicateCount": 1,
                    "visibleLabel": visible if (aria and visible) else None,
                    "isDownload": tag.has_attr("download"),
                },
            })
        elif name_tag.startswith("h"):
            acc = normalize_ws(tag.get("aria-label") or tag.get_text(" "))
            if not acc:
                continue
            raw_items.append({
                "site": site,
                "role": "heading",
                "accName": acc[:240],
                "context": {
                    "adjacentVisibleTextNoSelf": "",
                    "urlHint": "",
                    "interactive": False,
                    "duplicateCount": 1,
                },
            })
        if len(raw_items) >= max_per_page:
            break

    # Compute duplicateCount across distinct targets on the same page.
    name_targets: dict[tuple[str, str], set[str]] = {}
    for item in raw_items:
        key = (item["role"], item["accName"].lower())
        target = item["context"]["urlHint"] or item["context"]["adjacentVisibleTextNoSelf"][:40]
        name_targets.setdefault(key, set()).add(target)
    for item in raw_items:
        key = (item["role"], item["accName"].lower())
        item["context"]["duplicateCount"] = max(1, len(name_targets[key]))

    return raw_items


def stream_mind2web(out_dir: Path, max_samples: int = 50_000, holdout_ratio: float = 0.25) -> tuple[Path, Path]:
    from datasets import load_dataset

    # Mind2Web is CC-BY-4.0 (verified in Stage 0).
    ds = load_dataset("osunlp/Mind2Web", split="train", streaming=True)
    seen_dedup: set[str] = set()
    train_rows: list[dict] = []
    holdout_rows: list[dict] = []

    for ex in ds:
        site = normalize_ws(str(ex.get("website") or ex.get("domain") or "unknown")).lower()
        actions = ex.get("actions") or []
        for act in actions[:2]:
            html = act.get("cleaned_html") or act.get("raw_html") or ""
            if not html:
                continue
            for item in extract_dom_tuples(html, site):
                sig = hashlib.md5(f"{site}|{item['role']}|{item['accName']}|{item['context']['urlHint']}".encode()).hexdigest()
                if sig in seen_dedup:
                    continue
                seen_dedup.add(sig)
                # Deterministic domain-grouped split (--group site).
                bucket = int(hashlib.md5(site.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
                if bucket < holdout_ratio:
                    holdout_rows.append(item)
                else:
                    train_rows.append(item)
        if len(train_rows) >= max_samples:
            break

    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "mind2web_train_pool.jsonl"
    holdout_path = out_dir / "mind2web_holdout_unlabeled.jsonl"
    for p, data in ((train_path, train_rows), (holdout_path, holdout_rows)):
        with p.open("w", encoding="utf-8") as f:
            for row in data:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Extracted {len(train_rows)} train rows and {len(holdout_rows)} domain-holdout rows.")
    return train_path, holdout_path


def label_with_vllm_probs(train_path: Path, out_path: Path, model_id: str, limit: int | None = None) -> None:
    import torch
    from vllm import LLM, SamplingParams

    with train_path.open("r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if limit:
        rows = rows[:limit]

    major_cc = torch.cuda.get_device_capability()[0] if torch.cuda.is_available() else 8
    dtype = "bfloat16" if major_cc >= 8 else "half"
    llm = LLM(model=model_id, dtype=dtype, gpu_memory_utilization=0.90, max_model_len=1024, enforce_eager=(major_cc < 8))
    tokenizer = llm.get_tokenizer()

    prompts: list[str] = []
    for r in rows:
        user_msg = json.dumps({
            "role": r["role"],
            "accName": r["accName"],
            "context": r["context"],
        }, ensure_ascii=False)
        # Critical for Qwen3: disable thinking mode so token 1 is strictly A..G.
        prompt = tokenizer.apply_chat_template(
            [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_msg}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        prompts.append(prompt)

    sampling = SamplingParams(max_tokens=1, temperature=0.0, logprobs=20)
    outputs = llm.generate(prompts, sampling)

    letters = [k for k, _ in CLASSES]
    labeled: list[dict] = []
    counts = Counter()

    for row, out in zip(rows, outputs):
        lp_dict = out.outputs[0].logprobs[0] if out.outputs and out.outputs[0].logprobs else {}
        scores: dict[str, float] = {}
        for tok_id, lp_obj in lp_dict.items():
            tok = lp_obj.decoded_token.strip().upper()
            if tok in letters and tok not in scores:
                scores[tok] = lp_obj.logprob
        max_lp = max(scores.values()) if scores else 0.0
        exps = {k: math.exp(scores[k] - max_lp) if k in scores else 1e-6 for k in letters}
        total = sum(exps.values())
        probs = {cls_name: round(exps[letter] / total, 5) for letter, cls_name in CLASSES}
        top_label = max(probs.items(), key=lambda kv: kv[1])[0]
        counts[top_label] += 1
        labeled.append({**row, "teacher_label": top_label, "teacher_probs": probs})

    with out_path.open("w", encoding="utf-8") as f:
        for item in labeled:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    # Save 200-sample stratified audit file for human agreement gate (>=85%).
    rng = random.Random(42)
    audit_sample = rng.sample(labeled, min(200, len(labeled)))
    audit_path = out_path.with_name("audit_200.jsonl")
    with audit_path.open("w", encoding="utf-8") as f:
        for item in audit_sample:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print("Teacher label distribution:", dict(counts))
    print(f"Wrote {len(labeled)} soft-prob rows to {out_path} and 200 audit rows to {audit_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("data/colab"))
    parser.add_argument("--max-samples", type=int, default=50_000)
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-32B")
    parser.add_argument("--skip-vllm", action="store_true")
    parser.add_argument("--vllm-limit", type=int, default=None)
    args = parser.parse_args()

    train_path, _ = stream_mind2web(args.out_dir, max_samples=args.max_samples)
    if not args.skip_vllm:
        label_with_vllm_probs(train_path, args.out_dir / "train_teacher_probs.jsonl", args.model, args.vllm_limit)


if __name__ == "__main__":
    main()
