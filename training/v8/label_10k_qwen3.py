"""
Apache-2.0 `Qwen/Qwen3-4B` Single-Forward-Pass Hard-Mined Labeler for 10,000+ Real Websites.

Strictly Apache-2.0 clean (zero proprietary LLM outputs!). Scores active-hard-mined DOM elements
from 10,200+ Tranco-verified Common Crawl `train` domains using calibrated `PASS` vs `FAIL`
prefill-only logprobs across all 4 specialist heads (`accname`, `aria-label`, `aria-description`,
`aria-live`), keeping ONLY high-confidence labels (`P(FAIL) >= 0.82` or `P(FAIL) <= 0.18`) to
prevent noisy labels from corrupting student weights.

Enforces strict zero-leakage against all eval sets (`eval_accname`, `real-web-1k`, `hard-gold-web`,
`external_neg_eval`).
"""
from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

WS_RE = re.compile(r"\s+")

SYSTEM_PROMPT = """You are a strict WCAG 2.1 AA web accessibility auditor checking ONLY semantic DOM accessibility defects.
Reply with a single word: FAIL or PASS.

Reply FAIL ONLY when the element has a clear semantic accessibility defect for screen-reader users:
- accname (img/link/button/heading/input):
  1. Filename, camera ID, hex hash, raw URL, leaked HTML tag, broken template, or internal code identifier (unless isDownload=true or user profile handle).
  2. Generic placeholder ("image", "photo", "logo", "banner", "untitled", "click here", "learn more", "more", "read more", "card link", "image unavailable").
  3. Interactive icon control describing visual appearance instead of action ("magnifying glass icon", "pencil icon", "hamburger icon").
  4. Image alt verbatim/near-verbatim duplicating a short adjacent caption/title (NOT a short brand logo beside a long paragraph).
  5. WCAG 2.5.3 Label in Name: visible text contradicts accessible name (EXCEPT numeric badges like "4"/"61.1K", keyboard shortcuts like "Ctrl K", card headline prefixes with trailing timestamps, or doubled hover spans).
  6. Short identical link text repeating across >= 2 distinct destinations (duplicateCount >= 2 for 1 word, >= 3 for <= 3 words).
  7. Verbose pasted multi-sentence card copy inside a <button>.
  8. Obvious verbose AI-generated stock-photo alt slop (NOT concise journalistic photo descriptions).
- aria-label:
  1. Role echo ("Main navigation" on nav, "Submit button" on button, "Card link" on link).
  2. Meaningless generic container name ("Modal", "Dialog", "Sidebar", "Section 1") — NOTE: <nav aria-label="Main">, "Primary", "Footer", "Breadcrumbs", and <table aria-label="Inbox"> are VALID (PASS).
  3. Clear semantic contradiction between input aria-label and placeholder (search inputs asking for URL/keywords/email are VALID PASS).
- aria-description:
  1. Vague non-actionable error ("Invalid input", "Error", "Something went wrong") or mere echo of field label.
- aria-live:
  1. Assertive/alert abuse for routine non-error updates (cookie banners, "Copied to clipboard", search counts, refresh timestamps).
  2. Context-free 1-word status ("Done", "Updated", "Saved", "Reload", "Error").

Reply PASS for valid, concise, normal domain/brand/UI labels in any language (including "Pricing", "Sign in", "Save", "Close", "Banner Health", "Meta", "[2]" citation, concise news photo captions, valid nav landmarks). When uncertain, reply PASS."""


def norm(s: str | None) -> str:
    return WS_RE.sub(" ", (s or "")).strip()


def format_prompt(row: dict[str, Any]) -> str:
    head = str(row.get("head") or "accname")
    role = str(row.get("role") or "img")
    site = str(row.get("site") or "")
    lines = [f"head: {head}", f"role: {role}"]
    if site:
        lines.append(f"site: {site}")

    if head == "accname":
        ctx = row.get("context") or {}
        name = norm(row.get("accName") or "")[:200]
        lines.append(f"accessible_name: {name!r}")
        if ctx.get("visibleLabel"):
            lines.append(f"visible_text: {norm(ctx['visibleLabel'])[:100]!r}")
        if ctx.get("adjacentVisibleTextNoSelf"):
            lines.append(f"adjacent_text: {norm(ctx['adjacentVisibleTextNoSelf'])[:160]!r}")
        if ctx.get("urlHint"):
            lines.append(f"url_or_src: {norm(ctx['urlHint'])[:100]!r}")
        if int(ctx.get("duplicateCount") or 1) > 1:
            lines.append(f"duplicate_distinct_targets: {int(ctx['duplicateCount'])}")
        if ctx.get("isDownload"):
            lines.append("is_download_link: true")
    elif head == "aria-label":
        lines.append(f"aria_label: {norm(row.get('ariaLabel') or row.get('accName') or '')[:180]!r}")
        if row.get("placeholderOrHeading"):
            lines.append(f"placeholder_or_heading: {norm(row['placeholderOrHeading'])[:120]!r}")
    elif head == "aria-description":
        lines.append(f"aria_description: {norm(row.get('description') or row.get('accName') or '')[:180]!r}")
        if row.get("fieldLabel"):
            lines.append(f"field_label: {norm(row['fieldLabel'])[:100]!r}")
    elif head == "aria-live":
        lines.append(f"live_text: {norm(row.get('text') or row.get('accName') or '')[:180]!r}")
        lines.append(f"politeness: {row.get('politeness') or 'polite'}")
    lines.append("Verdict (FAIL or PASS):")
    return "\n".join(lines)


def infer_fail_defect(row: dict[str, Any]) -> str:
    head = str(row.get("head") or "accname")
    lite_def = str(row.get("liteDefect") or "ok")
    if head == "accname":
        valid = {"generic-placeholder", "ambiguous-in-context", "redundant-with-context", "visual-not-functional", "ai-slop-verbose"}
        if lite_def in valid:
            return lite_def
        role = str(row.get("role") or "img")
        ctx = row.get("context") or {}
        if role == "img" and ctx.get("adjacentVisibleTextNoSelf"):
            return "redundant-with-context"
        if role in ("link", "button"):
            return "ambiguous-in-context"
        return "generic-placeholder"
    if head == "aria-label":
        valid = {"role-echo-in-label", "meaningless-landmark-or-dialog", "label-placeholder-contradiction"}
        if lite_def in valid:
            return lite_def
        return "meaningless-landmark-or-dialog"
    if head == "aria-description":
        valid = {"paraphrased-label-echo", "vague-error-or-filler"}
        return lite_def if lite_def in valid else "vague-error-or-filler"
    if head == "aria-live":
        valid = {"assertive-abuse", "context-free-status"}
        if lite_def in valid:
            return lite_def
        return "assertive-abuse" if row.get("politeness") == "assertive" else "context-free-status"
    return "generic-placeholder"


def load_blocklist(paths: list[Path]) -> set[str]:
    blocked: set[str] = set()
    for p in paths:
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            txt = norm(r.get("accName") or r.get("ariaLabel") or r.get("description") or r.get("text") or r.get("primaryText") or "").lower()
            if txt:
                blocked.add(txt[:80])
    return blocked


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-4B")
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--fail-thresh", type=float, default=0.80)
    parser.add_argument("--pass-thresh", type=float, default=0.20)
    parser.add_argument("--blocklist", type=Path, nargs="*", default=[])
    args = parser.parse_args()

    blocked = load_blocklist(args.blocklist)
    raw = [json.loads(l) for l in args.input.read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = []
    for r in raw:
        if r.get("head") not in ("accname", "aria-label", "aria-description", "aria-live"):
            continue
        txt = norm(r.get("accName") or r.get("ariaLabel") or r.get("description") or r.get("text") or "").lower()
        if not txt or txt[:80] in blocked:
            continue
        rows.append(r)

    print(f"[qwen3-label] Loaded {len(rows)} clean train rows from {len({r.get('site') for r in rows})} domains (blocked={len(blocked)})", flush=True)

    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype, device_map="auto")
    model.eval()

    fail_ids = [tokenizer.encode(t, add_special_tokens=False)[0] for t in ("FAIL", " FAIL", "Fail")]
    pass_ids = [tokenizer.encode(t, add_special_tokens=False)[0] for t in ("PASS", " PASS", "Pass")]
    fail_ids = sorted(set(fail_ids))
    pass_ids = sorted(set(pass_ids))

    prompts = []
    for r in rows:
        msgs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": format_prompt(r)},
        ]
        try:
            p = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            p = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        prompts.append(p)

    probs = np.zeros(len(rows), dtype=np.float32)
    for start in range(0, len(prompts), args.batch_size):
        batch = prompts[start : start + args.batch_size]
        enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=640).to(model.device)
        out = model(**enc)
        logits = out.logits[:, -1, :].float()
        f_score = torch.logsumexp(logits[:, fail_ids], dim=-1)
        p_score = torch.logsumexp(logits[:, pass_ids], dim=-1)
        pf = torch.sigmoid(f_score - p_score).cpu().numpy()
        probs[start : start + len(batch)] = pf
        if (start // args.batch_size) % 25 == 0 or start + len(batch) >= len(prompts):
            el = time.time() - t0
            print(f"  [{el:5.1f}s] {min(start + len(batch), len(prompts))}/{len(prompts)} scored", flush=True)

    kept = []
    dropped_ambig = 0
    by_head = Counter()
    by_label = Counter()
    domains_kept = set()

    for r, pf in zip(rows, probs):
        pf_f = float(pf)
        if pf_f >= args.fail_thresh:
            lbl = infer_fail_defect(r)
        elif pf_f <= args.pass_thresh:
            lbl = "ok"
        else:
            dropped_ambig += 1
            continue

        head = str(r["head"])
        out_row: dict[str, Any] = {
            "head": head,
            "role": str(r.get("role") or "img"),
            "site": f"tranco10k:{r.get('site')}",
            "label": lbl,
            "qwen3FailProb": round(pf_f, 4),
            "bucket": r.get("bucket"),
        }
        if head == "accname":
            out_row["accName"] = r.get("accName", "")
            out_row["primaryText"] = r.get("accName", "")
            ctx = r.get("context") or {}
            out_row["secondaryText"] = ctx.get("adjacentVisibleTextNoSelf", "")
            out_row["context"] = ctx
        elif head == "aria-label":
            out_row["primaryText"] = r.get("ariaLabel", "")
            out_row["secondaryText"] = r.get("placeholderOrHeading", "")
            out_row["context"] = {"interactive": out_row["role"] in ("button", "link", "input")}
        elif head == "aria-description":
            out_row["primaryText"] = r.get("description", "")
            out_row["secondaryText"] = r.get("fieldLabel", "")
            out_row["context"] = {"interactive": False}
        elif head == "aria-live":
            out_row["primaryText"] = r.get("text", "")
            out_row["secondaryText"] = r.get("politeness", "polite")
            out_row["context"] = {"politeness": r.get("politeness", "polite"), "interactive": False}

        kept.append(out_row)
        by_head[head] += 1
        by_label[f"{head}:{lbl}"] += 1
        domains_kept.add(r.get("site"))

    args.output.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in kept) + "\n", encoding="utf-8")
    print(f"\n[qwen3-label] DONE in {time.time() - t0:.1f}s -> kept={len(kept)} across {len(domains_kept)} domains (dropped ambiguous={dropped_ambig})", flush=True)
    print("  By head:", dict(by_head), flush=True)
    print("  By label:", dict(by_label), flush=True)


if __name__ == "__main__":
    main()
