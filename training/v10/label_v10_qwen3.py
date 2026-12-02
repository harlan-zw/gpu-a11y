"""
Apache-2.0 `Qwen/Qwen3` 2-Stage Single-Forward-Pass Calibrated Multi-Class Teacher for `gpu-a11y v10`.

Strictly Apache-2.0 clean (zero proprietary LLM outputs!).
Stage 1: Single prefill pass (`enable_thinking=False`, `logits_to_keep=1`) computing calibrated binary
`P(FAIL)` vs `P(PASS)` using concise per-head WCAG 2.1 AA rubrics (no conservative collapse bias).
Stage 2: ONLY on high-confidence FAIL rows, a single prefill pass over defect-class letters (`1..K-1`)
extracts exact conditional defect probabilities `P(c | FAIL)`, reconstructing calibrated K-class
`teacher_probs = [1 - P(FAIL), P(FAIL) * P(c_1|FAIL), ...]`.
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

HEAD_CLASSES: dict[str, list[str]] = {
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

BINARY_PROMPTS: dict[str, str] = {
    "accname": """Audit this HTML element's accessible name for WCAG 2.1 AA semantic defects. Reply ONE word: FAIL or PASS.
FAIL if:
- Raw filename, camera ID, hex hash, raw URL, leaked HTML/template, or internal UI code ID (e.g. "IMG_1234.jpg", "ChevronRightIcon", "hero_banner_v2", "discord_19x18_fit.webp").
- Generic placeholder ("image", "photo", "logo", "banner", "untitled", "placeholder", "image unavailable").
- Generic link/button text ("click here", "learn more", "read more", "more") with NO scoped_link_purpose or card/sentence context.
- Uncontextualized repeated short button/link across distinct targets (NOT standard modal/form buttons like "Close", "Submit", "Search", "Buy Now", "Quick View", "Copy", "Save").
- Visible label contradicts accessible name (WCAG 2.5.3; ignore numeric badges, shortcuts, doubled hover text, single symbols).
- Image alt verbatim duplicates short adjacent caption, describes icon appearance instead of function ("magnifying glass icon", "Twitter icon"), or is verbose AI stock-photo fluff.
PASS for clear UI labels, brands ("X", "Meta"), descriptive links mentioning a file ("Download annual report.pdf", "Translate .PDF"), docs API symbols ("useQuery"), standard buttons ("Close", "Close (esc)", "Submit", "Search"), and links with scoped_link_purpose.""",

    "aria-label": """Audit this HTML element's `aria-label` for WCAG 2.1 AA defects. Reply ONE word: FAIL or PASS.
FAIL if:
- Role echo: label repeats the element's OWN ARIA role ("Main navigation" on nav, "Submit button" on button, "Play button" on a, "Read more link" on a).
- Meaningless container name ("Modal", "Dialog", "Sidebar", "Section 1", "Container", "module container", "Wrapper").
- Input aria-label contradicts its placeholder (e.g. label="Email", placeholder="Phone number").
PASS for helpful labels including `<nav aria-label="Top Menu"|"Footer Menu"|"Social Links Menu"|"Primary"|"Breadcrumbs">`, `<search aria-label="Site search"|"Search form">`, `<banner aria-label="Site header">`, `<main aria-label="Main content">`, `<dialog aria-label="Site navigation">`, `<region aria-label="Article">`.""",

    "aria-description": """Audit this form field's `aria-describedby` / `aria-errormessage` text. Reply ONE word: FAIL or PASS.
FAIL if:
- Mere echo/paraphrase of field_label with no instructions (e.g. label="Email", description="Enter your email here").
- Vague non-actionable error ("Invalid input", "Error", "Something went wrong", "Please fix this").
PASS for helpful format hints, constraints, or actionable validation errors.""",

    "aria-live": """Audit this `aria-live` / `role="alert"` / `role="status"` announcement. Reply ONE word: FAIL or PASS.
FAIL if:
- `politeness="assertive"` misused for routine non-error updates, success confirmations, promo/cookie notices, or counts ("Success! Email sent", "Copied to clipboard", "Thank you", "24 results").
- Terse 1-word or bare-number status with no subject ("Done", "Saved", "Updated", "Error", "Loading", "42").
PASS for genuine assertive error/validation/outage/expiry alerts ("Something went wrong. Please try again later.", "Please enter a valid email address.", "Product is not available in your region") and informative multi-word polite status updates.""",
}

DEFECT_PROMPTS: dict[str, str] = {
    "accname": """Classify this accessible-name accessibility defect. Reply ONE uppercase letter (A-F):
A = filename-or-code (raw filename, camera ID, hex hash, URL, leaked HTML, code identifier)
B = generic-placeholder (placeholder like "image", "photo", "logo", "untitled", "null")
C = ambiguous-in-context (vague "click here"/"read more", repeated short link/button without context, visible-label mismatch)
D = redundant-with-context (image alt duplicates adjacent visible caption)
E = visual-not-functional (interactive icon describes visual shape instead of action, e.g. "magnifying glass icon")
F = ai-slop-verbose (verbose AI-generated stock-photo fluff)""",

    "aria-label": """Classify this aria-label defect. Reply ONE uppercase letter (A-C):
A = role-echo-in-label (repeats element's own ARIA role)
B = meaningless-landmark-or-dialog (generic container name like "Modal", "Section 1", "module container")
C = label-placeholder-contradiction (input aria-label contradicts its placeholder)""",

    "aria-description": """Classify this aria-description defect. Reply ONE uppercase letter (A-B):
A = paraphrased-label-echo (merely restates the field label)
B = vague-error-or-filler (vague non-actionable error like "Invalid input" or "Error")""",

    "aria-live": """Classify this aria-live defect. Reply ONE uppercase letter (A-B):
A = assertive-abuse (assertive/alert misused for non-error routine/success/promo update)
B = context-free-status (terse 1-word or bare-number status with no subject context)""",
}


def norm(s: str | None) -> str:
    return WS_RE.sub(" ", (s or "")).strip()


def format_prompt(row: dict[str, Any]) -> str:
    head = str(row.get("head") or "accname")
    role = str(row.get("role") or "img")
    site = str(row.get("site") or "")
    lines = [f"role: {role}"]
    if site:
        lines.append(f"site: {site}")
    if head == "accname":
        ctx = row.get("context") or {}
        lines.append(f"name: {norm(row.get('accName') or row.get('primaryText'))[:180]!r}")
        if ctx.get("visibleLabel"):
            lines.append(f"visible_text: {norm(ctx['visibleLabel'])[:90]!r}")
        if ctx.get("adjacentVisibleTextNoSelf"):
            lines.append(f"adjacent_text: {norm(ctx['adjacentVisibleTextNoSelf'])[:140]!r}")
        if ctx.get("tableHeaders"):
            lines.append(f"table_headers: {norm(ctx['tableHeaders'])[:90]!r}")
        if ctx.get("fieldsetLegend"):
            lines.append(f"fieldset_legend: {norm(ctx['fieldsetLegend'])[:90]!r}")
        if isinstance(ctx.get("linkPurpose"), dict):
            lp = ctx["linkPurpose"]
            lines.append(f"scoped_link_purpose: {lp.get('kind')}={norm(lp.get('text'))[:100]!r}")
        if ctx.get("urlHint"):
            lines.append(f"url: {norm(ctx['urlHint'])[:100]!r}")
        if int(ctx.get("duplicateCount") or 1) > 1:
            lines.append(f"dup_count: {int(ctx['duplicateCount'])}")
        if ctx.get("isDownload"):
            lines.append("is_download: true")
    elif head == "aria-label":
        lines.append(f"aria_label: {norm(row.get('ariaLabel') or row.get('primaryText'))[:160]!r}")
        ph = row.get("placeholderOrHeading") or row.get("secondaryText")
        if ph:
            lines.append(f"placeholder_or_heading: {norm(ph)[:100]!r}")
    elif head == "aria-description":
        lines.append(f"description: {norm(row.get('description') or row.get('primaryText'))[:180]!r}")
        fl = row.get("fieldLabel") or row.get("secondaryText")
        if fl:
            lines.append(f"field_label: {norm(fl)[:100]!r}")
    elif head == "aria-live":
        lines.append(f"live_text: {norm(row.get('text') or row.get('primaryText'))[:180]!r}")
        pol = row.get("politeness") or (row.get("context") or {}).get("politeness") or "polite"
        lines.append(f"politeness: {pol}")
    return "\n".join(lines)


def token_id_single(tok: Any, text: str) -> int:
    enc = tok.encode(text, add_special_tokens=False)
    assert len(enc) == 1, f"Token {text!r} encoded to {enc}"
    return enc[0]


@torch.no_grad()
def score_binary(model: Any, tok: Any, rows: list[dict[str, Any]], batch_size: int = 8) -> list[float]:
    pass_id = token_id_single(tok, "PASS")
    fail_id = token_id_single(tok, "FAIL")
    by_head: dict[str, list[int]] = {}
    for idx, r in enumerate(rows):
        h = str(r.get("head") or "accname")
        if h in HEAD_CLASSES:
            by_head.setdefault(h, []).append(idx)

    p_fail = [0.0] * len(rows)
    t0 = time.time()
    done = 0

    for head, indices in by_head.items():
        sys_p = BINARY_PROMPTS[head]
        prompts = []
        for idx in indices:
            msgs = [{"role": "system", "content": sys_p}, {"role": "user", "content": format_prompt(rows[idx]) + "\nVerdict:"}]
            txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            prompts.append((idx, txt))
        prompts.sort(key=lambda x: len(x[1]))

        for start in range(0, len(prompts), batch_size):
            chunk = prompts[start : start + batch_size]
            enc = tok([c[1] for c in chunk], return_tensors="pt", padding=True, truncation=True, max_length=512).to(model.device)
            out = model(**enc, use_cache=False, logits_to_keep=1)
            lg = out.logits[:, -1, [pass_id, fail_id]].float()
            pr = torch.softmax(lg, dim=-1)[:, 1].cpu().numpy()
            for (idx, _), pf in zip(chunk, pr):
                p_fail[idx] = float(pf)
            done += len(chunk)
            if done % 2000 < batch_size or done == len(rows):
                dt = time.time() - t0
                print(f"  [stage1-bin] {done}/{len(rows)} ({done/max(dt,1e-6):.1f} rows/s, {dt:.0f}s)", flush=True)
        torch.cuda.empty_cache()

    return p_fail


@torch.no_grad()
def score_defect_class(model: Any, tok: Any, rows: list[dict[str, Any]], fail_indices: list[int], batch_size: int = 8) -> dict[int, list[float]]:
    by_head: dict[str, list[int]] = {}
    for idx in fail_indices:
        h = str(rows[idx].get("head") or "accname")
        if h in HEAD_CLASSES:
            by_head.setdefault(h, []).append(idx)

    cond_probs: dict[int, list[float]] = {}
    t0 = time.time()
    done = 0
    total = sum(len(v) for v in by_head.values())

    for head, indices in by_head.items():
        n_def = len(HEAD_CLASSES[head]) - 1
        letter_ids = [token_id_single(tok, chr(ord("A") + i)) for i in range(n_def)]
        sys_p = DEFECT_PROMPTS[head]
        prompts = []
        for idx in indices:
            msgs = [{"role": "system", "content": sys_p}, {"role": "user", "content": format_prompt(rows[idx]) + "\nDefect letter:"}]
            txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            prompts.append((idx, txt))
        prompts.sort(key=lambda x: len(x[1]))

        for start in range(0, len(prompts), batch_size):
            chunk = prompts[start : start + batch_size]
            enc = tok([c[1] for c in chunk], return_tensors="pt", padding=True, truncation=True, max_length=512).to(model.device)
            out = model(**enc, use_cache=False, logits_to_keep=1)
            lg = out.logits[:, -1, letter_ids].float()
            pr = torch.softmax(lg, dim=-1).cpu().numpy()
            for (idx, _), p in zip(chunk, pr):
                cond_probs[idx] = [float(x) for x in p]
            done += len(chunk)
            if done % 1000 < batch_size or done == total:
                dt = time.time() - t0
                print(f"  [stage2-cls] {done}/{total} ({done/max(dt,1e-6):.1f} rows/s, {dt:.0f}s)", flush=True)
        torch.cuda.empty_cache()

    return cond_probs


def run_benchmark(model: Any, tok: Any, eval_files: list[Path], batch_size: int) -> None:
    for path in eval_files:
        raw = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
        # Focus on English Latin rows (since v10-dev is English Latin)
        rows = [r for r in raw if str(r.get("head") or "accname") in HEAD_CLASSES]
        p_fail = score_binary(model, tok, rows, batch_size=batch_size)
        for thr in (0.15, 0.25, 0.35, 0.50, 0.65, 0.80):
            tp = fp = fn = tn = 0
            for r, pf in zip(rows, p_fail):
                gold = bool(r.get("judgeFail") if "judgeFail" in r else r.get("expectedFail"))
                pred = pf >= thr
                if pred and gold:
                    tp += 1
                elif pred and not gold:
                    fp += 1
                elif not pred and gold:
                    fn += 1
                else:
                    tn += 1
            prec = tp / max(1, tp + fp)
            rec = tp / max(1, tp + fn)
            f1 = 2 * prec * rec / max(1e-9, prec + rec)
            fpr = fp / max(1, fp + tn)
            print(f"[bench {path.name}] thr={thr:.2f} P={prec*100:.1f}% R={rec*100:.1f}% F1={f1*100:.1f}% FPR={fpr*100:.2f}% (TP={tp} FP={fp} FN={fn} TN={tn})", flush=True)
        # Also report dead-zone purity: P(FAIL)<=0.15 (clean ok purity) vs P(FAIL)>=0.75 (clean fail purity)
        low_ok = [not bool(r.get("expectedFail")) for r, pf in zip(rows, p_fail) if pf <= 0.15]
        hi_fail = [bool(r.get("expectedFail")) for r, pf in zip(rows, p_fail) if pf >= 0.75]
        print(f"  [dead-zone {path.name}] ok_purity(<=0.15)={np.mean(low_ok)*100:.1f}% (n={len(low_ok)}) | fail_purity(>=0.75)={np.mean(hi_fail)*100 if hi_fail else 0:.1f}% (n={len(hi_fail)})", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--input", type=Path)
    ap.add_argument("--output", type=Path)
    ap.add_argument("--benchmark-eval", type=Path, nargs="*", default=[])
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--ok-max-fail", type=float, default=0.18)
    ap.add_argument("--fail-min-prob", type=float, default=0.75)
    ap.add_argument("--class-min-cond", type=float, default=0.50)
    args = ap.parse_args()

    print(f"[qwen3] Loading {args.model} (Apache-2.0) in bf16...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()

    if args.benchmark_eval:
        run_benchmark(model, tok, args.benchmark_eval, args.batch_size)

    if not args.input or not args.output:
        return

    rows = [json.loads(l) for l in args.input.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"[qwen3] Stage 1 binary scoring {len(rows)} v10-dev rows...", flush=True)
    p_fail = score_binary(model, tok, rows, batch_size=args.batch_size)

    fail_indices = [i for i, pf in enumerate(p_fail) if pf >= args.fail_min_prob]
    print(f"[qwen3] Stage 2 defect-class scoring {len(fail_indices)} high-confidence FAIL rows...", flush=True)
    cond_map = score_defect_class(model, tok, rows, fail_indices, batch_size=args.batch_size)

    kept: list[dict[str, Any]] = []
    dropped = 0
    counts: Counter[tuple[str, str]] = Counter()

    for idx, (r, pf) in enumerate(zip(rows, p_fail)):
        head = str(r.get("head") or "accname")
        if head not in HEAD_CLASSES:
            dropped += 1
            continue
        classes = HEAD_CLASSES[head]
        k = len(classes)

        if pf <= args.ok_max_fail:
            label = "ok"
            rem = pf / max(1, k - 1)
            probs = [round(1.0 - pf, 5)] + [round(rem, 5)] * (k - 1)
        elif pf >= args.fail_min_prob and idx in cond_map:
            cond = cond_map[idx]
            # Polite aria-live cannot be assertive-abuse (index 0 of cond -> class 1)
            if head == "aria-live" and str(r.get("politeness") or "polite").lower() != "assertive":
                cond = [0.0, 1.0]
            best_c = int(np.argmax(cond))
            if cond[best_c] < args.class_min_cond:
                dropped += 1
                continue
            label = classes[1 + best_c]
            probs = [round(1.0 - pf, 5)] + [round(pf * c, 5) for c in cond]
        else:
            dropped += 1
            continue

        out_row = dict(r)
        out_row["label"] = label
        out_row["teacher_probs"] = probs
        out_row["teacher_fail_prob"] = round(pf, 5)
        out_row["teacher_model"] = args.model
        kept.append(out_row)
        counts[(head, label)] += 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"[qwen3] Kept {len(kept)}/{len(rows)} rows (dropped {dropped} uncertain):", flush=True)
    for (h, l), c in sorted(counts.items()):
        print(f"  {h:18s} {l:32s} {c:6d}", flush=True)


if __name__ == "__main__":
    main()
