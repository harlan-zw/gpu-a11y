"""
Audit 30,000+ strictly held-out real-world web elements with:
  1. Actual `gpu-a11y` v6-lite + Layer 1 rules (all 5 checks, loaded from `v6_lite_preds.jsonl`)
  2. Actual `v6-deep` ONNX (`BAAI/bge-small-en-v1.5`, MatMul-only q8) over ALL `accname` elements
  3. Independent frontier disagreement judge (`Qwen/Qwen2.5-14B-Instruct`, Apache-2.0, 4-bit NF4 on L4)
     on a stratified sample of:
       - Precision audit: up to 800 FLAGGED elements across all 5 checks -> true open-web Precision & top FP rules!
       - Recall/miss audit: 1,400 PASSED elements (borderline neural scores + uniform random across all 5 checks) -> true open-web Recall & missed bugs!

Outputs:
  - `/content/audit_30k_summary.json` (compact stats + top FP/FN patterns for review)
  - `/content/qwen_audit_30k.jsonl` (every Qwen judgment, usable for error analysis only — NEVER trained on!)
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


def serialize_accname(row: dict[str, Any]) -> str:
    """Exact mirror of `serializeAccNameForDeep` in `src/deep.ts`."""
    role = str(row.get("role") or "img").lower()
    ctx = row.get("context") or {}
    interactive = ctx.get("interactive", role in ("link", "button", "input"))
    acc = " ".join(str(row.get("accName") or "").split())
    parts = [
        f"[ROLE] {role}",
        f"[INTERACTIVE] {'1' if interactive else '0'}",
        f"[NAME] {acc}",
    ]
    if ctx.get("visibleLabel"):
        parts.append(f"[VISIBLE] {' '.join(str(ctx['visibleLabel']).split())}")
    if ctx.get("tableHeaders"):
        parts.append(f"[TBL] {' '.join(str(ctx['tableHeaders']).split())}")
    if ctx.get("fieldsetLegend"):
        parts.append(f"[LEGEND] {' '.join(str(ctx['fieldsetLegend']).split())}")
    ctx_text = " ".join(str(ctx.get("enclosingText") or ctx.get("adjacentVisibleTextNoSelf") or "").split())
    if ctx_text:
        parts.append(f"[CTX] {ctx_text[:220]}")
    if ctx.get("urlHint"):
        parts.append(f"[URL] {' '.join(str(ctx['urlHint']).split())[:120]}")
    if ctx.get("duplicateCount", 1) and int(ctx.get("duplicateCount", 1)) > 1:
        parts.append(f"[DUP] {int(ctx['duplicateCount'])}")
    if ctx.get("isDownload"):
        parts.append("[DOWNLOAD] 1")
    if ctx.get("lang"):
        parts.append(f"[LANG] {' '.join(str(ctx['lang']).split())}")
    return " ".join(parts)


def score_deep_onnx(
    rows: list[dict[str, Any]],
    model_dir: Path,
    batch_size: int = 64,
    threshold: float = 0.85,
) -> dict[int, float]:
    acc_indices = [i for i, r in enumerate(rows) if r["head"] == "accname"]
    if not acc_indices:
        return {}
    tok = AutoTokenizer.from_pretrained(str(model_dir))
    onnx_path = model_dir / "onnx" / "model_quantized.onnx"
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    sess = ort.InferenceSession(str(onnx_path), providers=providers)
    print(f"[deep30k] Loaded {onnx_path} with providers={sess.get_providers()}, scoring {len(acc_indices)} accname rows...", flush=True)

    texts = [(i, serialize_accname(rows[i])) for i in acc_indices]
    # Length-sort for minimal padding overhead
    texts.sort(key=lambda x: len(x[1]))

    scores: dict[int, float] = {}
    t0 = time.perf_counter()
    input_names = {inp.name for inp in sess.get_inputs()}
    for start in range(0, len(texts), batch_size):
        chunk = texts[start : start + batch_size]
        enc = tok(
            [t for _, t in chunk],
            padding=True,
            truncation=True,
            max_length=192,
            return_tensors="np",
        )
        feeds = {k: v.astype(np.int64) for k, v in enc.items() if k in input_names}
        logits = sess.run(None, feeds)[0]
        # 6-class head where index 0 is `ok`, so P(fail) = 1 - P(ok)
        ex = np.exp(logits - logits.max(axis=-1, keepdims=True))
        probs = 1.0 - (ex[:, 0] / ex.sum(axis=-1))
        for (idx, _), p in zip(chunk, probs):
            scores[idx] = float(p)
        if (start // batch_size) % 100 == 0 and start > 0:
            elapsed = time.perf_counter() - t0
            print(f"[deep30k] {start}/{len(texts)} ({elapsed:.1f}s)", flush=True)

    elapsed = time.perf_counter() - t0
    flagged = sum(1 for p in scores.values() if p >= threshold)
    print(f"[deep30k] Done {len(scores)} rows in {elapsed:.1f}s ({1000*elapsed/max(1,len(scores)):.2f} ms/el), flagged@{threshold}={flagged} ({100*flagged/max(1,len(scores)):.2f}%)", flush=True)
    return scores


SYSTEM_PROMPT = """You are a strict WCAG 2.2 Level AA accessibility auditor.
Classify ONE extracted web element as FAIL (a genuine WCAG 2.2 AA accessibility defect that harms screen-reader or voice-control users) or PASS (acceptable or merely stylistic).

Rules — be conservative and avoid false positives:
1. For `accname` (links, buttons, images, headings, inputs):
   - FAIL only for real defects: generic/vague link/button names without disambiguating context ("click here", "read more", "learn more", "submit" on ambiguous cards, bare filenames like `IMG_1234.jpg`, placeholder words like `image`/`photo`/`logo`/`icon`/`banner`/`graphic`, redundant "image of ..." alt, alt duplicating adjacent caption verbatim, WCAG 2.5.3 Label in Name mismatch where aria-label omits visible label text, input label contradicting field purpose, placeholder/generic headings like "Section 1" or "Hello world").
   - PASS normal short UI buttons ("Save", "Close", "Next", "Cancel", "Search", "Sign in", "Menu", "OK", "Back", "Copy", "Share", "Edit", "Delete" when context/table row identifies target), brand logos ("Acme", "GitHub"), concise nav links ("Home", "Pricing", "Docs", "Blog", "About", "Contact"), and descriptive alt text.
   - Note: Without seeing the image pixels, do NOT fail an image just because you cannot verify pixels; judge whether the alt text itself is semantically valid vs generic/filename/placeholder/redundant.
2. For `aria-label`:
   - FAIL if it leaks raw code/template syntax (`{{x}}`, `btn_submit`), duplicates the role word unhelpfully ("button", "navigation" alone when generic, "click here"), contradicts visible text, or is empty/meaningless.
   - PASS concise landmark/widget labels ("Main navigation", "Primary", "Search", "Close dialog", "Site header", "Pagination", "Breadcrumb").
3. For `aria-description` (`aria-describedby` / `aria-errormessage`):
   - FAIL if it merely repeats the field label verbatim, gives a useless vague error ("Invalid", "Error", "Required" with no hint), or dumps filler boilerplate.
   - PASS helpful format hints, constraints, or specific error instructions.
4. For `aria-live` (`alert` / `status`):
   - FAIL if `assertive`/`alert` is abused for routine non-urgent status/progress/loading/saved notices, or contains empty/code-like noise.
   - PASS genuine urgent errors/warnings on `assertive`, and polite status/toasts/counts on `polite`.
5. For `page-title` (WCAG 2.4.2):
   - FAIL if generic/boilerplate ("Untitled", "Home", "Index", "Document", "React App", "Vite App", "Hello world", raw filename/URL, or template `{{title}}`).
   - PASS any page title that identifies the site or page topic.

Reply ONLY with compact JSON on one line:
{"verdict":"PASS"|"FAIL","category":"<short_slug>","reason":"<max 15 words>"}"""


def format_element_prompt(row: dict[str, Any]) -> str:
    h = row["head"]
    if h == "accname":
        c = row.get("context") or {}
        return (
            f"Check: accname (WCAG 1.1.1 / 2.4.4 / 2.4.6 / 2.5.3)\n"
            f"Role: {row.get('role')}\n"
            f"Accessible Name: {row.get('accName')!r}\n"
            f"Visible Label: {c.get('visibleLabel', '')!r}\n"
            f"Fieldset Legend: {c.get('fieldsetLegend', '')!r}\n"
            f"Adjacent Text: {str(c.get('adjacentVisibleTextNoSelf', ''))[:160]!r}\n"
            f"Table Headers: {str(c.get('tableHeaders', ''))[:100]!r}\n"
            f"URL/Name Hint: {str(c.get('urlHint', ''))[:100]!r}"
        )
    if h == "aria-label":
        return (
            f"Check: aria-label\n"
            f"Role: {row.get('role')}\n"
            f"aria-label: {row.get('ariaLabel')!r}\n"
            f"Placeholder/Heading: {row.get('placeholderOrHeading', '')!r}"
        )
    if h == "aria-description":
        return (
            f"Check: aria-description\n"
            f"Field Label: {row.get('fieldLabel')!r}\n"
            f"Description: {row.get('description')!r}"
        )
    if h == "aria-live":
        return (
            f"Check: aria-live\n"
            f"Politeness: {row.get('politeness')} (role={row.get('role')})\n"
            f"Announcement text: {row.get('text')!r}"
        )
    return f"Check: page-title (WCAG 2.4.2)\n<title>: {row.get('accName')!r}\nSite: {row.get('site')!r}"


JSON_RE = re.compile(r"\{[^{}]*\}")


def parse_qwen_json(text: str) -> dict[str, str]:
    m = JSON_RE.search(text)
    if m:
        try:
            obj = json.loads(m.group(0))
            v = str(obj.get("verdict", "")).upper().strip()
            if v in ("PASS", "FAIL"):
                return {
                    "verdict": v,
                    "category": str(obj.get("category", "other"))[:40],
                    "reason": str(obj.get("reason", ""))[:120],
                }
        except Exception:
            pass
    up = text.upper()
    if '"FAIL"' in up or "VERDICT: FAIL" in up or up.strip().startswith("FAIL"):
        return {"verdict": "FAIL", "category": "parsed_fallback", "reason": text.strip()[:100]}
    return {"verdict": "PASS", "category": "parsed_fallback", "reason": text.strip()[:100]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("/content/eval_real_web_30k.jsonl"))
    parser.add_argument("--lite-preds", type=Path, default=Path("/content/v6_lite_preds.jsonl"))
    parser.add_argument("--deep-model", type=Path, default=Path("/content/v6_deep"))
    parser.add_argument("--qwen-model", type=str, default="Qwen/Qwen2.5-14B-Instruct")
    parser.add_argument("--out-jsonl", type=Path, default=Path("/content/qwen_audit_30k.jsonl"))
    parser.add_argument("--out-summary", type=Path, default=Path("/content/audit_30k_summary.json"))
    parser.add_argument("--max-flagged", type=int, default=750)
    parser.add_argument("--max-passed", type=int, default=1250)
    parser.add_argument("--qwen-batch", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    rows = [json.loads(l) for l in args.data.read_text(encoding="utf-8").splitlines() if l.strip()]
    lite_list = [json.loads(l) for l in args.lite_preds.read_text(encoding="utf-8").splitlines() if l.strip()]
    lite_by_idx = {r["idx"]: r for r in lite_list}
    print(f"[audit30k] Loaded {len(rows)} real-web elements, {len(lite_by_idx)} lite preds", flush=True)

    deep_scores = score_deep_onnx(rows, args.deep_model, batch_size=64, threshold=0.85)

    # Full-corpus flag rates BEFORE Qwen sampling
    head_totals = Counter()
    lite_flags = Counter()
    lite_rules = Counter()
    deep_flags = Counter()
    agree_both = 0
    lite_only = 0
    deep_only = 0

    flagged_pool: dict[str, list[int]] = defaultdict(list)
    borderline_pool: list[int] = []
    passed_pool: dict[str, list[int]] = defaultdict(list)

    for i, r in enumerate(rows):
        h = r["head"]
        head_totals[h] += 1
        lp = lite_by_idx.get(i, {"flag": False, "confidence": 0.0, "ruleId": None, "source": "none"})
        l_flag = bool(lp["flag"])
        d_prob = deep_scores.get(i, 0.0)
        d_flag = (h == "accname") and (
            (l_flag and lp.get("source") == "rule") or (d_prob >= 0.85)
        )

        if l_flag:
            lite_flags[h] += 1
            lite_rules[f"{h}:{lp.get('ruleId') or lp.get('source')}"] += 1
        if h == "accname" and d_flag:
            deep_flags[h] += 1
        if h == "accname":
            if l_flag and d_flag:
                agree_both += 1
            elif l_flag and not d_flag:
                lite_only += 1
            elif d_flag and not l_flag:
                deep_only += 1

        if l_flag or d_flag:
            flagged_pool[h].append(i)
        else:
            if h == "accname" and 0.15 <= d_prob < 0.85:
                borderline_pool.append(i)
            passed_pool[h].append(i)

    # Build stratified Qwen evaluation sample
    sample_specs: list[tuple[int, str]] = []  # (idx, stratum)
    selected: set[int] = set()

    # 1. Stratified flagged sample (Precision audit)
    per_head_flag_cap = {
        "accname": 400,
        "aria-label": 140,
        "aria-description": 80,
        "aria-live": 80,
        "page-title": 50,
    }
    for h, cap in per_head_flag_cap.items():
        pool = list(flagged_pool[h])
        rng.shuffle(pool)
        # Prioritize rule diversity inside flagged pool
        by_rule: dict[str, list[int]] = defaultdict(list)
        for idx in pool:
            lp = lite_by_idx.get(idx, {})
            key = str(lp.get("ruleId") or ("deep_only" if deep_scores.get(idx, 0.0) >= 0.85 else "neural"))
            by_rule[key].append(idx)
        chosen: list[int] = []
        # Round-robin across rules so every firing rule gets audited
        while len(chosen) < cap and by_rule:
            for k in list(by_rule.keys()):
                if not by_rule[k]:
                    del by_rule[k]
                    continue
                chosen.append(by_rule[k].pop())
                if len(chosen) >= cap:
                    break
        for idx in chosen:
            if idx not in selected:
                selected.add(idx)
                sample_specs.append((idx, f"flagged:{h}"))

    # 2. Borderline deep-score passed sample (high-value miss hunting!)
    rng.shuffle(borderline_pool)
    for idx in borderline_pool[:450]:
        if idx not in selected:
            selected.add(idx)
            sample_specs.append((idx, "borderline:accname"))

    # 3. Uniform random passed sample across all 5 checks (Recall audit)
    per_head_pass_cap = {
        "accname": 450,
        "aria-label": 140,
        "aria-description": 80,
        "aria-live": 80,
        "page-title": 50,
    }
    for h, cap in per_head_pass_cap.items():
        pool = [idx for idx in passed_pool[h] if idx not in selected]
        rng.shuffle(pool)
        for idx in pool[:cap]:
            selected.add(idx)
            sample_specs.append((idx, f"passed:{h}"))

    print(f"[audit30k] Sampled {len(sample_specs)} elements for Qwen judge ({Counter(s for _, s in sample_specs)})", flush=True)

    # Load Qwen2.5-14B-Instruct in 4-bit NF4 on L4
    print(f"[audit30k] Loading frontier judge {args.qwen_model} (4-bit NF4 on L4)...", flush=True)
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    qtok = AutoTokenizer.from_pretrained(args.qwen_model, padding_side="left")
    if qtok.pad_token_id is None:
        qtok.pad_token_id = qtok.eos_token_id
    qmodel = AutoModelForCausalLM.from_pretrained(
        args.qwen_model,
        quantization_config=bnb,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )
    qmodel.eval()
    print(f"[audit30k] Loaded {args.qwen_model} cleanly. Starting batched judging...", flush=True)

    # Sort prompts by length for maximal L4 batch throughput
    prompts_with_meta: list[tuple[int, str, str]] = []
    for idx, stratum in sample_specs:
        msgs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": format_element_prompt(rows[idx])},
        ]
        prompt = qtok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        prompts_with_meta.append((idx, stratum, prompt))
    prompts_with_meta.sort(key=lambda x: len(x[2]))

    judged: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    for start in range(0, len(prompts_with_meta), args.qwen_batch):
        chunk = prompts_with_meta[start : start + args.qwen_batch]
        enc = qtok(
            [p for _, _, p in chunk],
            padding=True,
            truncation=True,
            max_length=768,
            return_tensors="pt",
        ).to(qmodel.device)
        prompt_len = enc["input_ids"].shape[1]
        with torch.no_grad():
            out_ids = qmodel.generate(
                **enc,
                max_new_tokens=56,
                do_sample=False,
                pad_token_id=qtok.pad_token_id,
            )
        gen_texts = qtok.batch_decode(out_ids[:, prompt_len:], skip_special_tokens=True)
        for (idx, stratum, _), gtxt in zip(chunk, gen_texts):
            verdict = parse_qwen_json(gtxt)
            lp = lite_by_idx.get(idx, {})
            d_prob = deep_scores.get(idx, 0.0)
            r = rows[idx]
            judged.append({
                "idx": idx,
                "stratum": stratum,
                "head": r["head"],
                "source": r["source"],
                "site": r["site"],
                "role": r.get("role"),
                "text": r.get("accName") or r.get("ariaLabel") or r.get("description") or r.get("text"),
                "context": r.get("context") or {
                    k: r.get(k) for k in ("placeholderOrHeading", "fieldLabel", "politeness") if r.get(k)
                },
                "liteFlag": bool(lp.get("flag")),
                "liteRule": lp.get("ruleId"),
                "liteSource": lp.get("source"),
                "liteConf": lp.get("confidence", 0.0),
                "deepProb": round(d_prob, 4),
                "deepFlag": (r["head"] == "accname") and (
                    (bool(lp.get("flag")) and lp.get("source") == "rule") or (d_prob >= 0.85)
                ),
                "qwenVerdict": verdict["verdict"],
                "qwenCategory": verdict["category"],
                "qwenReason": verdict["reason"],
            })
        done = start + len(chunk)
        if done % 200 == 0 or done == len(prompts_with_meta):
            el = time.perf_counter() - t0
            rate = done / max(0.1, el)
            print(f"[audit30k] Qwen judged {done}/{len(prompts_with_meta)} ({el:.1f}s, {rate:.1f} el/s)", flush=True)

    args.out_jsonl.write_text("\n".join(json.dumps(x) for x in judged) + "\n", encoding="utf-8")

    # Compute rich breakdown by check, rule, FP patterns, and FN patterns
    by_stratum = {}
    for s in sorted({x["stratum"] for x in judged}):
        sub = [x for x in judged if x["stratum"] == s]
        q_fail = sum(1 for x in sub if x["qwenVerdict"] == "FAIL")
        by_stratum[s] = {
            "n": len(sub),
            "qwenFail": q_fail,
            "qwenFailPct": round(100.0 * q_fail / max(1, len(sub)), 2),
        }

    # Per-rule precision on flagged items
    rule_stats: dict[str, dict[str, int]] = defaultdict(lambda: {"tp": 0, "fp": 0})
    top_fps: dict[str, list[dict[str, Any]]] = defaultdict(list)
    top_fns: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for x in judged:
        is_q_fail = x["qwenVerdict"] == "FAIL"
        if x["liteFlag"]:
            rk = f"lite:{x['head']}:{x['liteRule'] or x['liteSource']}"
            rule_stats[rk]["tp" if is_q_fail else "fp"] += 1
            if not is_q_fail and len(top_fps[rk]) < 12:
                top_fps[rk].append({
                    "role": x["role"], "text": x["text"], "qwenReason": x["qwenReason"],
                    "site": x["site"], "ctx": str(x["context"])[:140],
                })
        if x["head"] == "accname" and x["deepFlag"]:
            rk = f"deep:accname:{x['liteRule'] if (x['liteFlag'] and x['liteSource'] == 'rule') else 'deep_neural'}"
            rule_stats[rk]["tp" if is_q_fail else "fp"] += 1
            if not is_q_fail and len(top_fps[rk]) < 12:
                top_fps[rk].append({
                    "role": x["role"], "text": x["text"], "deepProb": x["deepProb"],
                    "qwenReason": x["qwenReason"], "site": x["site"], "ctx": str(x["context"])[:140],
                })
        if is_q_fail and not x["liteFlag"] and not x["deepFlag"]:
            cat = f"{x['head']}:{x['qwenCategory']}"
            if len(top_fns[cat]) < 10:
                top_fns[cat].append({
                    "role": x["role"], "text": x["text"], "deepProb": x["deepProb"],
                    "qwenReason": x["qwenReason"], "site": x["site"], "ctx": str(x["context"])[:140],
                })

    rule_precision = {
        k: {
            "tp": v["tp"],
            "fp": v["fp"],
            "n": v["tp"] + v["fp"],
            "precisionPct": round(100.0 * v["tp"] / max(1, v["tp"] + v["fp"]), 1),
        }
        for k, v in sorted(rule_stats.items(), key=lambda kv: -(kv[1]["tp"] + kv[1]["fp"]))
    }

    fn_category_counts = Counter(
        f"{x['head']}:{x['qwenCategory']}"
        for x in judged
        if x["qwenVerdict"] == "FAIL" and not x["liteFlag"] and not x["deepFlag"]
    )

    summary = {
        "corpusTotal": len(rows),
        "headTotals": dict(head_totals),
        "liteFlagsTotal": dict(lite_flags),
        "liteFlagRatePct": {h: round(100.0 * lite_flags[h] / max(1, n), 2) for h, n in head_totals.items()},
        "deepAccNameFlagged": deep_flags["accname"],
        "deepAccNameFlagRatePct": round(100.0 * deep_flags["accname"] / max(1, head_totals["accname"]), 2),
        "accNameAgreement": {"both": agree_both, "liteOnly": lite_only, "deepOnly": deep_only},
        "topLiteRuleCounts": dict(lite_rules.most_common(30)),
        "qwenModel": args.qwen_model,
        "qwenJudgedTotal": len(judged),
        "byStratum": by_stratum,
        "rulePrecision": rule_precision,
        "fnCategoryCounts": dict(fn_category_counts.most_common(30)),
        "sampleFPs": dict(top_fps),
        "sampleFNs": dict(top_fns),
    }
    args.out_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[audit30k] DONE! Summary written to {args.out_summary}", flush=True)
    print(json.dumps({
        "corpusTotal": summary["corpusTotal"],
        "liteFlagRatePct": summary["liteFlagRatePct"],
        "deepAccNameFlagRatePct": summary["deepAccNameFlagRatePct"],
        "byStratum": summary["byStratum"],
        "rulePrecision": rule_precision,
        "topMissedCategories": dict(fn_category_counts.most_common(15)),
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
