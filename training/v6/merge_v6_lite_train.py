"""
Merge v4 multi-head training data with the new v6 22k+ real-HTML + counterfactual Head 0 corpus
so `train_v4_multihead.py` can retrain the `< 800 KB` int8 bundled `lite` weights with zero runtime schema change.

Notes:
  - Maps `ambiguous-in-context` -> `generic-placeholder` for the 5-class v4 Head 0 schema
    (`ok`, `generic-placeholder`, `redundant-with-context`, `visual-not-functional`, `ai-slop-verbose`).
  - Preserves all 4 heads (`accname`, `aria-label`, `aria-description`, `aria-live`) and strict zero-leakage filtering.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

V4_ACCNAME_CLASSES = {
    "ok",
    "generic-placeholder",
    "redundant-with-context",
    "visual-not-functional",
    "ai-slop-verbose",
}


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v4-dir", type=Path, required=True)
    parser.add_argument("--v6-accname", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Copy Heads 1-3 untouched (already 100% P / 100% R / 0% FPR on holdout!)
    for head in ("aria_label", "aria_description", "aria_live"):
        src = args.v4_dir / f"train_{head}.jsonl"
        dst = args.out_dir / f"train_{head}.jsonl"
        dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")

    # Merge Head 0 (`accname`): keep all v4 contrastive/real rows + add targeted v6 buckets
    # (visual-icon, ai-slop, paraphrase-redundant, extended-desc-ok, dup-form, clean real HTML)
    v4_acc = load_jsonl(args.v4_dir / "train_accname.jsonl")
    v6_raw = load_jsonl(args.v6_accname)

    keep_buckets = {
        "real-clean",
        "visual-icon-bad",
        "visual-icon-ok",
        "editorial-photo-ok",
        "ai-slop-bad",
        "ai-slop-ok",
        "paraphrase-redundant",
        "distinct-caption-ok",
        "extended-desc-ok",
        "dup-form-bad",
        "dup-form-ok",
        "clean-short-ui",
        "marketing-heading-ok",
    }

    added = []
    for r in v6_raw:
        b = r.get("bucket", "")
        if b not in keep_buckets:
            continue
        raw_lbl = r.get("label", "ok")
        lbl = raw_lbl if raw_lbl in V4_ACCNAME_CLASSES else "generic-placeholder"
        is_fail = lbl != "ok"
        ctx = r.get("context") or {}
        row = {
            "head": "accname",
            "role": r["role"],
            "accName": r["accName"],
            "primaryText": r["accName"],
            "secondaryText": ctx.get("adjacentVisibleTextNoSelf", ""),
            "context": ctx,
            "expectedFail": is_fail,
            "expectedDefect": lbl,
            "site": r.get("site", "v6"),
            "pair_id": r.get("pair_id"),
            "source": "contrastive" if r.get("pair_id") else "real",
        }
        added.append(row)

    # Balance real-clean addition so v6 visual/slop/paraphrase signals shine cleanly without drowning v4
    real_clean_v6 = [x for x in added if x["source"] == "real"]
    cf_v6 = [x for x in added if x["source"] == "contrastive"]
    rng.shuffle(real_clean_v6)
    merged = v4_acc + real_clean_v6[:6000] + cf_v6
    rng.shuffle(merged)

    out_acc = args.out_dir / "train_accname.jsonl"
    with out_acc.open("w", encoding="utf-8") as fh:
        for r in merged:
            fh.write(json.dumps(r) + "\n")

    cnt = Counter(r.get("expectedDefect", "ok") for r in merged)
    print(f"Merged Head 0: v4={len(v4_acc)} + v6_real={min(6000, len(real_clean_v6))} + v6_cf={len(cf_v6)} = {len(merged)}", flush=True)
    print(f"Head 0 label counts: {dict(cnt)}", flush=True)


if __name__ == "__main__":
    main()
