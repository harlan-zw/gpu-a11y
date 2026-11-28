# Model card: m2v-colbert-film-int8-v9 (`v9.0-lite`)

## Overview

`gpu-a11y` pairs high-precision deterministic DOM rules with a 4-head int8 neural classifier sharing one static-embedding backbone distilled from `BAAI/bge-small-en-v1.5` (`MIT`).

- Format: `m2v-colbert-film-int8-v9`
- Backbone: `bge-small-en-v1.5-m2v-v9-arbiter` (Model2Vec PCA-96d)
- Weights SHA-256: `b65c6fc704a9fa4f0d4e184029073ee036cd587466016a578090d4207266e2f8`
- Payload size: `1,645.9 KB` raw, `1,433.9 KB` gzipped (`weights/gpu_a11y_v8_int8.bin` + `weights/meta_v8.json`)
- Int8 parity: `1.24e-6` max logit diff against PyTorch int8-dequantized fixtures (`weights/parity_v8.json`)
- Calibration: `ECE(15)=0.0775` (`eval_accname`), `0.0269` (`Hard-Gold-Web`), `0.0369` (`Tranco-10k Gold`), `Recall@1%FPR=80.77%`
- Speed: `4.73 ms` p50 (`5.70 ms` p95) per 50 elements on CPU (`0.09 to 0.12 ms/el` hybrid, `0.28 ms/el` model-only); `0.23 ms/el` live Chrome WebGPU (`200/200` exact parity, `maxConfDiff=0`, AMD RDNA-4)

## Architecture

1. **Shared embeddings:** `12,000 x 96d` Latin word table initialized from `BAAI/bge-small-en-v1.5` via Model2Vec + `2,048 x 24d` UTF-16 FNV-1a character n-gram hash table, both row-wise int8 quantized under STE QAT.
2. **Pair and late interaction:** mean-pooled pair interaction (`[v1, v2, v1 * v2, |v1 - v2|, cos(v1, v2)]`), ColBERT token MaxSim between accessible name, context, and URL slug tokens, plus character n-gram pooling.
3. **2-block FiLM Pre-RMSNorm Residual SiLU trunk (`192d`):** conditioned multiplicatively on 40 deterministic DOM and ARIA features (the 32 `v8` features plus 8 arbiter signals covering code-id shapes, HTML-entity-decoded label-in-name alignment, generic interactive wording, duplicate counts, AI-slop openers, filename/hash patterns, generic form/heading labels, and symbol/HTML leaks). Reuses the existing `V4_FILM_RESMLP_WGSL` WebGPU shader unchanged.
4. **4 bottleneck heads (`192 -> 64 SiLU -> K`)** with NLL-calibrated per-head temperatures and thresholds fit strictly on the domain-disjoint internal validation split:
   - `accname` (`T=1.85`, `fail=0.65`, `review=0.53`, 7 classes): `ok`, `filename-or-code`, `generic-placeholder`, `ambiguous-in-context`, `redundant-with-context`, `visual-not-functional`, `ai-slop-verbose`
   - `aria-label` (`T=0.60`, `fail=0.72`, `review=0.60`, 4 classes): `ok`, `role-echo-in-label`, `meaningless-landmark-or-dialog`, `label-placeholder-contradiction`
   - `aria-description` (`T=0.60`, `fail=0.72`, `review=0.60`, 3 classes): `ok`, `paraphrased-label-echo`, `vague-error-or-filler`
   - `aria-live` (`T=0.65`, `fail=0.72`, `review=0.60`, 3 classes): `ok`, `assertive-abuse`, `context-free-status`
5. **Language scope (English-first):** deterministic DOM rules and 16-language `<html lang>` prose detection run on all scripts. Non-Latin strings bypass the English neural `accname` head to prevent out-of-distribution false positives. Native multilingual neural weights are planned for a future update.

## Training data and licensing

Training data and model weights use only MIT, Apache-2.0, CC-BY-4.0, and CC0-1.0 sources:

- **10,035 Tranco Top-1M websites** sampled from Common Crawl `CC-MAIN-2026-47` (`1,353,921` elements; deterministic SHA-256 50/50 domain split with 0% domain overlap against the 10,081 held-out eval sites). English training rows combine deterministic rule hits with local Apache-2.0 `qwen3.5:9b` soft-rule labels (`code-id` and `ai-slop` boundary disambiguation).
- `osunlp/Mind2Web` (`CC-BY-4.0`) for real-world DOM controls, landmarks, dialogs, and `aria-label` pairs.
- `berkeley-hci/Reduced-A11y-CUA` (`CC-BY-4.0`) for unmodified HTML snapshots with `aria-describedby` and `aria-live`.
- `Mozilla/alt-text-validation` (`CC0-1.0`, disjoint clean photo split).
- Counterfactual minimal-edit margin pairs grounded in GOV.UK Design System (`MIT`), USWDS (`CC0-1.0`), and W3C ACT patterns.

All non-commercial (`CC-BY-NC-*`), copyleft (`GPL`, `MPL-2.0`), and proprietary-LLM-labeled datasets are excluded from training and weights. Any eval-file primary text is stripped by a strict zero-leakage blocklist (`3,693` strings) before training.

## Evaluation methodology and judge reliability

- **Zero circularity:** `eval/hard-gold-web.jsonl` (`N=1,089`, 23 live Chrome CDP sites + held-out corpora) and `eval/tranco-10k-gold.jsonl` (`N=1,200`, 1,111 unseen Tranco domains) were graded blind without seeing `gpu-a11y` predictions.
- **Cross-vendor multi-judge validation:** A stratified 200-row English sample across `Hard-Gold-Web` and `Tranco-10k Gold` was re-graded blind by an independent Codex judge (`missing=0`), yielding **`89.5%` agreement (`179 / 200`) and Cohen's $\kappa = 0.79$**.
- **Bootstrap confidence intervals:** `pnpm eval:ml` reports 1,000-resample percentile 95% confidence intervals alongside `ECE(15)` and per-element latency.

## Verified `v9.0-lite` benchmarks

### Ablation and zero-shot LLM Pareto comparison (English OOD)

| System | `Tranco-10k Gold` (`N=877`) | `Hard-Gold-Web` (`N=1,078`) | `real-web-1k` (`N=995`) | Latency / el |
| --- | --- | --- | --- | --- |
| **`gpu-a11y v9.0-lite` (hybrid)** | **89.0% F1** `[86.0, 91.6]` · 6.41% FPR · ECE `0.0369` | **85.5% F1** `[81.0, 89.5]` · 2.63% FPR · ECE `0.0269` | **99.6% F1** `[99.0, 100.0]` · 0.13% FPR · ECE `0.0370` | **0.09 to 0.12 ms** |
| `gpu-a11y` (rules only) | 88.2% F1 `[85.2, 90.9]` · 6.41% FPR · ECE `0.0844` | 82.8% F1 `[77.9, 87.0]` · 2.30% FPR · ECE `0.1096` | 98.1% F1 `[96.9, 99.3]` · 0.13% FPR · ECE `0.1170` | 0.01 ms |
| `gpu-a11y v9.0-lite` (model only, 0 rules) | 61.2% F1 `[55.9, 66.7]` · 2.60% FPR · ECE `0.1292` | **64.2% F1** `[57.4, 70.9]` · **1.75% FPR** · ECE `0.0540` | 52.4% F1 `[45.7, 58.6]` · **0.00% FPR** · ECE `0.1206` | 0.28 ms |
| `Qwen3.5-9B` (zero-shot, 6.6 GB GPU) | 62.1% F1 `[57.0, 67.0]` · 11.96% FPR · ECE `0.2315` | 43.8% F1 `[36.7, 50.6]` · 8.00% FPR · ECE `0.1596` | n/a | 810 to 817 ms |
| `Qwen3.6-27B` (zero-shot, 17.4 GB GPU) | 65.2% F1 `[60.4, 70.2]` · 6.41% FPR · ECE `0.1984` | 51.9% F1 `[44.8, 58.9]` · 4.93% FPR · ECE `0.1271` | n/a | 1,678 to 2,217 ms |

### Full ship-gate scorecard (12 / 12 PASS)

| Benchmark | Precision | Recall | F1 | FPR |
| --- | --- | --- | --- | --- |
| Untouched `Tranco-10k Gold v2` (all scripts, 1,111 domains, `N=1,200`) | 88.1% | 89.5% | 88.6% | 5.31% |
| Blind `Hard-Gold-Web` (all scripts, 23 live CDP + held-out, `N=1,089`) | 85.8% | 85.3% | 85.6% | 2.61% |
| Held-out `real-web-1k` (137 sites, `N=1,000`) | 99.6% | 99.6% | 99.6% | 0.13% |
| `wcag:AA` `accname` (`N=166`) | 100.0% | 78.2% | 87.8% | 0.00% |
| `brand-and-context-traps` (`N=46`) | 100.0% | 85.2% | 92.0% | 0.00% |
| `short-action-buttons` (`N=36`) | 100.0% | 100.0% | 100.0% | 0.00% |
| `aria-label` (`N=96`) | 100.0% | 100.0% | 100.0% | 0.00% |
| `aria-description` (`N=88`) | 100.0% | 95.8% | 97.9% | 0.00% |
| `aria-live` (`N=88`) | 100.0% | 100.0% | 100.0% | 0.00% |
| External `w3c/aria-practices #ex1` (`498` els) | n/a | n/a | n/a | 0.40% (2/498) |
| External `cognium/a11y-bench` safe (`946` els) | n/a | n/a | n/a | 0.11% (1/946) |
