# Model card: m2v-colbert-film-int8-v10 (`v10.0-lite`)

## Overview

`gpu-a11y` pairs high-precision deterministic DOM rules with a 4-head int8 neural classifier sharing one static-embedding backbone distilled from `BAAI/bge-small-en-v1.5` (`MIT`).

- Format: `m2v-colbert-film-int8-v10`
- Backbone: `bge-small-en-v1.5-m2v-v10-realweb` (Model2Vec PCA-96d)
- Weights SHA-256: `f5a9385798646b5279772d51f319908a619333fba68500e962fa4b6c9896bb6e`
- Payload size: `1,870.1 KB` raw, `1,626.4 KB` gzipped (`weights/gpu_a11y_v8_int8.bin` + `weights/meta_v8.json`)
- Int8 parity: `1.32e-6` max logit diff against PyTorch int8-dequantized fixtures (`weights/parity_v8.json`)
- Calibration: `ECE(15)=0.0432` (`eval_accname`), `0.0763` (`Tranco-10k Gold`), `Recall@1%FPR=79.49%`
- Speed: `5.02 ms` p50 (`6.72 ms` p95) per 50 elements on CPU (`0.11 to 0.17 ms/el` hybrid, `0.34 to 0.46 ms/el` model-only); reuses `V4_FILM_RESMLP_WGSL` WebGPU shader unchanged

## Architecture

1. **Shared embeddings:** `14,000 x 96d` Latin word table initialized from `BAAI/bge-small-en-v1.5` via Model2Vec + `2,048 x 24d` UTF-16 FNV-1a character n-gram hash table, both row-wise int8 quantized under STE QAT.
2. **Pair and late interaction:** mean-pooled pair interaction (`[v1, v2, v1 * v2, |v1 - v2|, cos(v1, v2)]`), ColBERT token MaxSim between accessible name, context, and URL slug tokens, plus character n-gram pooling.
3. **2-block FiLM Pre-RMSNorm Residual SiLU trunk (`192d`):** conditioned multiplicatively on 40 deterministic DOM and ARIA features aligned with `rules.ts` exemptions (whole-link filename checks, developer API symbol exemptions, HTML-entity-decoded label-in-name parity, cleaned landmark role-echo terms, and standard chrome button duplicate exemptions). Reuses the existing `V4_FILM_RESMLP_WGSL` WebGPU shader unchanged.
4. **4 bottleneck heads (`192 -> 64 SiLU -> K`)** with domain-disjoint NLL-calibrated temperatures (`T >= 1.0`) and thresholds fit strictly on internal validation splits:
   - `accname` (`T=1.65`, `fail=0.64`, `review=0.52`, 7 classes): `ok`, `filename-or-code`, `generic-placeholder`, `ambiguous-in-context`, `redundant-with-context`, `visual-not-functional`, `ai-slop-verbose`
   - `aria-label` (`T=1.50`, `fail=0.72`, `review=0.60`, 4 classes): `ok`, `role-echo-in-label`, `meaningless-landmark-or-dialog`, `label-placeholder-contradiction`
   - `aria-description` (`T=1.34`, `fail=0.72`, `review=0.60`, 3 classes): `ok`, `paraphrased-label-echo`, `vague-error-or-filler`
   - `aria-live` (`T=1.50`, `fail=0.8428`, `review=0.7228`, 3 classes): `ok`, `assertive-abuse`, `context-free-status`
5. **Language scope (English-first):** deterministic DOM rules and 16-language `<html lang>` prose detection run on all scripts. Non-Latin strings bypass the English neural `accname` head to prevent out-of-distribution false positives. Native multilingual neural weights are planned for a future update.

## Training data and licensing

Training data and model weights use only MIT, Apache-2.0, CC-BY-4.0, and CC0-1.0 sources:

- **25,000-site real-web corpus (`v10-dev` split):** deterministic SHA-256 50/50 site split (`12,589` `v10-dev` training sites / `32,459` pages vs `12,411` untouched `v10-holdout` sites / `32,071` pages). High-purity `ok` hard negatives and real-web passes were mined from `v10-dev` and verified with Apache-2.0 `Qwen/Qwen3-8B` (calibrated 2-stage binary pass/fail verifier; zero-shot `FAIL` labels excluded from training). Stage-1 7-class knowledge distillation uses `BAAI/bge-small-en-v1.5` (`MIT`).
- **10,035 Tranco Top-1M websites** sampled from Common Crawl `CC-MAIN-2026-47` (`1,353,921` elements; deterministic SHA-256 50/50 domain split with 0% domain overlap against the 10,081 held-out eval sites).
- `osunlp/Mind2Web` (`CC-BY-4.0`) for real-world DOM controls, landmarks, dialogs, and `aria-label` pairs.
- `berkeley-hci/Reduced-A11y-CUA` (`CC-BY-4.0`) for unmodified HTML snapshots with `aria-describedby` and `aria-live`.
- `Mozilla/alt-text-validation` (`CC0-1.0`, disjoint clean photo split).
- Counterfactual minimal-edit margin pairs grounded in GOV.UK Design System (`MIT`), USWDS (`CC0-1.0`), and W3C ACT patterns.

All non-commercial (`CC-BY-NC-*`), copyleft (`GPL`, `MPL-2.0`), and proprietary-LLM-labeled datasets are excluded from training and weights. All `1,477` eval sites and `3,692` eval primary texts are stripped by a strict zero-leakage blocklist before training.

## Evaluation methodology and judge reliability

- **Zero circularity:** `eval/hard-gold-web.jsonl` (`N=1,089`, 23 live Chrome CDP sites + held-out corpora) and `eval/tranco-10k-gold.jsonl` (`N=1,200`, 1,111 unseen Tranco domains) were graded blind without seeing `gpu-a11y` predictions.
- **Cross-vendor multi-judge validation:** A stratified 200-row English sample across `Hard-Gold-Web` and `Tranco-10k Gold` was re-graded blind by an independent Codex judge (`missing=0`), yielding **`89.5%` agreement (`179 / 200`) and Cohen's $\kappa = 0.79$**.
- **Bootstrap confidence intervals:** `pnpm eval:ml` reports 1,000-resample percentile 95% confidence intervals alongside `ECE(15)` and per-element latency.

## Verified `v10.0-lite` benchmarks

### Untouched 12,411-site real-web holdout (`v10-holdout`, `32,071` pages)

Measured offline across the untouched half of the 64,530-page (`11,865,072`-element) real-web corpus (`clean-src-pr17` `v9.0-lite` vs `v10-final` `v10.0-lite`):

| Metric (`source=model` fails on `v10-holdout`) | `v9.0-lite` | `v10.0-lite` | Delta |
| --- | --- | --- | --- |
| Total neural flags (`12,411` untouched sites) | `16,918` | `7,731` | **`-54.3%`** |
| `accname` neural flags (`ambiguous-in-context`) | `10,979` (`9,710`) | `5,115` (`2,163`) | **`-53.4%` (`-77.7%`)** |
| `aria-label` neural flags | `3,876` | `2,327` | **`-40.0%`** |
| `aria-live` neural flags | `1,712` | `279` | **`-83.7%`** |
| `aria-description` neural flags | `351` | `10` | **`-97.2%`** |
| Targeted FP clusters (`ZWNJ` live / `"Something went wrong"` / `search` `"Site search"`) | `626` / `109` / `76` | `0` / `0` / `0` | **`-100.0%`** |
| Repeated chrome buttons (`Close` / `Submit` / `Search`) | `3,866` | `1,238` | **`-68.0%`** |

### Ablation and zero-shot LLM Pareto comparison (English OOD)

| System | `Tranco-10k Gold` (`N=877`) | `Hard-Gold-Web` (`N=1,078`) | `real-web-1k` (`N=995`) | Latency / el |
| --- | --- | --- | --- | --- |
| **`gpu-a11y v10.0-lite` (hybrid)** | **89.7% F1** `[86.9, 92.2]` · 6.24% FPR · ECE `0.0763` | **83.5% F1** `[78.9, 87.8]` · 2.74% FPR · ECE `0.0935` | **99.0% F1** `[98.0, 99.8]` · 0.27% FPR · ECE `0.0950` | **0.11 to 0.17 ms** |
| `gpu-a11y` (rules only) | 88.2% F1 `[85.2, 90.8]` · 6.24% FPR · ECE `0.0841` | 82.0% F1 `[77.1, 86.5]` · 2.30% FPR · ECE `0.1081` | 98.1% F1 `[96.9, 99.3]` · 0.13% FPR · ECE `0.1170` | 0.01 ms |
| `gpu-a11y v10.0-lite` (model only, 0 rules) | 56.2% F1 `[50.5, 62.0]` · 2.95% FPR · ECE `0.0899` | 46.7% F1 `[38.5, 53.9]` · **0.88% FPR** · ECE `0.0602` | 45.3% F1 `[38.3, 51.8]` · **0.13% FPR** · ECE `0.1020` | 0.34 to 0.46 ms |
| `Qwen3.5-9B` (zero-shot, 6.6 GB GPU) | 62.1% F1 `[57.0, 67.0]` · 11.96% FPR · ECE `0.2315` | 43.8% F1 `[36.7, 50.6]` · 8.00% FPR · ECE `0.1596` | n/a | 810 to 817 ms |
| `Qwen3.6-27B` (zero-shot, 17.4 GB GPU) | 65.2% F1 `[60.4, 70.2]` · 6.41% FPR · ECE `0.1984` | 51.9% F1 `[44.8, 58.9]` · 4.93% FPR · ECE `0.1271` | n/a | 1,678 to 2,217 ms |

### Full ship-gate scorecard (12 / 12 PASS)

| Benchmark | Precision | Recall | F1 | FPR |
| --- | --- | --- | --- | --- |
| Untouched `Tranco-10k Gold v2` (all scripts, 1,111 domains, `N=1,200`) | 87.9% | 89.8% | 88.8% | 5.56% |
| Blind `Hard-Gold-Web` (all scripts, 23 live CDP + held-out, `N=1,089`) | 84.8% | 81.8% | 83.2% | 2.72% |
| Held-out `real-web-1k` (137 sites, `N=1,000`) | 99.2% | 98.8% | 99.0% | 0.27% |
| `wcag:AA` `accname` (`N=166`) | 97.1% | 84.6% | 90.4% | 2.27% |
| `brand-and-context-traps` (`N=46`) | 100.0% | 96.3% | 98.1% | 0.00% |
| `short-action-buttons` (`N=36`) | 100.0% | 100.0% | 100.0% | 0.00% |
| `aria-label` (`N=96`) | 100.0% | 100.0% | 100.0% | 0.00% |
| `aria-description` (`N=88`) | 100.0% | 81.3% | 89.7% | 0.00% |
| `aria-live` (`N=88`) | 100.0% | 89.6% | 94.5% | 0.00% |
