# Model card: m2v-colbert-film-int8-v8 (`v8.3-lite`)

## Overview

`gpu-a11y` pairs high-precision deterministic DOM rules with a 4-head int8 neural classifier sharing one static-embedding backbone distilled from `BAAI/bge-small-en-v1.5` (`MIT`).

- Format: `m2v-colbert-film-int8-v8`
- Backbone: `bge-small-en-v1.5-m2v-tier_S_compact` (Model2Vec PCA-96d)
- Weights SHA-256: `691f3832df31c3179aed4b495bf4af2342b1bfd066e2aa60196418f0114c4f0d`
- Payload size: `1,640.7 KB` raw, `1,430.2 KB` gzipped (`weights/gpu_a11y_v8_int8.bin` + `weights/meta_v8.json`)
- Int8 parity: `8.97e-7` max probability diff against PyTorch int8-dequantized fixtures (`weights/parity_v8.json`)
- Calibration: `ECE(15)=0.0775`, `Recall@1%FPR=83.33%`
- Speed: `4.50 ms` p50 (`4.85 ms` p95) per 50 elements on CPU; `8,507 els/s` across 10,081 real websites

## Architecture

1. **Shared embeddings:** `12,000 x 96d` Latin word table initialized from `BAAI/bge-small-en-v1.5` via Model2Vec + `2,048 x 24d` UTF-16 FNV-1a character n-gram hash table, both row-wise int8 quantized under STE QAT.
2. **Pair and late interaction:** mean-pooled pair interaction (`[v1, v2, v1 * v2, |v1 - v2|, cos(v1, v2)]`), ColBERT token MaxSim between accessible name, context, and URL slug tokens, plus character n-gram pooling.
3. **2-block FiLM Pre-RMSNorm Residual SiLU trunk (`192d`):** conditioned multiplicatively on 32 deterministic DOM and ARIA features (`role`, `interactive`, `politeness`, landmark and dialog flags, role-word match, token and trigram overlap, brand-casing signals, and URL alignment).
4. **4 bottleneck heads (`192 -> 64 SiLU -> K`)** with per-head temperature scaling and calibrated fail/review thresholds:
   - `accname` (`T=1.26`): `ok`, `generic-placeholder`, `redundant-with-context`, `visual-not-functional`, `ai-slop-verbose`
   - `aria-label` (`T=0.65`): `ok`, `role-echo-in-label`, `meaningless-landmark-or-dialog`, `label-placeholder-contradiction`
   - `aria-description` (`T=0.60`): `ok`, `paraphrased-label-echo`, `vague-error-or-filler`
   - `aria-live` (`T=0.60`): `ok`, `assertive-abuse`, `context-free-status`
5. **Multilingual guard:** deterministic DOM rules and 16-language `<html lang>` prose detection run on all scripts. Non-Latin strings bypass the English neural `accname` head to avoid out-of-distribution false positives.

## Training data and licensing

Training data and model weights use only MIT, Apache-2.0, CC-BY-4.0, and CC0-1.0 sources:

- **10,035 Tranco Top-1M websites** sampled from Common Crawl `CC-MAIN-2026-47` (`1,353,921` elements; deterministic SHA-256 50/50 domain split with 0% domain overlap against the 10,081 held-out eval sites). Active-mined rows were consensus-labeled by local Apache-2.0 `qwen3.5:9b` and `v8-deep` (`BAAI/bge-small-en-v1.5`, MIT).
- `osunlp/Mind2Web` (`CC-BY-4.0`) for real-world DOM controls, landmarks, dialogs, and `aria-label` pairs.
- `berkeley-hci/Reduced-A11y-CUA` (`CC-BY-4.0`) for unmodified HTML snapshots with `aria-describedby` and `aria-live`.
- `Mozilla/alt-text-validation` (`CC0-1.0`, disjoint clean photo split).
- Counterfactual minimal-edit margin pairs grounded in GOV.UK Design System (`MIT`) and USWDS (`CC0-1.0`).

All non-commercial (`CC-BY-NC-*`), copyleft (`GPL`, `MPL-2.0`), and proprietary-LLM-labeled datasets are excluded from training and weights.

## Verified `v8.3-lite` benchmarks

Scored with strict 0% train/eval domain overlap (`pnpm eval --version v8.3-lite --gate`, `pnpm eval:web`, `pnpm eval:gold`, `pnpm eval:10k`):

| Benchmark | Precision | Recall | F1 | FPR |
| --- | --- | --- | --- | --- |
| Untouched `Tranco-10k Gold v2` (1,111 unseen domains, `N=1,200`) | 86.9% | 89.3% | 88.1% | 6.04% (`0` neural `accname` FPs) |
| Blind `Hard-Gold-Web` (23 live CDP sites + held-out corpus, `N=1,089`) | 86.5% | 82.9% | 84.7% | 2.39% |
| Held-out `real-web-1k` (137 sites, `N=1,000`) | 99.2% | 99.6% | 99.4% | 0.27% |
| `wcag:AA` `accname` (`N=166`) | 100.0% | 78.2% | 87.8% | 0.00% |
| `brand-and-context-traps` (`N=46`) | 100.0% | 85.2% | 92.0% | 0.00% |
| `short-action-buttons` (`N=36`) | 100.0% | 100.0% | 100.0% | 0.00% |
| `aria-label` (`N=96`) | 98.3% | 100.0% | 99.1% | 2.50% |
| `aria-description` (`N=88`) | 100.0% | 100.0% | 100.0% | 0.00% |
| `aria-live` (`N=88`) | 100.0% | 97.9% | 99.0% | 0.00% |
| External `w3c/aria-practices #ex1` (498 els) | n/a | n/a | n/a | 0.40% (2/498) |
| External `cognium/a11y-bench` safe (946 els) | n/a | n/a | n/a | 0.21% (2/946) |

Full held-out crawl throughput: 10,081 separate Tranco websites (`1,345,092` DOM elements) audited in `158.1 s` on CPU (`8,507 els/s`), flagging semantic defects on `78.8%` (`7,946 / 10,081`) of sites.
