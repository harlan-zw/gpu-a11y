# Model card: m2v-film-resmlp-int8-v4

## Overview

`gpu-a11y` pairs high-precision deterministic DOM rules with a 4-head int8 neural classifier sharing one static-embedding backbone (`minishlab/blink-8M` PCA-96d).

- Format: `m2v-film-resmlp-int8-v4`
- Winning backbone ablation: `minishlab/blink-8M` (beat `BAAI/bge-base-en-v1.5` on held-out macro Recall@1%FPR)
- Payload size: 804 KB raw, 715.8 KB gzipped (`weights/gpu_a11y_v4_int8.bin` + `weights/meta_v4.json`)
- Parity: `5.61e-7` max probability diff against PyTorch int8-dequantized fixtures across all 48 cases (12 per head)

## Architecture

1. **Shared embeddings**: `5,236 x 96d` word embeddings initialized from `minishlab/blink-8M` (PCA-96d) + `2,048 x 16d` UTF-16 FNV-1a character n-gram hash table, both row-wise int8 quantized under STE QAT.
2. **Pair interaction (`401d`)**: `[v1, v2, v1 * v2, |v1 - v2|, cos(v1, v2), v_char]` (InferSent/SBERT Hadamard + absolute difference).
3. **2-block FiLM Pre-RMSNorm Residual SiLU trunk (`192d`)**: conditioned multiplicatively on 28 deterministic DOM/ARIA features (`role`, `interactive`, `politeness`, landmark/dialog flags, role-word match, token/trigram overlap, brand-casing signals).
4. **4 bottleneck heads (`192 -> 48 SiLU -> K`)** with Mondrian Split Conformal Calibration (`tau_pass`, `tau_fail`):
   - `accname`: `ok`, `generic-placeholder`, `redundant-with-context`, `visual-not-functional`, `ai-slop-verbose`
   - `aria-label`: `ok`, `role-echo-in-label`, `meaningless-landmark-or-dialog`, `label-placeholder-contradiction`
   - `aria-description`: `ok`, `paraphrased-label-echo`, `vague-error-or-filler`
   - `aria-live`: `ok`, `assertive-abuse`, `context-free-status`

## Training data and licensing

Training data uses only commercially permissible sources:

- `osunlp/Mind2Web` (`CC-BY-4.0`) for real-world DOM controls, landmarks, dialogs, and `aria_label` pairs
- `berkeley-hci/Reduced-A11y-CUA` (`CC-BY-4.0`) for unmodified HTML snapshots with `aria-describedby` and `aria-live`
- `Mozilla/alt-text-validation` (`CC0-1.0`, disjoint clean photo split)
- 2-prompt `Qwen/Qwen3-14B-AWQ` consensus labeling + Cleanlab OOF noisy-label pruning + counterfactual minimal-edit pairwise margin loss seeded from GOV.UK Design System (`MIT`) and USWDS (`CC0-1.0`) principles

All non-commercial (`CC-BY-NC-*`) and copyleft (`GPL`, `MPL-2.0`) datasets are excluded from training and weights.

## External and holdout benchmarks

Scored via `pnpm eval` (`eval/run-eval.ts`) with strict 0% train/eval overlap:

| Benchmark | Precision | Recall | F1 | FPR |
| --- | --- | --- | --- | --- |
| External `w3c/aria-practices #ex1` (452 els) | n/a | n/a | n/a | 0.88% (1 ML FP) |
| External `cognium/a11y-benchmark` safe (750 els) | n/a | n/a | n/a | 0.27% (0 ML FPs) |
| Head 0 `accname` (421 rows) | 97.5% | 34.5% | 51.0% | 0.3% |
| Head 0 `short-action-buttons` (36 rows) | 100.0% | 100.0% | 100.0% | 0.0% |
| Head 1 `aria-label` (96 rows) | 100.0% | 50.0% | 66.7% | 0.0% |
| Head 2 `aria-description` (88 rows) | 100.0% | 91.7% | 95.7% | 0.0% |
| Head 3 `aria-live` (88 rows) | 100.0% | 54.2% | 70.3% | 0.0% |
