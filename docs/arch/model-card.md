# Model card: m2v-char-mlp-int8-v2

## Overview

`gpu-a11y` pairs high-precision deterministic DOM rules with a compact int8 neural classifier for accessible name quality (`img`, `link`, `button`, `heading`, `input`).

- Format: `m2v-char-mlp-int8-v2`
- Payload size: 512.4 KB raw, 440.7 KB gzipped (`weights/model2vec_mlp_int8.bin` + `weights/meta.json`)
- SHA-256 (`model2vec_mlp_int8.bin`): `fdcade51d89d...` (verified on load against `meta.json`)
- Runtime speed: ~1.03 ms per 50 elements on single-thread Node CPU (~0.02 ms per element)
- Parity: `4.99e-7` max probability diff against PyTorch int8-dequantized fixtures (`weights/parity_fixture.json`)

## Architecture

1. **Word embeddings**: Distilled `Model2Vec` table from `BAAI/bge-base-en-v1.5`, 5,616 tokens x 64 dims, row-wise int8 quantized. Mean-pooled and L2-normalized separately for `accName` (`v_name`) and `adjacentVisibleTextNoSelf` (`v_adj`), plus their cosine similarity `dot(v_name, v_adj)`.
2. **Character n-gram hashing**: 2,048 FNV-1a buckets x 16 dims, row-wise int8 quantized over 3-grams and 4-grams of `^accName$`.
3. **Rule and context features**: 24 deterministic features covering role one-hot, interactivity, download state, duplicate counts, length ratios, casing/brand shape, and token/trigram containment against adjacent text. The leaky `v_url` embedding vector is omitted by design so icon filenames never trigger false positives on valid action labels.
4. **Classifier head**: 2-layer MLP (`169 -> 64 ReLU -> 5`) with temperature-calibrated softmax (`T = 1.662`).
5. **Classes**: `ok`, `generic-placeholder`, `redundant-with-context`, `visual-not-functional`, `ai-slop-verbose`.

## Training data and licensing

Training data uses only commercially permissible sources:

- `osunlp/Mind2Web` (`CC-BY-4.0`) for real-world interactive DOM controls
- `berkeley-hci/A11y-CUA` (`CC-BY-4.0`) for real-world accessibility trees
- `Mozilla/alt-text-validation` (`CC0-1.0`, unverified clean photo split disjoint from eval)
- Curated synthetic contrastive pairs generated via `Qwen/Qwen3-14B-AWQ` covering brand traps, visual-not-functional icons, paraphrased caption redundancy, and AI-slop verbosity

Non-commercial datasets (`McGill-NLP/WebLINX`, `omoured/Alt4Blind`, `CC-BY-NC-SA-4.0`) are excluded from all training and weights.

## Verified holdout benchmarks

Evaluated on 385 held-out samples across four suites (`w3c-act`, `accessguru`, `mozilla-alt`, `brand-and-context-traps`) using the Hybrid engine (`rules || ML >= 0.85`):

| Suite | Precision | Recall | Binary F1 | False Positive Rate |
| --- | --- | --- | --- | --- |
| Overall (385) | 93.9% | 40.7% | 56.8% | 1.1% |
| Brand & context traps (46) | 100.0% | 88.9% | 94.1% | 0.0% |
| Visual-not-functional subset (10) | 100.0% | 100.0% | 100.0% | 0.0% |
| Mozilla clean photos (202) | n/a | n/a | n/a | 0.0% |

At strict threshold `0.90`, overall false positive rate drops to `0.4%` with zero ML-added false positives across 272 negatives.

## Limitations

- Text-only inspection: cannot verify whether image pixels match the alt text (`inaccurate` or `lacks_details` defects require a vision model).
- Primary vocabulary and rule patterns target English accessible names.
- Low-confidence predictions (`0.60 <= p < 0.85`) return `review` rather than `fail` to avoid noisy CI failures.
