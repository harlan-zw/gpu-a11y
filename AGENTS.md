# gpu-a11y

Local semantic accessibility auditor combining deterministic DOM rules with a 1.43 MB gzipped int8 ColBERT + FiLM-ResMLP model (`v8.3-lite`) that runs on CPU by default and supports optional WebGPU compute.

## Read first

- `docs/arch/model-card.md`: `v8.3-lite` architecture, weights SHA-256, dataset licenses, and verified benchmarks.

## Rules

- Keep `src/features-v4.ts` aligned with `training/v4/features_v4.py` (exact 32 v8 features, Unicode `WORD_RE`, UTF-16 FNV-1a char hashes). Any drift breaks int8 parity against `weights/parity_v8.json`.
- Keep `src/browser.ts`, `src/model-cpu.ts`, `src/webgpu.ts`, `src/webgpu-v4.ts`, `src/rules.ts`, `src/features-v4.ts`, `src/html.ts`, `src/dom.ts`, `src/auditor.ts`, and `src/checks/*` free of `node:*` imports so browser and edge bundles stay dependency-free.
- In `src/eslint.ts` and `src/oxlint.ts`, return the JSX/TSX visitor directly when `context.sourceCode.parserServices?.defineTemplateBodyVisitor` is absent. Oxlint passes an empty `parserServices` object and would drop all visitors.
- Train and bundle weights strictly from MIT, Apache-2.0, CC-BY-4.0, or CC0-1.0 sources. Never train on non-commercial (`cc-by-nc-*`) or proprietary-LLM-labeled data.
- Keep `eval/hard-gold-web.jsonl` and `eval/tranco-10k-gold.jsonl` strictly eval-only; never train on or tune single-row rules to their samples.
