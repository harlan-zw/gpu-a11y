# gpu-a11y

Local semantic accessibility auditor that combines deterministic DOM rules with a bundled int8 model. It runs on CPU by default and supports WebGPU.

## Read first

- Read the [model card](docs/arch/model-card.md) before changing weights, feature extraction, or evaluation. It records the shipped model, weights hash, dataset licenses, and benchmarks.

## Rules

- Keep each extractor in `src/features-v4.ts` aligned with the corresponding Python extractor. Preserve the v8 32-feature contract, Unicode `WORD_RE`, UTF-16 FNV-1a character hashes, and int8 parity against `weights/parity_v8.json`.
- Keep `src/browser.ts`, `src/model-cpu.ts`, `src/webgpu.ts`, `src/webgpu-v4.ts`, `src/rules.ts`, `src/features-v4.ts`, `src/html.ts`, `src/dom.ts`, `src/auditor.ts`, and `src/checks/*` free of `node:*` imports so browser and edge bundles stay dependency-free.
- In `src/eslint.ts` and `src/oxlint.ts`, return the JSX/TSX visitor directly when `context.sourceCode.parserServices?.defineTemplateBodyVisitor` is absent. Oxlint passes an empty `parserServices` object and would drop all visitors.
- Train and bundle weights strictly from MIT, Apache-2.0, CC-BY-4.0, or CC0-1.0 sources. Never train on non-commercial (`cc-by-nc-*`) or proprietary-LLM-labeled data.
- Keep `eval/hard-gold-web.jsonl` and `eval/tranco-10k-gold.jsonl` strictly eval-only; never train on or tune single-row rules to their samples.
