# gpu-a11y

Hybrid semantic accessibility auditor combining deterministic DOM rules with a 441 KB int8 Model2Vec + Char Hash MLP that runs on CPU by default and supports optional WebGPU compute.

## Read first

- `docs/arch/model-card.md`: model architecture, weights checksum, dataset licenses, and verified benchmarks.

## Rules

- Keep `src/features.ts` strictly aligned with `training/03_train_students.py` (exact 24 features, UTF-16 FNV-1a char hashes, no `v_url` vector). Any drift breaks int8 parity against `weights/parity_fixture.json`.
- Keep `src/browser.ts`, `src/model-cpu.ts`, `src/webgpu.ts`, `src/rules.ts`, `src/features.ts`, `src/html.ts`, and `src/dom.ts` free of `node:*` imports so browser and edge bundles stay dependency-free.
- In `src/eslint.ts` and `src/oxlint.ts`, always return the JSX/TSX visitor directly when `context.sourceCode.parserServices?.defineTemplateBodyVisitor` is absent. Oxlint passes an empty `parserServices` object and would otherwise drop all visitors.
- Never train or bundle weights from non-commercial datasets (`cc-by-nc-*` such as WebLINX or Alt4Blind).
