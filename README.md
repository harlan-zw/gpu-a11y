# gpu-a11y

Local multi-head semantic accessibility classifier. Runs in ~3.5 ms per 50 elements on CPU by default with a 716 KB int8 model (`minishlab/blink-8M` + 2-block FiLM ResMLP), plus an optional WebGPU compute backend.

`axe-core` catches missing attributes. `gpu-a11y` catches semantic accessibility failures that pass automated checkers: icon descriptions like `"magnifying glass icon"` on buttons, `<nav aria-label="Main navigation">` role echo, vague `"Invalid input"` errors, and `role="alert"` abuse on routine success updates.

## Four semantic heads (1 shared int8 backbone)

- **Head 0 (`accname`)**: `generic-placeholder`, `redundant-with-context`, `visual-not-functional`, `ai-slop-verbose` + deterministic DOM rules.
- **Head 1 (`aria-label`)**: `role-echo-in-label`, `meaningless-landmark-or-dialog`, `label-placeholder-contradiction`.
- **Head 2 (`aria-description`)**: `paraphrased-label-echo`, `vague-error-or-filler` (WCAG 3.3.1 / 3.3.3).
- **Head 3 (`aria-live`)**: `assertive-abuse`, `context-free-status` (WCAG 4.1.3).

## Install

```bash
pnpm add -D gpu-a11y
```

## Quick start

### CLI

```bash
pnpm exec gpu-a11y check ./dist --ci
pnpm exec gpu-a11y check index.html --json
pnpm exec gpu-a11y check ./dist --sarif > gpu-a11y.sarif
```

### Node / Vitest / Playwright

```ts
import {
  auditAccName,
  auditAriaDescription,
  auditAriaLabel,
  auditAriaLive,
  auditHtml,
} from 'gpu-a11y'

auditAccName({ role: 'img', accName: 'magnifying glass icon', context: { interactive: true } })
auditAriaLabel({ role: 'dialog', ariaLabel: 'Modal' })
auditAriaDescription({ description: 'Invalid input', fieldLabel: 'Email address' })
auditAriaLive({ text: 'Copied to clipboard', politeness: 'assertive', role: 'alert' })

const report = auditHtml(`
  <button><img src="/search.svg" alt="magnifying glass icon"></button>
  <a href="/"><img src="/logo.svg" alt="Banner Health"></a>
`)
console.log(report.failed) // 1
```

### ESLint 9+ (Vue SFC + JSX/TSX)

```ts
import { gpuA11yEslint } from 'gpu-a11y/eslint'

export default [
  gpuA11yEslint({ severity: 'warn' }),
]
```

### Oxlint (JSX/TSX)

```json
{
  "jsPlugins": ["gpu-a11y/oxlint"],
  "rules": {
    "gpu-a11y/semantic-accname": "warn",
    "gpu-a11y/aria-label": "warn",
    "gpu-a11y/aria-description": "warn",
    "gpu-a11y/aria-live": "warn"
  }
}
```

### Live Chrome / Playwright (`gpu-a11y/chrome`)

Reads Chrome's computed W3C Accessibility Tree (`Accessibility.getFullAXTree`), table `<th>` headers, and page duplicate counts:

```ts
import { auditPage } from 'gpu-a11y/chrome'

const report = await auditPage(page)
console.log(report.failed, report.findings)
```

### Tier-2 Deep WebGPU Cascade (`gpu-a11y/deep`)

Runs solved `lite` specialists (`aria-label`, `aria-description`, `aria-live`) in < 2 ms and escalates unresolved `accname` nodes to a dedicated WebGPU ONNX cross-encoder via optional peer `@huggingface/transformers`:

```ts
import { createDeepAuditor } from 'gpu-a11y/deep'

const auditor = await createDeepAuditor({
  modelPath: process.env.GPU_A11Y_MODEL_PATH ?? './accname_deep_v6_r5',
  device: 'auto',
  dtype: 'q8',
  failThreshold: 0.85,
})
const report = await auditor.auditPage(page)
```

### axe-core add-on

```ts
import axe from 'axe-core'
import { loadDefaultModelSync } from 'gpu-a11y'
import { createAxeSpec } from 'gpu-a11y/axe'

const loaded = loadDefaultModelSync()
if (loaded._tag === 'Ok')
  axe.configure(createAxeSpec({ model: loaded.value }))
```

### Browser & optional WebGPU

```ts
import { createWebGpuAuditor, loadModelFromUrl } from 'gpu-a11y/browser'

const loaded = await loadModelFromUrl('/weights', { backend: 'auto' })
if (loaded._tag === 'Ok' && loaded.value.backend === 'webgpu') {
  const auditor = createWebGpuAuditor(loaded.value)
  const report = await auditor.auditDocument(document)
  auditor.dispose()
}
```

## Verified v6 benchmarks

Scored by `pnpm eval` (`eval/run-eval.ts`), `eval/ood-eval.ts`, and `eval/deep-eval.ts` across internal holdouts, external Zero-FPR suites, and locked OOD benchmarks (`Siteimprove/alfa` MIT + `IBMa/equal-access` Apache-2.0 + `alphagov/accessibility-tool-audit` MIT):

| Metric | `v6-lite` (CPU, 716 KB gz) | `v6-deep` (`bge-small-en-v1.5` MatMul-q8 ONNX, th=0.85) |
| --- | --- | --- |
| Runtime speed | ~2.7 ms / 50 els (CPU) | 3.10 ms / el (CPU ONNX, 173 ms load) |
| Numerical / padding parity | 5.61e-7 max prob diff | 1.97e-6 fp32 / 4.18e-5 batch padding invariance |
| `wcag:AA` `accname` (166 rows) | **100.0% P / 76.9% R / 87.0% F1 / 0.00% FPR** | **100.0% P / 82.1% R / 90.1% F1 / 0.00% FPR** |
| `brand-and-context-traps` (46 rows) | **100.0% P / 81.5% R / 89.8% F1 / 0.00% FPR** | **100.0% P / 88.9% R / 94.1% F1 / 0.00% FPR** |
| `short-action-buttons` (36 rows) | **0.00% FPR (0 FPs)** | **0.00% FPR (0 FPs)** |
| `aria-label` (96 rows) | **100.0% P / 100.0% R / 0.00% FPR** | uses `lite` (100% / 0% FPR) |
| `aria-description` (88 rows) | **100.0% P / 100.0% R / 0.00% FPR** | uses `lite` (100% / 0% FPR) |
| `aria-live` (88 rows) | **100.0% P / 100.0% R / 0.00% FPR** | uses `lite` (100% / 0% FPR) |
| Combined 4-check WCAG AA (438 rows, 230 bugs) | **92.2% R / 100.0% P / 0.00% FPR** | **93.9% R / 100.0% P / 0.00% FPR** |
| External Zero-FPR: `w3c/aria-practices #ex1` | **0.00% FPR (0 / 498)** | **0.22% FPR (1 / 452)** |
| External Zero-FPR: `cognium/a11y-bench` safe | **0.00% FPR (0 / 763)** | **0.00% FPR (0 / 750)** |
| Locked OOD (`alfa` + `equal-access` + `alphagov`) | 92.3% P / 92.3% R | catches `alphagov` brand-vs-src (100% `alphagov` R) |
| Site-disjoint `val_OOD` (4,084 rows) | — | **99.1% P / 92.9% R / 95.9% F1 / 0.14% FPR** |

See [docs/arch/model-card.md](docs/arch/model-card.md) for architecture details and dataset licensing.

## License

MIT
