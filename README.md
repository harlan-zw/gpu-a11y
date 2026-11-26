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
  accNameModel: './weights_v5_deep/accname-deep',
  device: 'webgpu',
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

## Verified v5-lite benchmarks

Scored by `pnpm eval` (`eval/run-eval.ts`) on internal holdouts and external third-party Zero-FPR benchmarks across all 4 specialists:

| Metric | Value |
| --- | --- |
| Gzipped weight payload (all 4 heads) | 715.8 KB |
| CPU latency (50 elements) | p50 2.76 ms / p95 2.98 ms |
| PyTorch int8 numerical parity (48 fixtures, 4 heads) | 5.61e-7 max prob diff |
| External Zero-FPR: `w3c/aria-practices #ex1` (76 widgets, 498 els, all 4 checks) | 0.20% FPR (1 FP) |
| External Zero-FPR: `cognium/a11y-benchmark` safe (93 files, 763 els, all 4 checks) | 0.00% FPR (0 FPs) |
| Combined 4-check text-only recall (247 bugs) | 77.3% recall / 99.5% P / 0.44% FPR |
| `accname` (text-only 201 rows) | 44.2% R / 97.7% P / 0.94% FPR (0.0% short-button FPR) |
| `aria-label` (96 rows) | 100.0% F1 / 100.0% P / 0.0% FPR |
| `aria-description` (88 rows) | 96.8% F1 / 100.0% P / 0.0% FPR |
| `aria-live` (88 rows) | 100.0% F1 / 100.0% P / 0.0% FPR |

See [docs/arch/model-card.md](docs/arch/model-card.md) for architecture details and dataset licensing.

## License

MIT
