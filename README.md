# gpu-a11y

Local multi-head semantic accessibility classifier. Runs in ~3.5 ms per 50 elements on CPU by default with a 716 KB int8 model (`minishlab/blink-8M` + 2-block FiLM ResMLP), plus an optional WebGPU compute backend.

`axe-core` catches missing attributes. `gpu-a11y` catches semantic accessibility failures that pass automated checkers: icon descriptions like `"magnifying glass icon"` on buttons, `<nav aria-label="Main navigation">` role echo, vague `"Invalid input"` errors, and `role="alert"` abuse on routine success updates.

## Four semantic heads plus page title (1 shared int8 backbone)

- **Head 0 (`accname`)**: `generic-placeholder`, `redundant-with-context`, `visual-not-functional`, `ai-slop-verbose`, `<fieldset><legend>` and heading section context, WCAG 2.4.2 `<title>`, plus deterministic DOM rules.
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
pnpm exec gpu-a11y download-deep --dtype fp16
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

Runs solved `lite` specialists (`aria-label`, `aria-description`, `aria-live`) in under 2 ms and escalates unresolved `accname` nodes to a dedicated ONNX cross-encoder via optional peer `@huggingface/transformers`. Defaults to native `fp16` on WebGPU (`0.95 ms/el` on AMD RDNA-4 Chrome) and `MatMul-q8` on CPU/WASM, with pinned SHA-256 verification and local caching in `~/.cache/gpu-a11y/<rev>/`:

```ts
import { createDeepAuditor } from 'gpu-a11y/deep'

const auditor = await createDeepAuditor({
  modelPath: process.env.GPU_A11Y_MODEL_PATH,
  device: 'auto',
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

## Verified v7 benchmarks

Scored by `pnpm eval` (`eval/run-eval.ts`), `eval/ood-eval.ts` (173 locked MIT/Apache-2.0 cases), `eval/deep-eval.ts`, `eval/webgpu-bench.mjs` (live Chrome AMD RDNA-4 WebGPU), and a 37,788-element strictly held-out real-web sweep (`Mind2Web` test splits, subject-disjoint `Reduced-A11y-CUA`, `WebSRC` `[700:]`):

| Metric | `v7-lite` (CPU, 716 KB gz) | `v7-deep` (`bge-small-en-v1.5` ONNX, th=0.85) |
| --- | --- | --- |
| Live Chrome WebGPU (AMD RDNA-4, 200 els) | 0.15 ms / el (`200/200` exact parity, `maxConfDiff = 0`) | **0.95 ms / el** (`fp16`, `190.1 ms` / 200 els, **105.5x** faster than WASM) |
| CPU runtime speed | 2.9 ms / 50 els (`0.074 ms/el` on 37.8k web sweep) | 4.87 ms / el (`fp16`) / 5.42 ms / el (`q8`), 253 ms load |
| Weight size & parity | 715.8 KB gz (`5.61e-7` int8 diff) | 64.0 MB `fp16` (`2.48e-3` diff, `0.0` pad diff) / 66.4 MB `q8` (`1.37e-4` pad diff) |
| `wcag:AA` `accname` (166 rows) | **100.0% P / 76.9% R / 87.0% F1 / 0.00% FPR** | **93.2% P / 88.5% R / 90.8% F1** (`fp16`) / **94.4% P / 85.9% R** (`q8`) |
| `brand-and-context-traps` (46 rows) | **100.0% P / 81.5% R / 89.8% F1 / 0.00% FPR** | **100.0% P / 96.3% R / 98.1% F1 / 0.00% FPR** |
| `accessguru` AA (20 rows) | 100.0% P / 54.2% R / 0.00% FPR | **100.0% P / 85.0% R / 91.9% F1 / 0.00% FPR** (`fp16`) |
| `aria-label` / `aria-description` / `aria-live` | **100.0% P / 100.0% R / 0.00% FPR** (all 3) | uses `lite` (100% / 0% FPR) |
| Combined 4-check WCAG AA (438 rows, 230 bugs) | **92.2% R / 100.0% P / 0.00% FPR** | **96.1% R** (`fp16`) / **95.2% R** (`q8`) |
| External Zero-FPR: `w3c/aria-practices #ex1` | **0.00% FPR (0 / 498)** | **0.00% FPR (0 / 452, `q8`)** / 0.44% (`2 / 452`, `fp16`) |
| External Zero-FPR: `cognium/a11y-bench` safe | **0.00% FPR (0 / 856)** | **0.00% FPR (0 / 843)** |
| Locked OOD (`alfa` + `equal-access` + `alphagov` + `govuk`, N=173) | **96.4% P / 93.1% R / 0.7% FPR** (`0/118` GOV.UK FPs) | catches `alphagov` brand-vs-src (`0.986`) |
| Open-web held-out sweep (37,788 real elements) | 2.8s total (`-171` FPs vs v6, `+25` template leaks caught) | **41/41** v6 editorial-photo & shortcut FPs silenced |

See [docs/arch/model-card.md](docs/arch/model-card.md) for architecture details and dataset licensing.

## License

MIT
