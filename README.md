# gpu-a11y

Local multi-head semantic accessibility classifier. Runs in ~4.7 ms per 50 elements on CPU by default with a 1.43 MB gzipped int8 ColBERT MaxSim + FiLM ResMLP model (`BAAI/bge-small-en-v1.5` static distillation), plus an optional WebGPU compute backend.

`axe-core` catches missing attributes. `gpu-a11y` catches semantic accessibility failures that pass automated checkers: icon descriptions like `"magnifying glass icon"` on buttons, `<nav aria-label="Main navigation">` role echo, vague `"Invalid input"` errors, `role="alert"` abuse on routine success updates, `<html lang>` prose mismatches, and link-text vs destination contradictions.

## Four semantic heads plus page checks (1 shared int8 backbone)

- **Head 0 (`accname`)**: `generic-placeholder`, `redundant-with-context`, `visual-not-functional`, `ai-slop-verbose`, ColBERT token-level `MaxSim` (`name x context`, `name x url`), `<fieldset><legend>` and table header context, WCAG 2.4.2 `<title>`, WCAG 3.1.1 `<html lang>` prose mismatch (16 languages), and safe `<a>` `href` contradiction rules.
- **Head 1 (`aria-label`)**: `role-echo-in-label`, `meaningless-landmark-or-dialog`, `label-placeholder-contradiction`.
- **Head 2 (`aria-description`)**: `paraphrased-label-echo`, `vague-error-or-filler`, plus `[aria-invalid="true"]` adjacent inline error extraction (WCAG 3.3.1 / 3.3.3).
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

Runs solved `lite` specialists (`aria-label`, `aria-description`, `aria-live`) in under 5 ms and escalates unresolved `accname` nodes to a dedicated ONNX cross-encoder via optional peer `@huggingface/transformers`. Defaults to native `fp16` on WebGPU (`0.90 ms/el` on AMD RDNA-4 Chrome) and `MatMul-q8` on CPU/WASM, with pinned SHA-256 verification and local caching in `~/.cache/gpu-a11y/<rev>/`:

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

## Verified v8.2 benchmarks

Scored by `pnpm eval` (`eval/run-eval.ts`), `pnpm eval:web` (`eval/real-web-1k.jsonl`, 1,000 held-out real-web elements across 137 sites), `pnpm eval:gold` (`eval/hard-gold-web.jsonl`, 1,089 blindly-graded zero-circularity elements across 23 live Chrome CDP sites and held-out web corpora), `eval/ood-eval.ts` (180 locked MIT/Apache-2.0 cases), `eval/deep-eval.ts`, `eval/webgpu-bench.mjs` (live Chrome AMD RDNA-4 WebGPU), and a 37,788-element strictly held-out real-web sweep (`Mind2Web` test splits, subject-disjoint `Reduced-A11y-CUA`, `WebSRC` `[700:]`):

| Metric | `v8.2-lite` (CPU, 1.43 MB gz ColBERT) | `v8-deep` (`bge-small-en-v1.5` ONNX `fp16`, th=0.85) |
| --- | --- | --- |
| Live Chrome WebGPU (AMD RDNA-4, 200 els) | 0.19 ms / el (`200/200` exact parity, `maxConfDiff = 0`) | **0.90 ms / el** (`180.4 ms` / 200 els, **110.9x** faster than WASM) |
| CPU runtime speed | 4.53 ms p50 / 5.12 ms p95 per 50 els (`6.97 ms / 50 els` on real-web-1k) | 7.19 ms / el CPU ONNX, 320 ms load |
| Weight size & parity | 1,431.6 KB gz (`7.18e-7` int8 logit diff) | 64.0 MB `fp16` (`5.60e-4` diff, `0.0` pad diff) / 66.4 MB `q8` (`6.03e-5` pad diff) |
| `wcag:AA` `accname` (166 rows) | **100.0% P / 83.3% R / 90.9% F1 / 0.00% FPR** | **98.6% P / 87.2% R / 92.5% F1 / 1.14% FPR** |
| `brand-and-context-traps` (46 rows) | **100.0% P / 92.6% R / 96.2% F1 / 0.00% FPR** | **100.0% P / 96.3% R / 98.1% F1 / 0.00% FPR** |
| `short-action-buttons` (36 rows) | **0.00% FPR (0 / 36)** | 2.78% FPR (1 / 36, down from 3 / 36 in v7) |
| `aria-label` / `aria-description` / `aria-live` | **100.0% P / 100.0% R / 0.00% FPR** (all 3) | uses `lite` (100% / 0% FPR) |
| External Zero-FPR: `w3c/aria-practices #ex1` | **0.00% FPR (0 / 498)** | 0.44% FPR (2 / 452) |
| External Zero-FPR: `cognium/a11y-bench` safe | **0.00% FPR (0 / 946)** | **0.00% FPR (0 / 933)** |
| Real-web 1,000-row benchmark (`pnpm eval:web`, 137 sites) | **100.0% P / 100.0% R / 100.0% F1 / 0.00% FPR** (`248` TP, `0` FP) | held-out reference |
| Blind `Hard-Gold-Web` (`pnpm eval:gold`, N=1,089, zero-circularity) | **72.5% P / 71.2% R / 71.8% F1 / 5.01% FPR** (`accname`: **72.7% F1**) | `accname`: 71.9% F1 / 7.18% FPR (`98.8%` agreement) |
| Locked OOD (`alfa` + `equal-access` + `alphagov` + `govuk` + `page-lang`, N=180) | **93.8% P / 93.8% R / 1.4% FPR** (`1` GOV.UK doc placeholder `"Hint text goes here"`) | catches `alphagov` brand-vs-src (`0.970`) |
| Open-web held-out sweep (37,788 real elements) | **`-79` FPs vs v8.0**, `0.06%` review rate, `0/37,788` href-rule FPs | clean `[URL]` gating on `<button>` |

See [docs/arch/model-card.md](docs/arch/model-card.md) for architecture details and dataset licensing.

## License

MIT
