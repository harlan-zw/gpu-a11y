# gpu-a11y

Local semantic accessibility auditor. Runs in ~1 ms on CPU by default with a 441 KB int8 model, plus an optional WebGPU compute backend.

`axe-core` catches missing attributes. `gpu-a11y` catches bad accessible names that pass every automated checker: icon descriptions like `"magnifying glass icon"` on buttons, paraphrased caption repetition, filenames, and AI-slop alt text.

## Why

- **Zero dependencies**: pure TypeScript, works in Node, browsers, Workers, Playwright, ESLint, and Oxlint.
- **CPU by default, optional WebGPU**: ~1.03 ms per 50-element page on single-thread Node CPU; WebGPU WGSL compute available for large browser batches.
- **High precision**: combines deterministic DOM rules (Layer 1) with a distilled 441 KB int8 `Model2Vec + Char Hash MLP` (Layer 2).
- **No brand traps**: passes real brand and action labels (`"Banner Health"`, `"ClickUp"`, `"Delete invoice"`) with 0.0% false positives on our trap suite.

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
import { auditAccName, auditHtml } from 'gpu-a11y'

const single = auditAccName({
  role: 'img',
  accName: 'magnifying glass icon',
  context: { interactive: true },
})
// { _tag: 'Flag', status: 'fail', defect: 'visual-not-functional', confidence: 0.99, ... }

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
    "gpu-a11y/semantic-accname": "warn"
  }
}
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

## Benchmarks

Measured on 385 held-out samples across four suites (`w3c-act`, `accessguru`, `mozilla-alt`, `brand-and-context-traps`):

| Metric | Value |
| --- | --- |
| Gzipped weight payload | 440.7 KB |
| Inference speed (50 elements, Node CPU) | 1.03 ms |
| PyTorch int8 numerical parity | 4.99e-7 max prob diff |
| Overall precision / FPR (`threshold = 0.85`) | 93.9% P / 1.1% FPR |
| Brand & context traps (46 cases) | 94.1% F1 / 100% P / 0.0% FPR |
| Visual-not-functional icons (10 cases) | 10 / 10 |
| Mozilla clean photos (202 cases) | 0.0% FPR |

See [docs/arch/model-card.md](docs/arch/model-card.md) for architecture details and dataset licensing.

## License

MIT
