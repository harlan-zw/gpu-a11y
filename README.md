# gpu-a11y

> Catch the accessibility bugs `axe-core` misses, locally in milliseconds.

`axe-core` checks structure: does an `<img>` have `alt`, does a `<button>` have a name. It passes bad semantics like `alt="IMG_4821.jpg"`, `aria-label="magnifying glass icon"`, `<a href="/privacy">Terms of Service</a>`, `<nav aria-label="Main navigation">`, and `role="alert"` cookie banners.

`gpu-a11y` runs a 1.4 MB local model on CPU in ~5 ms per page (optional WebGPU deep mode), with zero API keys and zero cloud calls.

## Features

- 🔍 **Catches semantic bugs:** Bad alt text, icon descriptions, link/URL mismatches, role echoes, vague errors, and abusive `role="alert"` banners.
- ⚡ **~5 ms per page, 100% local:** 1.4 MB model on CPU by default. Zero API keys, zero cloud calls.
- 🎮 **Optional WebGPU deep mode:** Escalate hard cases to a local ONNX cross-encoder (110x faster than WASM).
- 🛡️ **Zero-noise defaults:** Under 0.5% FPR on W3C ARIA Practices and Cognium safe suites.
- 🌐 **10,000+ real sites:** Trained on 10,035 Tranco websites and scored on 10,081 separate held-out sites (1.35M elements) with MIT/Apache-2.0 data.
- 🧩 **Works everywhere:** CLI (`--ci`, `--sarif`), ESLint, Oxlint, Playwright/Chrome CDP, and `axe-core`.
- 🌍 **16-language checks:** Catches `<html lang>` mismatches against actual page prose.

## Install

```bash
pnpm add -D gpu-a11y
```

## Quick start

### CLI

Pipe any page or local HTML into `gpu-a11y`, or pass files and directories:

```bash
curl -sL https://example.com | pnpm exec gpu-a11y
curl -sL https://example.com | pnpm exec gpu-a11y --json --ci
pnpm exec gpu-a11y ./dist --ci
pnpm exec gpu-a11y ./dist --sarif > gpu-a11y.sarif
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

## Verified v8.3 benchmarks

Scored by `pnpm eval` (`eval/run-eval.ts`), `pnpm eval:web` (`eval/real-web-1k.jsonl`, 1,000 held-out elements across 137 sites), `pnpm eval:gold` (`eval/hard-gold-web.jsonl`, 1,089 blindly-graded elements across 23 live Chrome CDP sites + held-out corpora), `pnpm eval:10k` (`eval/tranco-10k-gold.jsonl`, 1,200 untouched blindly-graded elements across 1,111 held-out Tranco domains), and a full **20,116-site Common Crawl `CC-MAIN-2026-47` ∩ Tranco Top-1M split** (`10,035` train / `10,081` strictly held-out eval, `1,345,092` eval DOM elements audited in `158.1 s` CPU = `8,507 els/s`):

| Metric | `v8.3-lite` (CPU, 1.43 MB gz ColBERT) | `v8-deep` (`bge-small-en-v1.5` ONNX `fp16`, th=0.85) |
| --- | --- | --- |
| Live Chrome WebGPU (AMD RDNA-4, 200 els) | 0.19 ms / el (`200/200` exact parity) | **0.90 ms / el** (`180.4 ms` / 200 els, **110.9x** vs WASM) |
| CPU runtime speed | 4.5–5.2 ms p50 per 50 els (`8,507 els/s` across 10,081 sites) | 7.19 ms / el CPU ONNX, 320 ms load |
| Weight size & parity | 1,430.2 KB gz (`8.97e-7` int8 logit diff, `ECE=0.0775`) | 64.0 MB `fp16` / 66.4 MB `q8` |
| `wcag:AA` `accname` (166 rows) | **100.0% P / 78.2% R / 87.8% F1 / 0.00% FPR** | **98.6% P / 87.2% R / 92.5% F1 / 1.14% FPR** |
| `brand-and-context-traps` (46 rows) | **100.0% P / 85.2% R / 92.0% F1 / 0.00% FPR** | **100.0% P / 96.3% R / 98.1% F1 / 0.00% FPR** |
| `short-action-buttons` (36 rows) | **0.00% FPR (0 / 36)** | 2.78% FPR (1 / 36) |
| `aria-label` / `aria-description` / `aria-live` | **99.1% / 100.0% / 99.0% F1** | uses `lite` |
| External Zero-FPR: `w3c/aria-practices #ex1` | **0.40% FPR (2 / 498)** | 0.44% FPR (2 / 452) |
| External Zero-FPR: `cognium/a11y-bench` safe | **0.21% FPR (2 / 946)** | **0.00% FPR (0 / 933)** |
| Real-web 1,000-row benchmark (`pnpm eval:web`, 137 sites) | **99.2% P / 99.6% R / 99.4% F1 / 0.27% FPR** | held-out reference |
| Blind `Hard-Gold-Web` (`pnpm eval:gold`, N=1,089) | **86.5% P / 82.9% R / 84.7% F1 / 2.39% FPR** | `accname`: 71.9% F1 (`v8.2` baseline) |
| Untouched `Tranco-10k Gold v2` (`pnpm eval:10k`, 1,111 domains, N=1,200) | **86.9% P / 89.3% R / 88.1% F1** (`0` neural `accname` FPs) | n/a |
| Held-out 10,081 Tranco sites (`1,345,092` elements) | **158.1 s CPU (`8,507 els/s`)**, `78.8%` of sites flagged | n/a |

See [docs/arch/model-card.md](docs/arch/model-card.md) for architecture details and dataset licensing.

## License

MIT
