<h1>gpu-a11y</h1>

[![npm version](https://img.shields.io/npm/v/gpu-a11y?color=yellow)](https://npmjs.com/package/gpu-a11y)
[![license](https://img.shields.io/github/license/harlan-zw/gpu-a11y?color=yellow)](https://github.com/harlan-zw/gpu-a11y/blob/main/LICENSE)

> 🔍 Catch the semantic accessibility bugs `axe-core` misses, locally in milliseconds.

<p align="center">
<table>
<tbody>
<td align="center">
<sub>Made possible by my <a href="https://github.com/sponsors/harlan-zw">Sponsor Program 💖</a><br> Follow me <a href="https://twitter.com/harlan_zw">@harlan_zw</a> 🐦 • Join <a href="https://discord.gg/275MBUBvgP">Discord</a> for help</sub><br>
</td>
</tbody>
</table>
</p>

`axe-core` checks structure: does an `<img>` have `alt`, does a `<button>` have a name.
It passes broken semantics like `alt="IMG_4821.jpg"`, `aria-label="magnifying glass icon"`, `<a href="/privacy">Terms of Service</a>`, `<nav aria-label="Main navigation">`, and `role="alert"` cookie banners.

`gpu-a11y` runs a 1.4 MB local int8 model on CPU in ~5 ms per page (optional WebGPU deep mode), with zero API keys and zero cloud calls.

## Features

- 🔍 **Semantic defect coverage:** Catches bad alt text, visual icon descriptions, link/URL mismatches, ARIA role echoes, vague error messages, and abusive `role="alert"` banners.
- ⚡ **5 ms per page, 100% local:** 1.43 MB gzipped int8 model on CPU by default (`4.73 ms` p50 per 50 elements), with zero network calls.
- 📈 **Beats 27B zero-shot LLMs on blind web evals:** `89.0%` vs `65.2%` F1 on unseen Tranco domains (`22,000x` faster, `5.4x` lower calibration error).
- 🛡️ **Zero-noise defaults:** `0.40%` FPR on W3C ARIA Practices (`2 / 498`) and `0.11%` FPR on Cognium safe suites (`1 / 946`).
- 🎮 **Optional WebGPU deep mode:** Escalate hard cases to a local ONNX cross-encoder (`0.90 ms/el` on AMD RDNA-4 WebGPU, `110x` faster than WASM; requires local `GPU_A11Y_MODEL_PATH`).
- 🧩 **Works everywhere:** Unix-pipe CLI (`--json`, `--ci`, `--sarif`), ESLint 9+, Oxlint, Playwright/Chrome CDP, and `axe-core`.
- 🌍 **16-language page check:** Flags `<html lang>` mismatches against actual page prose.

## Install

```bash
pnpm add -D gpu-a11y
```

## Quick start

### CLI

Pipe any URL or local HTML file into `gpu-a11y`, or pass files and directories:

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

### Live Chrome / Playwright (`gpu-a11y/chrome`)

Reads Chrome's computed W3C Accessibility Tree (`Accessibility.getFullAXTree`), table `<th>` headers, and page duplicate counts:

```ts
import { auditPage } from 'gpu-a11y/chrome'

const report = await auditPage(page)
console.log(report.failed, report.findings)
```

<details>
<summary><b>ESLint 9+ (Vue SFC + JSX/TSX)</b></summary>

```ts
import { gpuA11yEslint } from 'gpu-a11y/eslint'

export default [
  gpuA11yEslint({ severity: 'warn' }),
]
```

</details>

<details>
<summary><b>Oxlint (JSX/TSX)</b></summary>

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

</details>

<details>
<summary><b>axe-core add-on</b></summary>

```ts
import axe from 'axe-core'
import { loadDefaultModelSync } from 'gpu-a11y'
import { createAxeSpec } from 'gpu-a11y/axe'

const loaded = loadDefaultModelSync()
if (loaded._tag === 'Ok')
  axe.configure(createAxeSpec({ model: loaded.value }))
```

</details>

<details>
<summary><b>Tier-2 Deep WebGPU Cascade (<code>gpu-a11y/deep</code>)</b></summary>

Runs `lite` specialists (`aria-label`, `aria-description`, `aria-live`) in under 5 ms and escalates unresolved `accname` nodes to a dedicated local ONNX cross-encoder via optional peer `@huggingface/transformers` (set `GPU_A11Y_MODEL_PATH` to your local ONNX export). Defaults to native `fp16` on WebGPU (`0.90 ms/el` on AMD RDNA-4 Chrome) and `MatMul-q8` on CPU/WASM, with pinned SHA-256 verification and local caching in `~/.cache/gpu-a11y/<rev>/`:

```ts
import { createDeepAuditor } from 'gpu-a11y/deep'

const auditor = await createDeepAuditor({
  modelPath: process.env.GPU_A11Y_MODEL_PATH,
  device: 'auto',
  failThreshold: 0.85,
})
const report = await auditor.auditPage(page)
```

</details>

<details>
<summary><b>Browser &amp; optional WebGPU (<code>gpu-a11y/browser</code>)</b></summary>

```ts
import { createWebGpuAuditor, loadModelFromUrl } from 'gpu-a11y/browser'

const loaded = await loadModelFromUrl('/weights', { backend: 'auto' })
if (loaded._tag === 'Ok' && loaded.value.backend === 'webgpu') {
  const auditor = createWebGpuAuditor(loaded.value)
  const report = await auditor.auditDocument(document)
  auditor.dispose()
}
```

</details>

## Benchmarks (`v9.0-lite`)

All training splits and eval suites enforce strict 0% domain overlap (`10,035` Tranco train domains vs `10,081` held-out eval domains; 100% MIT, Apache-2.0, CC-BY-4.0, and CC0-1.0 training sources).
Blind eval labels were audited on a 200-item stratified English sample by an independent cross-vendor judge (Codex): `89.5%` agreement, Cohen's $\kappa = 0.79$.

### Head-to-head vs zero-shot LLMs (English OOD, 1,000-resample 95% CI)

Reproducible via `pnpm eval:ml`:

| System | Size / Hardware | `Tranco-10k Gold` (`N=877`, 1,111 domains) | `Hard-Gold-Web` (`N=1,078`, 23 CDP + held-out) | `ECE(15)` (Hard-Gold) | Latency / el |
| --- | --- | --- | --- | --- | --- |
| **`gpu-a11y v9.0-lite` (hybrid)** | **1.43 MB gz (CPU)** | **89.0% F1** `[86.0, 91.6]` · 6.41% FPR | **85.5% F1** `[81.0, 89.5]` · 2.63% FPR | **0.0269** | **0.09 to 0.12 ms** |
| `gpu-a11y` (rules only) | deterministic (CPU) | 88.2% F1 `[85.2, 90.9]` · 6.41% FPR | 82.8% F1 `[77.9, 87.0]` · 2.30% FPR | 0.1096 | 0.01 ms |
| `gpu-a11y v9.0-lite` (model only, 0 rules) | 1.43 MB gz (CPU) | 61.2% F1 `[55.9, 66.7]` · 2.60% FPR | **64.2% F1** `[57.4, 70.9]` · **1.75% FPR** | 0.0540 | 0.28 ms |
| `Qwen3.5-9B` (zero-shot) | 6.6 GB (RDNA-4 GPU) | 62.1% F1 `[57.0, 67.0]` · 11.96% FPR | 43.8% F1 `[36.7, 50.6]` · 8.00% FPR | 0.1596 | 810 to 817 ms |
| `Qwen3.6-27B` (zero-shot) | 17.4 GB (RDNA-4 GPU) | 65.2% F1 `[60.4, 70.2]` · 6.41% FPR | 51.9% F1 `[44.8, 58.9]` · 4.93% FPR | 0.1271 | 1,678 to 2,217 ms |

### Full suite scorecard (`pnpm eval --gate`, `eval:web`, `eval:gold`, `eval:10k`)

| Suite | `v9.0-lite` (CPU, 1.43 MB gz) | Target / Notes |
| --- | --- | --- |
| Weight size & int8 parity | `1,433.9 KB` gz (`1.24e-6` logit diff) | `<= 5,120 KB`, `< 1e-3` |
| CPU speed (50 elements) | `4.73 ms` p50 / `5.70 ms` p95 | `<= 100 ms` p95 |
| Live Chrome WebGPU (AMD RDNA-4, 200 els) | `0.23 ms/el` (`200/200` exact parity, `maxConfDiff=0`) | `eval/webgpu-bench.mjs` |
| Calibration (`eval_accname`) | `ECE(15)=0.0775` · `Recall@1%FPR=80.77%` | `<= 0.08`, `>= 50%` |
| `wcag:AA` `accname` (`N=166`) | **100.0% P / 78.2% R / 87.8% F1 / 0.00% FPR** | `0` FPs |
| `brand-and-context-traps` (`N=46`) | **100.0% P / 85.2% R / 92.0% F1 / 0.00% FPR** | `>= 92%` F1, `0%` FPR |
| `short-action-buttons` (`N=36`) | **0.00% FPR (0 / 36)** | `0%` FPR |
| `aria-label` / `aria-description` / `aria-live` | **100.0% / 97.9% / 100.0% F1** | `0% / 0% / 0%` FPR |
| External `w3c/aria-practices #ex1` (`498` els) | **0.40% FPR (2 / 498)** | `<= 1.0%` FPR |
| External `cognium/a11y-bench` safe (`946` els) | **0.11% FPR (1 / 946)** | `<= 1.0%` FPR |
| Held-out `real-web-1k` (`137` sites, `N=1,000`) | **99.6% P / 99.6% R / 99.6% F1 / 0.13% FPR** | `1` FP, `1` FN |
| Blind `Hard-Gold-Web` (all scripts, `N=1,089`) | **85.8% P / 85.3% R / 85.6% F1 / 2.61% FPR** | 23 live CDP + held-out |
| Untouched `Tranco-10k Gold v2` (all scripts, `N=1,200`) | **88.1% P / 89.5% R / 88.6% F1 / 5.31% FPR** | 1,111 unseen domains |

See [docs/arch/model-card.md](docs/arch/model-card.md) for architecture details, per-head calibration, and dataset licensing.

## License

MIT
