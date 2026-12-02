---
name: gpu-a11y
description: Audit HTML, Playwright pages, Vue SFCs, and JSX/TSX for semantic accessibility bugs with gpu-a11y. Use when a task mentions gpu-a11y, semantic alt text, icon descriptions, link or URL mismatches, aria-label role echoes, vague aria-describedby errors, assertive aria-live abuse, page lang mismatches, or piping HTML through curl into gpu-a11y.
---

# gpu-a11y

Local semantic accessibility auditor (1.6 MB gzipped int8 model on CPU, ~5 ms per 50 elements, optional WebGPU deep mode).
`gpu-a11y` finds semantic bugs that structural tools like `axe-core` miss: filename alt text, icon descriptions, link/URL mismatches, role echoes, vague error descriptions, abusive `role="alert"` banners, and page `lang` mismatches.

## CLI (URLs, piped HTML, or local files)

Audit any live URL directly, pipe HTML via stdin, or pass files and directories:

```bash
pnpm dlx gpu-a11y https://example.com
pnpm dlx gpu-a11y https://example.com --level a --ci
curl -sL https://example.com | pnpm exec gpu-a11y --json
pnpm exec gpu-a11y ./dist --ci
pnpm exec gpu-a11y ./dist --sarif > gpu-a11y.sarif
```

Options:

- `--json`: prints JSON with `files` and `summary` counts.
- `--sarif`: prints SARIF v2.1.0 with W3C `helpUri` links for GitHub code scanning.
- `--level <a|aa|all>`: filters findings by WCAG conformance level (`a`, `aa`, or `all`).
- `--ci`: exits with code 1 when `failed > 0`.
- `--strict`: with `--ci`, also fails on low-confidence `review` items.
- `--checks accname,aria-label`: runs a comma-separated subset of `accname`, `aria-label`, `aria-description`, `aria-live`.
- `--threshold 0.85`: overrides the ML fail threshold (`0` to `1`).
- `--rules-only`: runs deterministic rules without the ML model.

Use `--json` when parsing findings in an agent loop. Example JSON finding:

```json
{
  "summary": { "files": 1, "checked": 1, "failed": 1, "review": 0 },
  "files": [{ "file": "stdin", "report": { "findings": [{ "outcome": { "status": "fail", "defect": "visual-not-functional", "ruleId": "gpu-a11y/visual-icon" } }] } }]
}
```

## Node and Playwright APIs

Audit static HTML synchronously in Node:

```ts
import { auditHtml } from 'gpu-a11y'

const report = auditHtml(`
  <button><img src="/search.svg" alt="magnifying glass icon"></button>
  <a href="/"><img src="/logo.svg" alt="Banner Health"></a>
`)
console.log(report.failed, report.findings)
```

Audit a single element with a specialist function:

```ts
import {
  auditAccName,
  auditAriaDescription,
  auditAriaLabel,
  auditAriaLive,
} from 'gpu-a11y'

auditAccName({ role: 'img', accName: 'magnifying glass icon', context: { interactive: true } })
auditAriaLabel({ role: 'dialog', ariaLabel: 'Modal' })
auditAriaDescription({ description: 'Invalid input', fieldLabel: 'Email address' })
auditAriaLive({ text: 'Copied to clipboard', politeness: 'assertive', role: 'alert' })
```

Audit a live rendered Playwright page via Chrome's computed W3C Accessibility Tree (`Accessibility.getFullAXTree`):

```ts
import { auditPage } from 'gpu-a11y/chrome'

const report = await auditPage(page)
console.log(report.failed, report.findings)
```

## Linters and axe-core

ESLint 9+ flat config (Vue SFC and JSX/TSX):

```ts
import { gpuA11yEslint } from 'gpu-a11y/eslint'

export default [
  gpuA11yEslint({ severity: 'warn' }),
]
```

Oxlint (JSX/TSX):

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

Pair with `axe-core` for structural + semantic checks:

```ts
import axe from 'axe-core'
import { loadDefaultModelSync } from 'gpu-a11y'
import { createAxeSpec } from 'gpu-a11y/axe'

const loaded = loadDefaultModelSync()
if (loaded._tag === 'Ok')
  axe.configure(createAxeSpec({ model: loaded.value }))
```

## Fixing findings

Each finding in `report.findings` has `outcome._tag === 'Flag'` with `outcome.defect`, `outcome.ruleId`, `outcome.reason`, and `input.accName`:

- `filename-or-code`: replace filenames, URLs, camelCase, or template tokens with human purpose.
- `visual-not-functional`: on interactive icons, describe the action (`Search`) instead of the graphic (`magnifying glass icon`).
- `generic-placeholder` / `ambiguous-in-context`: write specific link or button labels (`View pricing` instead of `Click here`).
- `redundant-with-context`: set `alt=""` on decorative images that repeat adjacent text.
- `role-echo-in-label` / `meaningless-landmark-or-dialog`: drop redundant role words (`Main` instead of `Main navigation` on a `nav` landmark).
- `paraphrased-label-echo` / `vague-error-or-filler`: explain how to fix the error instead of repeating the field name or writing `Invalid input`.
- `assertive-abuse` / `context-free-status`: use `role="status"` or `aria-live="polite"` for routine toasts and name what changed.

## Traps

- **`curl | gpu-a11y` reads raw HTML only.** For client-rendered SPAs or computed ARIA trees, use `auditPage(page)` from `gpu-a11y/chrome`.
- **Structural WCAG checks need `axe-core`.** `gpu-a11y` audits semantics; it does not check color contrast, missing `alt`, or heading levels.
- **Non-Latin text skips the English neural model.** Deterministic rules still run on all scripts, while the English neural head passes non-Latin strings to avoid false positives.
- **Browser bundles import `gpu-a11y/browser`.** Load weights over HTTP with `loadModelFromUrl('/weights', { backend: 'auto' })`.
- **Deep WebGPU mode is optional.** `gpu-a11y/deep` requires optional peer `@huggingface/transformers` and local ONNX weights from `gpu-a11y download-deep`.
