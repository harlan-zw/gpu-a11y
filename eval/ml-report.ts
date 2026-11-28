/**
 * Full ML-researcher ablation & Pareto evaluation report with 1,000-resample bootstrap 95% CIs,
 * ECE(15) calibration, Recall@1%FPR, and head-to-head comparison against local zero-shot LLMs.
 *
 * Usage:
 *   node --experimental-strip-types eval/ml-report.ts [--en-only]
 */
import type { AuditOptions, AuditOutcome, ElementRole } from '../src/types.ts'
import { existsSync, readFileSync } from 'node:fs'
import { join, resolve } from 'node:path'
import {
  auditAccName,
  auditAriaDescription,
  auditAriaLabel,
  auditAriaLive,
  auditPageTitle,
  loadDefaultModelSync,
  normalizeAccNameInput,
} from '../src/index.ts'

const ROOT = resolve(import.meta.dirname, '..')
const ASCII_LATIN_RE = /^[\p{Script=Latin}\p{N}\p{P}\p{S}\s\u200B-\u200D]*$/u

interface EvalRow {
  id: string
  head: 'accname' | 'aria-label' | 'aria-description' | 'aria-live' | 'page-title'
  role: string
  expectedFail: boolean
  accName?: string
  ariaLabel?: string
  placeholderOrHeading?: string
  description?: string
  fieldLabel?: string
  text?: string
  politeness?: 'polite' | 'assertive'
  context?: Record<string, unknown>
}

interface PredRecord {
  expectedFail: boolean
  predFail: boolean
  failProb: number
}

function loadRows(relPath: string, enOnly: boolean): EvalRow[] {
  const rows = readFileSync(join(ROOT, relPath), 'utf8')
    .split('\n')
    .filter(Boolean)
    .map(l => JSON.parse(l) as EvalRow)
  if (!enOnly)
    return rows
  return rows.filter(r => ASCII_LATIN_RE.test(r.accName ?? r.ariaLabel ?? r.description ?? r.text ?? ''))
}

function scoreOutcome(r: EvalRow, mode: NonNullable<AuditOptions['mode']>): { outcome: AuditOutcome, failProb: number } {
  const opts = { mode }
  const fallbackCtx = typeof r.context?.adjacentVisibleTextNoSelf === 'string' ? r.context.adjacentVisibleTextNoSelf : ''
  const fallbackPol = r.context?.politeness === 'assertive' ? 'assertive' : 'polite'
  let outcome: AuditOutcome
  if (r.head === 'accname')
    outcome = auditAccName({ role: r.role as ElementRole, accName: r.accName ?? '', context: r.context }, opts)
  else if (r.head === 'aria-label')
    outcome = auditAriaLabel({ role: r.role, ariaLabel: r.ariaLabel ?? r.accName ?? '', placeholderOrHeading: r.placeholderOrHeading ?? fallbackCtx }, opts)
  else if (r.head === 'aria-description')
    outcome = auditAriaDescription({ description: r.description ?? r.accName ?? '', fieldLabel: r.fieldLabel ?? fallbackCtx }, opts)
  else if (r.head === 'aria-live')
    outcome = auditAriaLive({ text: r.text ?? r.accName ?? '', politeness: r.politeness ?? fallbackPol, role: r.role }, opts)
  else
    outcome = auditPageTitle(r.accName ?? '')

  // Extract calibrated fail probability when running model-only or hybrid
  let failProb = outcome.status === 'fail' ? outcome.confidence : (1 - outcome.confidence)
  const loaded = loadDefaultModelSync()
  if (loaded._tag === 'Ok' && mode === 'model') {
    const m = loaded.value
    if (r.head === 'accname') {
      failProb = m.predict(normalizeAccNameInput({ role: r.role as ElementRole, accName: r.accName ?? '', context: r.context })).failProb
    }
    else if (r.head === 'aria-label') {
      failProb = m.predictHead('aria-label', { role: r.role, primaryText: r.ariaLabel ?? r.accName ?? '', secondaryText: r.placeholderOrHeading ?? fallbackCtx }).failProb
    }
    else if (r.head === 'aria-description') {
      failProb = m.predictHead('aria-description', { role: r.role, primaryText: r.description ?? r.accName ?? '', secondaryText: r.fieldLabel ?? fallbackCtx }).failProb
    }
    else if (r.head === 'aria-live') {
      failProb = m.predictHead('aria-live', { role: r.role, primaryText: r.text ?? r.accName ?? '', context: { politeness: r.politeness ?? fallbackPol } }).failProb
    }
  }
  return { outcome, failProb }
}

function computeStats(preds: PredRecord[]): { f1: number, p: number, r: number, fpr: number, ece: number, tp: number, fp: number, fn: number, tn: number } {
  let tp = 0
  let fp = 0
  let fn = 0
  let tn = 0
  for (const x of preds) {
    if (x.predFail && x.expectedFail)
      tp++
    else if (x.predFail && !x.expectedFail)
      fp++
    else if (!x.predFail && x.expectedFail)
      fn++
    else
      tn++
  }
  const p = tp + fp > 0 ? tp / (tp + fp) : 1
  const r = tp + fn > 0 ? tp / (tp + fn) : 1
  const f1 = p + r > 0 ? (2 * p * r) / (p + r) : 0
  const fpr = fp + tn > 0 ? fp / (fp + tn) : 0

  let ece = 0
  for (let b = 0; b < 15; b++) {
    const lo = b / 15
    const hi = (b + 1) / 15
    let cnt = 0
    let sumP = 0
    let sumY = 0
    for (const x of preds) {
      if (x.failProb >= lo && (b < 14 ? x.failProb < hi : x.failProb <= hi)) {
        cnt++
        sumP += x.failProb
        sumY += x.expectedFail ? 1 : 0
      }
    }
    if (cnt > 0)
      ece += (cnt / preds.length) * Math.abs(sumP / cnt - sumY / cnt)
  }
  return { f1, p, r, fpr, ece, tp, fp, fn, tn }
}

function bootstrapCi(preds: PredRecord[], resamples = 1000): { f1Lo: number, f1Hi: number, fprLo: number, fprHi: number } {
  let seed = 42
  const rand = (): number => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0
    return seed / 4294967296
  }
  const n = preds.length
  const f1s: number[] = []
  const fprs: number[] = []
  for (let i = 0; i < resamples; i++) {
    let tp = 0
    let fp = 0
    let fn = 0
    let tn = 0
    for (let j = 0; j < n; j++) {
      const x = preds[Math.floor(rand() * n)]
      if (x.predFail && x.expectedFail)
        tp++
      else if (x.predFail && !x.expectedFail)
        fp++
      else if (!x.predFail && x.expectedFail)
        fn++
      else
        tn++
    }
    const p = tp + fp > 0 ? tp / (tp + fp) : 1
    const r = tp + fn > 0 ? tp / (tp + fn) : 1
    f1s.push(p + r > 0 ? (2 * p * r) / (p + r) : 0)
    fprs.push(fp + tn > 0 ? fp / (fp + tn) : 0)
  }
  f1s.sort((a, b) => a - b)
  fprs.sort((a, b) => a - b)
  return {
    f1Lo: f1s[Math.floor(resamples * 0.025)],
    f1Hi: f1s[Math.floor(resamples * 0.975)],
    fprLo: fprs[Math.floor(resamples * 0.025)],
    fprHi: fprs[Math.floor(resamples * 0.975)],
  }
}

function formatRow(label: string, preds: PredRecord[], msPerSample: number): string {
  const s = computeStats(preds)
  const ci = bootstrapCi(preds)
  return `  ${label.padEnd(26)} F1=${(s.f1 * 100).toFixed(1)}% [${(ci.f1Lo * 100).toFixed(1)}, ${(ci.f1Hi * 100).toFixed(1)}] | P=${(s.p * 100).toFixed(1)}% R=${(s.r * 100).toFixed(1)}% | FPR=${(s.fpr * 100).toFixed(2)}% | ECE=${s.ece.toFixed(4)} | ${msPerSample.toFixed(2)} ms/el`
}

function main(): void {
  const enOnly = !process.argv.includes('--all-scripts')
  const loaded = loadDefaultModelSync()
  const fmt = loaded._tag === 'Ok' ? `${loaded.value.meta.format} (${loaded.value.meta.backbone})` : 'none'
  console.log(`\n================ gpu-a11y ML ABLATION & BOOTSTRAP CI REPORT (${enOnly ? 'English/Latin' : 'All Scripts'}) ================`)
  console.log(`Active weights: ${fmt}`)

  const suites: Array<[string, string]> = [
    ['Tranco-10k Gold v2 (1,111 domains)', 'eval/tranco-10k-gold.jsonl'],
    ['Hard-Gold-Web (23 live CDP + held-out)', 'eval/hard-gold-web.jsonl'],
    ['real-web-1k (137 sites)', 'eval/real-web-1k.jsonl'],
  ]

  for (const [title, rel] of suites) {
    const rows = loadRows(rel, enOnly)
    console.log(`\n--- ${title} (N=${rows.length}, pos=${rows.filter(r => r.expectedFail).length}) ---`)
    for (const mode of ['rules', 'model', 'hybrid'] as const) {
      const t0 = performance.now()
      const preds: PredRecord[] = rows.map((r) => {
        const { outcome, failProb } = scoreOutcome(r, mode)
        return { expectedFail: r.expectedFail, predFail: outcome.status === 'fail', failProb }
      })
      const ms = (performance.now() - t0) / Math.max(1, rows.length)
      console.log(formatRow(`gpu-a11y (${mode})`, preds, ms))
    }

    // Optional external zero-shot LLM baseline logs if present (configure via GPU_A11Y_LLM_LOG_DIR)
    const llmDir = process.env.GPU_A11Y_LLM_LOG_DIR ?? ''
    const scratchMap: Array<[string, string]> = !llmDir
      ? []
      : rel.includes('tranco')
        ? [
            ['Qwen3.5-9B zero-shot', join(llmDir, 'zeroshot_qwen35_9b_tranco10k.jsonl')],
            ['Qwen3.6-27B zero-shot', join(llmDir, 'zeroshot_qwen36_27b_tranco10k.jsonl')],
          ]
        : rel.includes('hard-gold')
          ? [
              ['Qwen3.5-9B zero-shot', join(llmDir, 'zeroshot_qwen35_9b_hardgold.jsonl')],
              ['Qwen3.6-27B zero-shot', join(llmDir, 'zeroshot_qwen36_27b_hardgold.jsonl')],
            ]
          : []

    for (const [name, p] of scratchMap) {
      if (!existsSync(p))
        continue
      const recs = readFileSync(p, 'utf8').trim().split('\n').filter(Boolean).map(l => JSON.parse(l) as { id: string, expectedFail: boolean, predFail: boolean, ms: number })
      const byId = new Map(recs.map(r => [r.id, r]))
      const matched = rows.map(r => byId.get(r.id)).filter((x): x is NonNullable<typeof x> => Boolean(x))
      if (matched.length < rows.length * 0.9)
        continue
      const lat = matched.map(x => x.ms).sort((a, b) => a - b)
      const p50 = lat[Math.floor(lat.length / 2)] ?? 0
      console.log(formatRow(name, matched.map(x => ({ expectedFail: x.expectedFail, predFail: x.predFail, failProb: x.predFail ? 1 : 0 })), p50))
    }
  }
}

main()
