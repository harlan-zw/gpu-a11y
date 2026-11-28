/**
 * Evaluate gpu-a11y against the 1,000-row stratified real-web benchmark (`eval/real-web-1k.jsonl`).
 *
 * Strictly held-out from all training splits (`Mind2Web` test splits, subject-disjoint
 * `Reduced-A11y-CUA`, `WebSRC [700:]`). Measures Precision, Recall, F1, FPR, and per-category
 * recall/FPR across real production website DOM elements (including hard real-web traps).
 *
 * Usage:
 *   node --experimental-strip-types eval/real-web-eval.ts
 */
import type { AuditOutcome } from '../src/types.ts'
import { readFileSync } from 'node:fs'
import { join, resolve } from 'node:path'
import {
  auditAccName,
  auditAriaDescription,
  auditAriaLabel,
  auditAriaLive,
  auditPageTitle,
} from '../src/index.ts'

const ROOT = resolve(import.meta.dirname, '..')
const DATA_PATH = join(ROOT, 'eval/real-web-1k.jsonl')

interface RealWebRow {
  id: string
  head: 'accname' | 'aria-label' | 'aria-description' | 'aria-live' | 'page-title'
  category: string
  site: string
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

function runRow(r: RealWebRow): AuditOutcome {
  if (r.head === 'accname')
    return auditAccName({ role: r.role as 'img' | 'link' | 'button' | 'heading' | 'input', accName: r.accName ?? '', context: r.context })
  if (r.head === 'aria-label')
    return auditAriaLabel({ role: r.role, ariaLabel: r.ariaLabel ?? '', placeholderOrHeading: r.placeholderOrHeading ?? '' })
  if (r.head === 'aria-description')
    return auditAriaDescription({ description: r.description ?? '', fieldLabel: r.fieldLabel ?? '' })
  if (r.head === 'aria-live')
    return auditAriaLive({ text: r.text ?? '', politeness: r.politeness ?? 'polite', role: r.role })
  return auditPageTitle(r.accName ?? '')
}

function main(): void {
  const gate = process.argv.includes('--gate')
  const rows = readFileSync(DATA_PATH, 'utf8')
    .split('\n')
    .filter(Boolean)
    .map(l => JSON.parse(l) as RealWebRow)

  const byCat = new Map<string, { tp: number, fp: number, fn: number, tn: number, rev: number, examples: string[] }>()
  let tp = 0
  let fp = 0
  let fn = 0
  let tn = 0
  let rev = 0

  const t0 = performance.now()
  for (const r of rows) {
    const o = runRow(r)
    const predFail = o.status === 'fail'
    if (o.status === 'review')
      rev++
    const cat = byCat.get(r.category) ?? { tp: 0, fp: 0, fn: 0, tn: 0, rev: 0, examples: [] }
    if (o.status === 'review')
      cat.rev++
    const label = r.accName ?? r.ariaLabel ?? r.description ?? r.text ?? ''
    if (predFail && r.expectedFail) {
      tp++
      cat.tp++
    }
    else if (predFail && !r.expectedFail) {
      fp++
      cat.fp++
      if (cat.examples.length < 3)
        cat.examples.push(`FP  [${r.role}] ${JSON.stringify(label.slice(0, 60))} (${o._tag === 'Flag' ? o.ruleId : ''})`)
    }
    else if (!predFail && r.expectedFail) {
      fn++
      cat.fn++
      if (cat.examples.length < 3)
        cat.examples.push(`MISS [${r.role}] ${JSON.stringify(label.slice(0, 60))}`)
    }
    else {
      tn++
      cat.tn++
    }
    byCat.set(r.category, cat)
  }
  const ms = performance.now() - t0

  const pct = (n: number): string => (n * 100).toFixed(2)
  const p = tp + fp > 0 ? tp / (tp + fp) : 1
  const rec = tp + fn > 0 ? tp / (tp + fn) : 1
  const f1 = p + rec > 0 ? (2 * p * rec) / (p + rec) : 0
  const fpr = fp + tn > 0 ? fp / (fp + tn) : 0

  console.log(`\n================ gpu-a11y REAL-WEB 1,000-ROW BENCHMARK ================`)
  console.log(`N=${rows.length} (pos=${tp + fn}, neg=${fp + tn}) | ${ms.toFixed(1)} ms (${(ms / rows.length * 50).toFixed(2)} ms / 50 els) | reviews=${rev}`)
  console.log(`OVERALL: P=${pct(p)}% | R=${pct(rec)}% | F1=${pct(f1)}% | FPR=${pct(fpr)}% (TP=${tp} FP=${fp} FN=${fn} TN=${tn})\n`)

  for (const [cat, s] of [...byCat.entries()].sort((a, b) => a[0].localeCompare(b[0]))) {
    const n = s.tp + s.fp + s.fn + s.tn
    const cp = s.tp + s.fp > 0 ? pct(s.tp / (s.tp + s.fp)) : '100.00'
    const cr = s.tp + s.fn > 0 ? pct(s.tp / (s.tp + s.fn)) : '100.00'
    const cfpr = s.fp + s.tn > 0 ? pct(s.fp / (s.fp + s.tn)) : '0.00'
    console.log(`  ${cat.padEnd(28)} N=${String(n).padStart(3)} | P=${cp.padStart(6)}% R=${cr.padStart(6)}% FPR=${cfpr.padStart(5)}% (TP=${s.tp} FP=${s.fp} FN=${s.fn} TN=${s.tn} rev=${s.rev})`)
    for (const ex of s.examples)
      console.log(`    ${ex}`)
  }

  if (gate) {
    const f1Pct = f1 * 100
    const fprPct = fpr * 100
    const ok = f1Pct >= 98.0 && fprPct <= 1.0
    console.log(`\nGate Verdict: ${ok ? 'PASS' : 'FAIL'} (F1=${f1Pct.toFixed(2)}% >= 98.0%, FPR=${fprPct.toFixed(2)}% <= 1.0%)`)
    if (!ok)
      process.exitCode = 1
  }
}

main()
