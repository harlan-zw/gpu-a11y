/**
 * Evaluate gpu-a11y against the zero-circularity blind Gold Eval (`eval/hard-gold-web.jsonl`).
 *
 * Strictly EVAL-ONLY: rows were blindly graded by an independent frontier LLM (`gemini-3.8-flash`)
 * without seeing any `gpu-a11y` predictions, across live Chrome CDP elements from 23 stratified
 * public websites and unseen held-out real-web corpus elements disjoint from `eval/real-web-1k.jsonl`.
 *
 * Usage:
 *   node --experimental-strip-types eval/hard-gold-eval.ts [--deep]
 */
import type { AuditOutcome, ElementRole } from '../src/types.ts'
import { existsSync, readFileSync } from 'node:fs'
import { join, resolve } from 'node:path'
import { createDeepAuditor, createUnifiedAuditor, isEnglishText } from '../src/deep.ts'
import {
  auditAccName,
  auditAriaDescription,
  auditAriaLabel,
  auditAriaLive,
  auditPageTitle,
  normalizeAccNameInput,
} from '../src/index.ts'

const ROOT = resolve(import.meta.dirname, '..')
const DEFAULT_DATA_PATH = join(ROOT, 'eval/hard-gold-web.jsonl')
const TRANCO_DATA_PATH = join(ROOT, 'eval/tranco-10k-gold.jsonl')
const DEEP_DIR = process.env.GPU_A11Y_MODEL_PATH ?? ''

interface HardGoldRow {
  id: string
  source: 'live-cdp' | 'heldout-37k'
  tier?: string
  site: string
  head: 'accname' | 'aria-label' | 'aria-description' | 'aria-live' | 'page-title'
  role: string
  expectedFail: boolean
  judgeDefect: string
  judgeReason: string
  judgeModel: string
  accName?: string
  ariaLabel?: string
  placeholderOrHeading?: string
  description?: string
  fieldLabel?: string
  text?: string
  politeness?: 'polite' | 'assertive'
  context?: Record<string, unknown>
}

interface Metrics {
  tp: number
  fp: number
  fn: number
  tn: number
  rev: number
}

function emptyMetrics(): Metrics {
  return { tp: 0, fp: 0, fn: 0, tn: 0, rev: 0 }
}

function recordMetric(m: Metrics, predFail: boolean, expectedFail: boolean, isReview: boolean): void {
  if (isReview)
    m.rev++
  if (predFail && expectedFail)
    m.tp++
  else if (predFail && !expectedFail)
    m.fp++
  else if (!predFail && expectedFail)
    m.fn++
  else
    m.tn++
}

function formatLine(label: string, m: Metrics): string {
  const n = m.tp + m.fp + m.fn + m.tn
  const pct = (a: number, b: number): string => (b > 0 ? (a / b * 100).toFixed(2) : '100.00')
  const p = m.tp + m.fp > 0 ? m.tp / (m.tp + m.fp) : 1
  const r = m.tp + m.fn > 0 ? m.tp / (m.tp + m.fn) : 1
  const f1 = p + r > 0 ? (2 * p * r) / (p + r) : 0
  return `  ${label.padEnd(24)} N=${String(n).padStart(4)} | P=${pct(m.tp, m.tp + m.fp).padStart(6)}% R=${pct(m.tp, m.tp + m.fn).padStart(6)}% F1=${(f1 * 100).toFixed(2).padStart(6)}% FPR=${pct(m.fp, m.fp + m.tn).padStart(5)}% (TP=${m.tp} FP=${m.fp} FN=${m.fn} TN=${m.tn} rev=${m.rev})`
}

function runLite(r: HardGoldRow): AuditOutcome {
  if (r.head === 'accname')
    return auditAccName({ role: r.role as ElementRole, accName: r.accName ?? '', context: r.context })
  if (r.head === 'aria-label') {
    const fallbackCtx = typeof r.context?.adjacentVisibleTextNoSelf === 'string' ? r.context.adjacentVisibleTextNoSelf : ''
    return auditAriaLabel({ role: r.role, ariaLabel: r.ariaLabel ?? r.accName ?? '', placeholderOrHeading: r.placeholderOrHeading ?? fallbackCtx })
  }
  if (r.head === 'aria-description') {
    const fallbackCtx = typeof r.context?.adjacentVisibleTextNoSelf === 'string' ? r.context.adjacentVisibleTextNoSelf : ''
    return auditAriaDescription({ description: r.description ?? r.accName ?? '', fieldLabel: r.fieldLabel ?? fallbackCtx })
  }
  if (r.head === 'aria-live') {
    const fallbackPol = r.context?.politeness === 'assertive' ? 'assertive' : 'polite'
    return auditAriaLive({ text: r.text ?? r.accName ?? '', politeness: r.politeness ?? fallbackPol, role: r.role })
  }
  return auditPageTitle(r.accName ?? '')
}

async function main(): Promise<void> {
  const runDeep = process.argv.includes('--deep')
  const runV11 = process.argv.includes('--v11')
  const v11Hybrid = process.argv.includes('--hybrid')
  const v11DtypeArgIdx = process.argv.indexOf('--dtype')
  const v11Dtype = (v11DtypeArgIdx !== -1 ? process.argv[v11DtypeArgIdx + 1] : 'fp16') as 'fp16' | 'q4' | 'q8' | 'fp32'
  const useTranco = process.argv.includes('--tranco')
  const gate = process.argv.includes('--gate')
  const dataPath = useTranco ? TRANCO_DATA_PATH : DEFAULT_DATA_PATH
  const title = useTranco ? 'TRANCO-10K GOLD v2 (1,111 DOMAINS, ZERO-CIRCULARITY)' : 'HARD-GOLD-WEB (ZERO-CIRCULARITY)'
  const rows = readFileSync(dataPath, 'utf8')
    .split('\n')
    .filter(Boolean)
    .map(l => JSON.parse(l) as HardGoldRow)

  const overall = emptyMetrics()
  const bySource = new Map<string, Metrics>()
  const byHead = new Map<string, Metrics>()
  const byTier = new Map<string, Metrics>()
  const fps: Array<{ row: HardGoldRow, ruleId: string, defect: string }> = []
  const fns: HardGoldRow[] = []

  const t0 = performance.now()
  for (const r of rows) {
    const o = runLite(r)
    const predFail = o.status === 'fail'
    const isRev = o.status === 'review'
    recordMetric(overall, predFail, r.expectedFail, isRev)

    const sm = bySource.get(r.source) ?? emptyMetrics()
    recordMetric(sm, predFail, r.expectedFail, isRev)
    bySource.set(r.source, sm)

    const hm = byHead.get(r.head) ?? emptyMetrics()
    recordMetric(hm, predFail, r.expectedFail, isRev)
    byHead.set(r.head, hm)

    if (r.tier) {
      const tm = byTier.get(r.tier) ?? emptyMetrics()
      recordMetric(tm, predFail, r.expectedFail, isRev)
      byTier.set(r.tier, tm)
    }

    if (predFail && !r.expectedFail)
      fps.push({ row: r, ruleId: o._tag === 'Flag' ? o.ruleId : '', defect: o.defect })
    else if (!predFail && r.expectedFail)
      fns.push(r)
  }
  const ms = performance.now() - t0

  console.log(`\n================ gpu-a11y ${title} ================`)
  console.log(`N=${rows.length} (judge FAIL=${overall.tp + overall.fn}, PASS=${overall.fp + overall.tn}) | ${ms.toFixed(1)} ms (${(ms / rows.length * 50).toFixed(2)} ms / 50 els)`)
  console.log(formatLine('OVERALL (lite)', overall))
  console.log('\nBy source:')
  for (const [k, m] of [...bySource.entries()].sort((a, b) => a[0].localeCompare(b[0])))
    console.log(formatLine(k, m))
  console.log('\nBy head:')
  for (const [k, m] of [...byHead.entries()].sort((a, b) => a[0].localeCompare(b[0])))
    console.log(formatLine(k, m))
  if (byTier.size > 0) {
    console.log('\nBy live site tier:')
    for (const [k, m] of [...byTier.entries()].sort((a, b) => a[0].localeCompare(b[0])))
      console.log(formatLine(k, m))
  }

  if (runDeep) {
    if (!DEEP_DIR || !existsSync(DEEP_DIR)) {
      console.log(`\nSkipping --deep: set GPU_A11Y_MODEL_PATH to a verified deep model directory${DEEP_DIR ? ` (not found at ${DEEP_DIR})` : ''}`)
    }
    else {
      const deep = await createDeepAuditor({ modelPath: DEEP_DIR, device: 'cpu', dtype: 'q8' })
      const accRows = rows.filter(r => r.head === 'accname')
      const liteAcc = emptyMetrics()
      const deepAcc = emptyMetrics()
      let agree = 0
      const dt0 = performance.now()
      const deepReport = await deep.auditBatch({
        accNames: accRows.map(r => normalizeAccNameInput({
          role: r.role as ElementRole,
          accName: r.accName ?? '',
          context: r.context,
        })),
        ariaLabels: [],
        ariaDescriptions: [],
        ariaLives: [],
      }, { checks: ['accname'] })
      const dms = performance.now() - dt0

      for (let i = 0; i < accRows.length; i++) {
        const r = accRows[i]
        const lo = runLite(r)
        const d = deepReport.entries[i].outcome
        const lp = lo.status === 'fail'
        const dp = d.status === 'fail'
        if (lp === dp)
          agree++
        recordMetric(liteAcc, lp, r.expectedFail, lo.status === 'review')
        recordMetric(deepAcc, dp, r.expectedFail, d.status === 'review')
      }

      console.log(`\n================ LITE vs DEEP (accname N=${accRows.length}, deep=${dms.toFixed(0)} ms) ================`)
      console.log(formatLine('v8-lite (accname)', liteAcc))
      console.log(formatLine('v8-deep (accname)', deepAcc))
      console.log(`  Agreement: ${agree}/${accRows.length} (${(agree / accRows.length * 100).toFixed(2)}%)`)
    }
  }

  if (runV11) {
    const v11Dir = process.env.GPU_A11Y_V11_MODEL_PATH || DEEP_DIR
    if (!v11Dir || !existsSync(v11Dir)) {
      console.log(`\nSkipping --v11: set GPU_A11Y_V11_MODEL_PATH to a v11 ONNX model directory${v11Dir ? ` (not found at ${v11Dir})` : ''}`)
    }
    else {
      const auditor = await createUnifiedAuditor({
        modelPath: v11Dir,
        device: 'cpu',
        dtype: v11Dtype,
        mode: v11Hybrid ? 'hybrid' : 'model',
      })
      const enRows = rows.filter((r) => {
        if (r.head === 'page-title')
          return false
        const txt = r.accName ?? r.ariaLabel ?? r.description ?? r.text ?? ''
        return isEnglishText(txt)
      })
      const batch = {
        accNames: enRows.filter(r => r.head === 'accname').map(r => normalizeAccNameInput({
          role: r.role as ElementRole,
          accName: r.accName ?? '',
          context: r.context,
        })),
        ariaLabels: enRows.filter(r => r.head === 'aria-label').map((r) => {
          const fallbackCtx = typeof r.context?.adjacentVisibleTextNoSelf === 'string' ? r.context.adjacentVisibleTextNoSelf : ''
          return {
            role: r.role,
            ariaLabel: r.ariaLabel ?? r.accName ?? '',
            placeholderOrHeading: r.placeholderOrHeading ?? fallbackCtx,
          }
        }),
        ariaDescriptions: enRows.filter(r => r.head === 'aria-description').map((r) => {
          const fallbackCtx = typeof r.context?.adjacentVisibleTextNoSelf === 'string' ? r.context.adjacentVisibleTextNoSelf : ''
          return {
            description: r.description ?? r.accName ?? '',
            fieldLabel: r.fieldLabel ?? fallbackCtx,
          }
        }),
        ariaLives: enRows.filter(r => r.head === 'aria-live').map((r) => {
          const fallbackPol = r.context?.politeness === 'assertive' ? 'assertive' : 'polite'
          return {
            text: r.text ?? r.accName ?? '',
            politeness: r.politeness ?? fallbackPol,
            role: r.role,
          }
        }),
      }
      const orderedGold: HardGoldRow[] = [
        ...enRows.filter(r => r.head === 'accname'),
        ...enRows.filter(r => r.head === 'aria-label'),
        ...enRows.filter(r => r.head === 'aria-description'),
        ...enRows.filter(r => r.head === 'aria-live'),
      ]

      const vt0 = performance.now()
      const report = await auditor.auditBatch(batch)
      const vms = performance.now() - vt0

      const v11Overall = emptyMetrics()
      const v11ByHead = new Map<string, Metrics>()
      for (let i = 0; i < orderedGold.length; i++) {
        const r = orderedGold[i]
        const o = report.entries[i].outcome
        recordMetric(v11Overall, o.status === 'fail', r.expectedFail, o.status === 'review')
        const hm = v11ByHead.get(r.head) ?? emptyMetrics()
        recordMetric(hm, o.status === 'fail', r.expectedFail, o.status === 'review')
        v11ByHead.set(r.head, hm)
      }

      const modeTag = v11Hybrid ? 'HYBRID' : 'ZERO-RULES'
      console.log(`\n================ v11 UNIFIED (${modeTag}, dtype=${v11Dtype}, N=${orderedGold.length}, ${vms.toFixed(0)} ms, ${(vms / Math.max(1, orderedGold.length)).toFixed(2)} ms/el) ================`)
      console.log(formatLine(`OVERALL (v11 ${modeTag})`, v11Overall))
      for (const [k, m] of [...v11ByHead.entries()].sort((a, b) => a[0].localeCompare(b[0])))
        console.log(formatLine(k, m))
    }
  }

  if (fps.length > 0) {
    console.log(`\n--- TOP FALSE POSITIVES (lite=FAIL, judge=PASS, n=${fps.length}) ---`)
    for (const x of fps.slice(0, 15)) {
      const lbl = x.row.accName ?? x.row.ariaLabel ?? x.row.description ?? x.row.text ?? ''
      console.log(`  [${x.row.site}:${x.row.head}:${x.row.role}] ${JSON.stringify(lbl.slice(0, 55))} | rule=${x.ruleId} | judge="${x.row.judgeReason}"`)
    }
  }

  if (fns.length > 0) {
    console.log(`\n--- TOP MISSES (lite=PASS, judge=FAIL, n=${fns.length}) ---`)
    for (const r of fns.slice(0, 15)) {
      const lbl = r.accName ?? r.ariaLabel ?? r.description ?? r.text ?? ''
      console.log(`  [${r.site}:${r.head}:${r.role}] ${JSON.stringify(lbl.slice(0, 55))} | judge=${r.judgeDefect}: "${r.judgeReason}"`)
    }
  }

  if (gate) {
    const p = overall.tp + overall.fp > 0 ? overall.tp / (overall.tp + overall.fp) : 1
    const r = overall.tp + overall.fn > 0 ? overall.tp / (overall.tp + overall.fn) : 1
    const f1Pct = p + r > 0 ? ((2 * p * r) / (p + r)) * 100 : 0
    const fprPct = overall.fp + overall.tn > 0 ? (overall.fp / (overall.fp + overall.tn)) * 100 : 0
    const minF1 = useTranco ? 86.0 : 82.0
    const maxFpr = useTranco ? 7.0 : 3.0
    const ok = f1Pct >= minF1 && fprPct <= maxFpr
    console.log(`\nGate Verdict: ${ok ? 'PASS' : 'FAIL'} (F1=${f1Pct.toFixed(2)}% >= ${minF1.toFixed(1)}%, FPR=${fprPct.toFixed(2)}% <= ${maxFpr.toFixed(1)}%)`)
    if (!ok)
      process.exitCode = 1
  }
}

main().catch((err) => {
  console.error(err)
  process.exitCode = 1
})
