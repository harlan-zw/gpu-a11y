/**
 * End-to-end Tier-2 `gpu-a11y/deep` ONNX cascade benchmark.
 *
 * Evaluates the REAL exported quantized ONNX `accname-deep` model through `createDeepAuditor`
 * (Layer 1 deterministic rules -> ONNX cross-encoder cascade) on:
 *   1. Internal holdout: `wcag:AA`, `brand-and-context-traps`, `short-action-buttons`
 *   2. External zero-FPR controls: `w3c/aria-practices #ex1` and `cognium/a11y-bench safe`
 *   3. Locked OOD external suite: `alphagov/accessibility-tool-audit`
 *
 * Usage:
 *   node --experimental-strip-types eval/deep-eval.ts --model /home/harlan/scratch/accname_deep_v6
 */
import type { AccNameInput, NormalizedAccNameInput } from '../src/types.ts'
import { existsSync, readdirSync, readFileSync, statSync } from 'node:fs'
import { join, resolve } from 'node:path'
import { createDeepAuditor } from '../src/deep.ts'

const ROOT = resolve(import.meta.dirname, '..')
const CACHE_DIR = resolve(import.meta.dirname, '.cache')

const modelIdx = process.argv.indexOf('--model')
const MODEL_DIR = modelIdx !== -1 && process.argv[modelIdx + 1]
  ? process.argv[modelIdx + 1]
  : '/home/harlan/scratch/accname_deep_v6'

const thIdx = process.argv.indexOf('--threshold')
const EXPLICIT_TH = thIdx !== -1 && process.argv[thIdx + 1] ? Number(process.argv[thIdx + 1]) : undefined

const dtypeIdx = process.argv.indexOf('--dtype')
const EXPLICIT_DTYPE = (dtypeIdx !== -1 && process.argv[dtypeIdx + 1] ? process.argv[dtypeIdx + 1] : 'q8') as 'q8' | 'fp16' | 'fp32'

interface EvalRow {
  id: string
  suite: string
  ruleRef?: string
  role: NormalizedAccNameInput['role']
  accName: string
  context: NormalizedAccNameInput['context']
  expectedFail: boolean
  expectedDefect: string
}

const AAA_RULE_REFS = new Set([
  'link-alone-descriptive-aizyf1',
  'links-identical-name-equivalent-purpose-b20e66',
])
const AAA_IDS = new Set([
  'accessguru:25:link-text-mismatch',
  'accessguru:26:link-text-mismatch',
])
const VISION_IDS = new Set([
  'act:image-filename-as-accessible-name-9eb3f6:fail:1',
  'act:image-filename-as-accessible-name-9eb3f6:fail:5',
  'act:visible-label-in-accessible-name-2ee8b8:pass:6',
  'act:visible-label-in-accessible-name-2ee8b8:pass:10',
  'act:visible-label-in-accessible-name-2ee8b8:pass:12',
  'accessguru:1:image-alt-not-descriptive',
  'accessguru:48:button-label-mismatch',
])

function classifyWcag(row: EvalRow): 'AA' | 'AAA' | 'vision' {
  if (row.suite === 'mozilla-alt' || VISION_IDS.has(row.id))
    return 'vision'
  if ((row.ruleRef && AAA_RULE_REFS.has(row.ruleRef)) || AAA_IDS.has(row.id))
    return 'AAA'
  return 'AA'
}

function collectFiles(dir: string, ext: string, out: string[] = []): string[] {
  if (!existsSync(dir))
    return out
  for (const entry of readdirSync(dir)) {
    const full = join(dir, entry)
    if (statSync(full).isDirectory())
      collectFiles(full, ext, out)
    else if (entry.endsWith(ext))
      out.push(full)
  }
  return out
}

function extractEx1Html(fullHtml: string): string {
  const start = fullHtml.indexOf('id="ex1"')
  if (start === -1)
    return ''
  const tagStart = fullHtml.lastIndexOf('<', start)
  const sepEnd = fullHtml.indexOf('id="ex_end_sep"', start)
  if (sepEnd !== -1)
    return fullHtml.slice(tagStart, fullHtml.lastIndexOf('<', sepEnd))
  return fullHtml.slice(tagStart, tagStart + 20000)
}

function summarize(rows: Array<{ expectedFail: boolean, status: string }>): { tp: number, fp: number, fn: number, tn: number, p: string, r: string, f1: string, fpr: string } {
  let tp = 0
  let fp = 0
  let fn = 0
  let tn = 0
  for (const r of rows) {
    const fail = r.status === 'fail'
    if (fail && r.expectedFail)
      tp++
    else if (fail && !r.expectedFail)
      fp++
    else if (!fail && r.expectedFail)
      fn++
    else
      tn++
  }
  const p = tp + fp > 0 ? (tp / (tp + fp)) * 100 : 100
  const rec = tp + fn > 0 ? (tp / (tp + fn)) * 100 : 100
  const f1 = p + rec > 0 ? (2 * p * rec) / (p + rec) : 0
  const fpr = fp + tn > 0 ? (fp / (fp + tn)) * 100 : 0
  return { tp, fp, fn, tn, p: p.toFixed(2), r: rec.toFixed(2), f1: f1.toFixed(2), fpr: fpr.toFixed(2) }
}

async function main(): Promise<void> {
  const metaPath = join(MODEL_DIR, 'gpu_a11y_meta.json')
  const meta = existsSync(metaPath) ? JSON.parse(readFileSync(metaPath, 'utf8')) : {}
  const failThreshold = EXPLICIT_TH ?? meta.failThreshold ?? 0.70

  console.log(`\nLoading Tier-2 ONNX accname-deep from ${MODEL_DIR} (dtype=${EXPLICIT_DTYPE}, failThreshold=${failThreshold})...`)
  const tLoad = performance.now()
  const deep = await createDeepAuditor({
    accNameModel: MODEL_DIR,
    device: 'cpu',
    dtype: EXPLICIT_DTYPE,
    failThreshold,
    reviewThreshold: Math.max(0.25, failThreshold - 0.15),
    checks: ['accname'],
  })
  console.log(`Loaded ONNX pipeline in ${(performance.now() - tLoad).toFixed(0)} ms`)

  const evalRows = readFileSync(join(ROOT, 'training/v4/eval/eval_accname.jsonl'), 'utf8')
    .split('\n')
    .filter(Boolean)
    .map(l => JSON.parse(l) as EvalRow)

  const inputs: AccNameInput[] = evalRows.map(r => ({ role: r.role, accName: r.accName, context: r.context }))
  const t0 = performance.now()
  const rep = await deep.auditBatch({
    accNames: inputs.map(x => ({
      role: x.role,
      accName: x.accName,
      context: {
        adjacentVisibleTextNoSelf: x.context?.adjacentVisibleTextNoSelf ?? '',
        urlHint: x.context?.urlHint ?? '',
        interactive: x.context?.interactive ?? (x.role === 'link' || x.role === 'button'),
        duplicateCount: x.context?.duplicateCount ?? 1,
        visibleLabel: x.context?.visibleLabel,
        isDownload: x.context?.isDownload ?? false,
        enclosingText: x.context?.enclosingText,
        tableHeaders: x.context?.tableHeaders,
        lang: x.context?.lang,
      },
    })),
    ariaLabels: [],
    ariaDescriptions: [],
    ariaLives: [],
  })
  const elapsed = performance.now() - t0
  console.log(`Audited ${evalRows.length} holdout elements in ${elapsed.toFixed(1)} ms (${(elapsed / evalRows.length).toFixed(2)} ms/el CPU ONNX)`)

  const scored = evalRows.map((row, i) => ({ ...row, outcome: rep.entries[i].outcome }))
  for (const [name, list] of [
    ['wcag:AA', scored.filter(r => classifyWcag(r) === 'AA')],
    ['brand-and-context-traps', scored.filter(r => r.suite === 'brand-and-context-traps')],
    ['short-action-buttons', scored.filter(r => r.suite === 'short-action-buttons')],
    ['w3c-act (AA)', scored.filter(r => r.suite === 'w3c-act' && classifyWcag(r) === 'AA')],
    ['accessguru (AA)', scored.filter(r => r.suite === 'accessguru' && classifyWcag(r) === 'AA')],
  ] as const) {
    const s = summarize(list.map(r => ({ expectedFail: r.expectedFail, status: r.outcome.status })))
    console.log(`  ${name.padEnd(25)} N=${String(list.length).padStart(3)} | P=${s.p.padStart(6)}% R=${s.r.padStart(6)}% F1=${s.f1.padStart(6)}% FPR=${s.fpr.padStart(5)}% (TP=${s.tp} FP=${s.fp} FN=${s.fn} TN=${s.tn})`)
  }

  console.log('\nRemaining AA misses:')
  for (const r of scored.filter(x => classifyWcag(x) === 'AA' && x.expectedFail && x.outcome.status !== 'fail'))
    console.log(`  MISS: ${r.id} | ${r.role} | "${r.accName}"`)
  console.log('\nAA False Positives:')
  for (const r of scored.filter(x => classifyWcag(x) === 'AA' && !x.expectedFail && x.outcome.status === 'fail'))
    console.log(`  FP  : ${r.id} | ${r.role} | "${r.accName}" (${r.outcome._tag === 'Flag' ? `${r.outcome.ruleId} ${r.outcome.confidence.toFixed(3)}` : ''})`)

  // External W3C APG #ex1
  const apgDir = join(CACHE_DIR, 'aria-practices/content/patterns')
  if (existsSync(apgDir)) {
    let els = 0
    let fps = 0
    for (const f of collectFiles(apgDir, '.html').filter(p => p.includes('/examples/'))) {
      const h = extractEx1Html(readFileSync(f, 'utf8'))
      if (!h)
        continue
      const r = await deep.auditHtml(h)
      els += r.total
      fps += r.failed
    }
    console.log(`\nExternal w3c/aria-practices #ex1: els=${els} falseFails=${fps} FPR=${((fps / Math.max(els, 1)) * 100).toFixed(2)}%`)
  }

  // External Cognium safe
  const cogniumCatalog = join(CACHE_DIR, 'a11y-benchmark/catalog.json')
  if (existsSync(cogniumCatalog)) {
    const cat = JSON.parse(readFileSync(cogniumCatalog, 'utf8'))
    const list = Array.isArray(cat) ? cat : (cat.cases ?? [])
    let els = 0
    let fps = 0
    for (const c of list.filter((x: { mode: string }) => x.mode === 'safe')) {
      const p = join(CACHE_DIR, 'a11y-benchmark', c.path)
      if (!existsSync(p))
        continue
      const r = await deep.auditHtml(readFileSync(p, 'utf8'))
      els += r.total
      fps += r.failed
    }
    console.log(`External cognium/a11y-bench safe: els=${els} falseFails=${fps} FPR=${((fps / Math.max(els, 1)) * 100).toFixed(2)}%`)
  }

  // Check alphagov OOD brand-mismatch case!
  const bbcPath = '/home/harlan/scratch/gpu-a11y-ood/accessibility-tool-audit/tests/images-image-that-conveys-information-has-inappropriate-alt-text.html'
  if (existsSync(bbcPath)) {
    const r = await deep.auditHtml(readFileSync(bbcPath, 'utf8'))
    console.log(`OOD alphagov brand-vs-src (Twitter on bbc-blocks-dark.png): failed=${r.failed}`, r.findings[0]?.outcome ?? 'pass')
  }
}

main()
