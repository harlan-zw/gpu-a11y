/**
 * Versioned Eval Engine for gpu-a11y.
 *
 * Evaluates the actual TypeScript runtime + int8 weights on:
 *   1. Holdout internal suites (v3 385-row + 36 short action-button negatives)
 *   2. External W3C APG (#ex1 conformant widgets -> Zero-FPR negative control)
 *   3. External VeduisWeb WCAG 2.2 fail/pass pairs (including non-axe subset -> Pair Flip Accuracy)
 *   4. External cogniumhq/a11y-benchmark safe/tp HTML cases (reachable slice)
 *   5. Calibration (15-bin ECE), Recall@1%FPR, Int8 parity, gzipped bundle KB, and p95 latency / 50 elements.
 *
 * Usage:
 *   node --experimental-strip-types eval/run-eval.ts --version v3 --record
 *   node --experimental-strip-types eval/run-eval.ts --version v4 --compare v3
 */
import type { AccNameInput, NormalizedAccNameInput } from '../src/types.ts'
import { existsSync, readdirSync, readFileSync, statSync, writeFileSync } from 'node:fs'
import { join, resolve } from 'node:path'
import { gzipSync } from 'node:zlib'
import { auditAccName, auditAriaDescription, auditAriaLabel, auditAriaLive, auditHtml, extractFromHtml, loadDefaultModelSync } from '../src/index.ts'

const ROOT = resolve(import.meta.dirname, '..')
const CACHE_DIR = resolve(import.meta.dirname, '.cache')
const HISTORY_PATH = resolve(import.meta.dirname, 'history.json')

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
  // W3C ACT 2ee8b8 Pass 10 uses inline `visibility:hidden`/`display:none` and Pass 12 uses `.visually-hidden { clip-path: inset(50%) }`;
  // requires computed CSS styles (evaluated via `gpu-a11y/chrome`), not static DOM text.
  'act:visible-label-in-accessible-name-2ee8b8:pass:10',
  'act:visible-label-in-accessible-name-2ee8b8:pass:12',
  'accessguru:1:image-alt-not-descriptive',
  'accessguru:48:button-label-mismatch',
])

function classifyWcagLevel(row: EvalRow): 'AA' | 'AAA' | 'vision' {
  if (row.suite === 'mozilla-alt' || VISION_IDS.has(row.id))
    return 'vision'
  if ((row.ruleRef && AAA_RULE_REFS.has(row.ruleRef)) || AAA_IDS.has(row.id))
    return 'AAA'
  return 'AA'
}

interface SliceScore {
  total: number
  tp: number
  fp: number
  fn: number
  tn: number
  precision: number
  recall: number
  f1: number
  fpr: number
  reviewCount: number
}

interface Scorecard {
  version: string
  timestamp: string
  format: string
  sha256: string
  payloadRawKb: number
  payloadGzipKb: number
  cpu50P50Ms: number
  cpu50P95Ms: number
  parityMaxProbDiff: number
  ece15: number
  recallAt1PctFpr: number
  slices: Record<string, SliceScore>
  external: {
    w3cApgEx1?: { files: number, elements: number, falseFails: number, fpr: number }
    veduisNonAxe?: { pairs: number, reachablePairs: number, pairFlipAcc: number, failHits: number, passFps: number }
    cogniumSafe?: { files: number, elements: number, falseFails: number, fpr: number }
  }
}

const SHIP_TARGETS = {
  maxW3cApgFpr: 1.0,
  maxCogniumSafeFpr: 1.0,
  maxShortButtonsFpr: 0.0,
  minRecallAt1PctFpr: 50.0,
  minBrandTrapsF1: 92.0,
  maxBrandTrapsFpr: 0.0,
  maxEce15: 0.08,
  maxPayloadGzipKb: 5120.0,
  maxCpu50P95Ms: 100.0,
  maxParityDiff: 1e-3,
} as const

interface GateCheck {
  name: string
  actual: string
  target: string
  passed: boolean
}

function evaluateShipGates(card: Scorecard): GateCheck[] {
  const checks: GateCheck[] = [
    {
      name: 'Payload gzip KB',
      actual: `${card.payloadGzipKb} KB`,
      target: `<= ${SHIP_TARGETS.maxPayloadGzipKb} KB`,
      passed: card.payloadGzipKb <= SHIP_TARGETS.maxPayloadGzipKb,
    },
    {
      name: 'CPU 50-el p95 latency',
      actual: `${card.cpu50P95Ms} ms`,
      target: `<= ${SHIP_TARGETS.maxCpu50P95Ms} ms`,
      passed: card.cpu50P95Ms <= SHIP_TARGETS.maxCpu50P95Ms,
    },
    {
      name: 'Int8 PyTorch parity',
      actual: String(card.parityMaxProbDiff),
      target: `< ${SHIP_TARGETS.maxParityDiff}`,
      passed: card.parityMaxProbDiff < SHIP_TARGETS.maxParityDiff,
    },
    {
      name: 'Calibration ECE(15)',
      actual: String(card.ece15),
      target: `<= ${SHIP_TARGETS.maxEce15}`,
      passed: card.ece15 <= SHIP_TARGETS.maxEce15,
    },
    {
      name: 'Head 0 Recall@1%FPR',
      actual: `${card.recallAt1PctFpr}%`,
      target: `>= ${SHIP_TARGETS.minRecallAt1PctFpr}%`,
      passed: card.recallAt1PctFpr >= SHIP_TARGETS.minRecallAt1PctFpr,
    },
  ]

  const shortBtns = card.slices['short-action-buttons']
  if (shortBtns) {
    checks.push({
      name: 'short-action-buttons FPR',
      actual: `${shortBtns.fpr}% (${shortBtns.fp} FPs)`,
      target: `<= ${SHIP_TARGETS.maxShortButtonsFpr}%`,
      passed: shortBtns.fpr <= SHIP_TARGETS.maxShortButtonsFpr,
    })
  }
  const traps = card.slices['brand-and-context-traps']
  if (traps) {
    checks.push({
      name: 'brand-and-context-traps',
      actual: `F1=${traps.f1}% FPR=${traps.fpr}%`,
      target: `F1>=${SHIP_TARGETS.minBrandTrapsF1}% FPR=${SHIP_TARGETS.maxBrandTrapsFpr}%`,
      passed: traps.f1 >= SHIP_TARGETS.minBrandTrapsF1 && traps.fpr <= SHIP_TARGETS.maxBrandTrapsFpr,
    })
  }
  if (card.external.w3cApgEx1) {
    checks.push({
      name: 'w3c/aria-practices #ex1 FPR',
      actual: `${card.external.w3cApgEx1.fpr}% (${card.external.w3cApgEx1.falseFails} FPs)`,
      target: `<= ${SHIP_TARGETS.maxW3cApgFpr}%`,
      passed: card.external.w3cApgEx1.fpr <= SHIP_TARGETS.maxW3cApgFpr,
    })
  }
  if (card.external.cogniumSafe) {
    checks.push({
      name: 'cognium/a11y-bench safe FPR',
      actual: `${card.external.cogniumSafe.fpr}% (${card.external.cogniumSafe.falseFails} FPs)`,
      target: `<= ${SHIP_TARGETS.maxCogniumSafeFpr}%`,
      passed: card.external.cogniumSafe.fpr <= SHIP_TARGETS.maxCogniumSafeFpr,
    })
  }
  return checks
}

function pct(n: number): number {
  return Number((n * 100).toFixed(2))
}

function computeSlice(rows: Array<{ expectedFail: boolean, status: 'pass' | 'review' | 'fail' }>): SliceScore {
  let tp = 0
  let fp = 0
  let fn = 0
  let tn = 0
  let reviewCount = 0
  for (const r of rows) {
    if (r.status === 'review')
      reviewCount++
    const predFail = r.status === 'fail'
    if (predFail && r.expectedFail)
      tp++
    else if (predFail && !r.expectedFail)
      fp++
    else if (!predFail && r.expectedFail)
      fn++
    else
      tn++
  }
  const precision = tp + fp > 0 ? tp / (tp + fp) : 1
  const recall = tp + fn > 0 ? tp / (tp + fn) : 1
  const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0
  const fpr = fp + tn > 0 ? fp / (fp + tn) : 0
  return {
    total: rows.length,
    tp,
    fp,
    fn,
    tn,
    precision: pct(precision),
    recall: pct(recall),
    f1: pct(f1),
    fpr: pct(fpr),
    reviewCount,
  }
}

function computeEce15(pairs: Array<{ prob: number, label: number }>): number {
  if (pairs.length === 0)
    return 0
  const bins: Array<{ sumP: number, sumY: number, count: number }> = []
  for (let i = 0; i < 15; i++)
    bins.push({ sumP: 0, sumY: 0, count: 0 })
  for (const { prob, label } of pairs) {
    const idx = Math.min(14, Math.max(0, Math.floor(prob * 15)))
    bins[idx].sumP += prob
    bins[idx].sumY += label
    bins[idx].count++
  }
  let ece = 0
  for (const b of bins) {
    if (b.count === 0)
      continue
    ece += (b.count / pairs.length) * Math.abs((b.sumP / b.count) - (b.sumY / b.count))
  }
  return Number(ece.toFixed(4))
}

function computeRecallAtFpr(pairs: Array<{ prob: number, label: number }>, maxFpr = 0.01): number {
  const negs = pairs.filter(p => p.label === 0).map(p => p.prob).sort((a, b) => a - b)
  const pos = pairs.filter(p => p.label === 1).map(p => p.prob)
  if (pos.length === 0)
    return 0
  if (negs.length === 0)
    return 100
  const cutoffIdx = Math.min(negs.length - 1, Math.floor(negs.length * (1 - maxFpr)))
  const tau = negs[cutoffIdx]
  const caught = pos.filter(p => p > tau).length
  return pct(caught / pos.length)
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

function main(): void {
  const args = process.argv.slice(2)
  const verIdx = args.indexOf('--version')
  const version = verIdx !== -1 && args[verIdx + 1] ? args[verIdx + 1] : 'current'
  const cmpIdx = args.indexOf('--compare')
  const compareTo = cmpIdx !== -1 ? args[cmpIdx + 1] : undefined
  const record = args.includes('--record')

  const loaded = loadDefaultModelSync()
  if (loaded._tag !== 'Ok')
    throw new Error(`Failed to load weights: ${loaded.error.message}`)
  const model = loaded.value

  // 1. Payload size
  const binBuf = readFileSync(join(ROOT, 'weights/gpu_a11y_v8_int8.bin'))
  const metaBuf = readFileSync(join(ROOT, 'weights/meta_v8.json'))
  const payloadRawKb = Number(((binBuf.length + metaBuf.length) / 1024).toFixed(1))
  const payloadGzipKb = Number(((gzipSync(binBuf, { level: 9 }).length + gzipSync(metaBuf, { level: 9 }).length) / 1024).toFixed(1))

  // 2. Int8 Parity across all 4 heads
  const parityRows = JSON.parse(readFileSync(join(ROOT, 'weights/parity_v8.json'), 'utf8')) as Array<{
    head: 'accname' | 'aria-label' | 'aria-description' | 'aria-live'
    role: string
    primaryText: string
    secondaryText?: string
    context?: NormalizedAccNameInput['context']
    logits: number[]
  }>
  let parityMaxProbDiff = 0
  for (const row of parityRows) {
    const pred = model.predictHead(row.head, {
      role: row.role,
      primaryText: row.primaryText,
      secondaryText: row.secondaryText,
      context: row.context,
    })
    for (let i = 0; i < row.logits.length; i++)
      parityMaxProbDiff = Math.max(parityMaxProbDiff, Math.abs(pred.logits[i] - row.logits[i]))
  }

  // 3. Internal holdout suites (accname 421 rows = v3 385 + 36 short action buttons)
  const evalPath = join(ROOT, 'training/v4/eval/eval_accname.jsonl')
  const evalRows = readFileSync(evalPath, 'utf8')
    .split('\n')
    .filter(Boolean)
    .map(l => JSON.parse(l) as EvalRow)

  const scored: Array<EvalRow & { status: 'pass' | 'review' | 'fail', failProb: number }> = []
  for (const row of evalRows) {
    const input: AccNameInput = { role: row.role, accName: row.accName, context: row.context }
    const hybrid = auditAccName(input)
    const mlPred = model.predict({ role: row.role, accName: row.accName, context: row.context })
    const effProb = hybrid._tag === 'Flag' && hybrid.source === 'rule' ? 0.99 : mlPred.failProb
    scored.push({ ...row, status: hybrid.status, failProb: effProb })
  }

  const slices: Record<string, SliceScore> = {}
  const suiteNames = Array.from(new Set(scored.map(s => s.suite)))
  for (const s of suiteNames)
    slices[s] = computeSlice(scored.filter(r => r.suite === s))
  slices['ALL-v3-385'] = computeSlice(scored.filter(r => r.suite !== 'short-action-buttons'))
  slices['ALL-v4-421'] = computeSlice(scored)
  slices['wcag:AA'] = computeSlice(scored.filter(r => classifyWcagLevel(r) === 'AA'))
  slices['wcag:AAA'] = computeSlice(scored.filter(r => classifyWcagLevel(r) === 'AAA'))
  slices['wcag:vision'] = computeSlice(scored.filter(r => classifyWcagLevel(r) === 'vision'))

  // Score Heads 1-3 (`aria-label`, `aria-description`, `aria-live`) through their full specialist APIs
  for (const head of ['aria-label', 'aria-description', 'aria-live'] as const) {
    const hp = join(ROOT, `training/v4/eval/eval_${head.replace('-', '_')}.jsonl`)
    if (!existsSync(hp))
      continue
    const hRows = readFileSync(hp, 'utf8').split('\n').filter(Boolean).map(l => JSON.parse(l) as {
      role: string
      primaryText: string
      secondaryText?: string
      context?: NormalizedAccNameInput['context']
      expectedFail: boolean
    })
    const hScored = hRows.map((r) => {
      const outcome = head === 'aria-label'
        ? auditAriaLabel({ role: r.role, ariaLabel: r.primaryText, placeholderOrHeading: r.secondaryText })
        : head === 'aria-description'
          ? auditAriaDescription({ description: r.primaryText, fieldLabel: r.secondaryText ?? '' })
          : auditAriaLive({
              text: r.primaryText,
              politeness: (r.context?.politeness === 'assertive' || r.secondaryText === 'assertive') ? 'assertive' : 'polite',
              role: r.role,
            })
      return { expectedFail: r.expectedFail, status: outcome.status }
    })
    slices[`head:${head}`] = computeSlice(hScored)
  }

  // Compute calibration & Recall@1%FPR on the text-only WCAG AA slice (excludes pixel-dependent vision & AAA-only rows).
  const aaScored = scored.filter(r => classifyWcagLevel(r) === 'AA')
  const calPairs = aaScored.map(s => ({ prob: s.failProb, label: s.expectedFail ? 1 : 0 }))
  const ece15 = computeEce15(calPairs)
  const recallAt1PctFpr = computeRecallAtFpr(calPairs, 0.01)

  // 4. Latency benchmark (p50 & p95 for 50-element page, 40 runs after 5 warmup)
  const batch50 = Array.from({ length: 50 }, (_, i) => evalRows[i % evalRows.length])
  for (let w = 0; w < 5; w++) {
    for (const r of batch50)
      auditAccName({ role: r.role, accName: r.accName, context: r.context })
  }
  const times: number[] = []
  for (let run = 0; run < 40; run++) {
    const t0 = performance.now()
    for (const r of batch50)
      auditAccName({ role: r.role, accName: r.accName, context: r.context })
    times.push(performance.now() - t0)
  }
  times.sort((a, b) => a - b)
  const cpu50P50Ms = Number(times[Math.floor(times.length * 0.5)].toFixed(3))
  const cpu50P95Ms = Number(times[Math.floor(times.length * 0.95)].toFixed(3))

  // 5. External third-party benchmarks (when synced in eval/.cache/)
  const external: Scorecard['external'] = {}

  const apgDir = join(CACHE_DIR, 'aria-practices/content/patterns')
  if (existsSync(apgDir)) {
    const htmlFiles = collectFiles(apgDir, '.html').filter(f => f.includes('/examples/'))
    let elements = 0
    let falseFails = 0
    for (const f of htmlFiles) {
      const ex1 = extractEx1Html(readFileSync(f, 'utf8'))
      if (!ex1)
        continue
      const rep = auditHtml(ex1)
      elements += rep.total
      falseFails += rep.failed
    }
    external.w3cApgEx1 = {
      files: htmlFiles.length,
      elements,
      falseFails,
      fpr: elements > 0 ? pct(falseFails / elements) : 0,
    }
  }

  const veduisPath = join(CACHE_DIR, 'veduis_pairs.jsonl')
  if (existsSync(veduisPath)) {
    const pairs = readFileSync(veduisPath, 'utf8')
      .split('\n')
      .filter(Boolean)
      .map(l => JSON.parse(l) as { sc_id: string, axe_reports_failure: boolean, fail_html: string, pass_html: string })
    const nonAxe = pairs.filter(p => !p.axe_reports_failure)
    let reachablePairs = 0
    let flips = 0
    let failHits = 0
    let passFps = 0
    for (const p of nonAxe) {
      const fItems = extractFromHtml(p.fail_html)
      const pItems = extractFromHtml(p.pass_html)
      if (fItems.length === 0 && pItems.length === 0)
        continue
      reachablePairs++
      const fRep = auditHtml(p.fail_html)
      const pRep = auditHtml(p.pass_html)
      if (fRep.failed > 0)
        failHits++
      if (pRep.failed > 0)
        passFps++
      if (fRep.failed > pRep.failed)
        flips++
    }
    external.veduisNonAxe = {
      pairs: nonAxe.length,
      reachablePairs,
      pairFlipAcc: reachablePairs > 0 ? pct(flips / reachablePairs) : 0,
      failHits,
      passFps,
    }
  }

  const cogniumCatalogPath = join(CACHE_DIR, 'a11y-benchmark/catalog.json')
  if (existsSync(cogniumCatalogPath)) {
    const catalog = JSON.parse(readFileSync(cogniumCatalogPath, 'utf8')) as {
      cases?: Array<{ mode: string, path: string }>
    } | Array<{ mode: string, path: string }>
    const list = Array.isArray(catalog) ? catalog : (catalog.cases ?? [])
    const safeCases = list.filter(c => c.mode === 'safe')
    let elements = 0
    let falseFails = 0
    let files = 0
    for (const c of safeCases) {
      const p = join(CACHE_DIR, 'a11y-benchmark', c.path)
      if (!existsSync(p))
        continue
      files++
      const rep = auditHtml(readFileSync(p, 'utf8'))
      elements += rep.total
      falseFails += rep.failed
    }
    external.cogniumSafe = {
      files,
      elements,
      falseFails,
      fpr: elements > 0 ? pct(falseFails / elements) : 0,
    }
  }

  const card: Scorecard = {
    version,
    timestamp: new Date().toISOString(),
    format: model.meta.format,
    sha256: model.meta.sha256.slice(0, 12),
    payloadRawKb,
    payloadGzipKb,
    cpu50P50Ms,
    cpu50P95Ms,
    parityMaxProbDiff: Number(parityMaxProbDiff.toExponential(2)),
    ece15,
    recallAt1PctFpr,
    slices,
    external,
  }

  console.log(`\n================ gpu-a11y EVAL SCORECARD [${card.version}] ================`)
  console.log(`Format: ${card.format} | SHA: ${card.sha256} | Size: ${card.payloadGzipKb} KB gz (${card.payloadRawKb} KB raw)`)
  console.log(`Speed (50 els CPU): p50=${card.cpu50P50Ms} ms, p95=${card.cpu50P95Ms} ms | Parity: ${card.parityMaxProbDiff}`)
  console.log(`Calibration: ECE(15)=${card.ece15} | Recall@1%FPR=${card.recallAt1PctFpr}%`)
  console.log('\nInternal Holdout Slices:')
  for (const [name, s] of Object.entries(card.slices)) {
    console.log(`  ${name.padEnd(25)} N=${String(s.total).padStart(3)} | P=${String(s.precision).padStart(6)}% R=${String(s.recall).padStart(6)}% F1=${String(s.f1).padStart(6)}% FPR=${String(s.fpr).padStart(5)}% (FP=${s.fp} rev=${s.reviewCount})`)
  }
  console.log('\nExternal Third-Party Benchmarks:')
  if (card.external.w3cApgEx1)
    console.log(`  w3c/aria-practices #ex1   files=${card.external.w3cApgEx1.files} els=${card.external.w3cApgEx1.elements} falseFails=${card.external.w3cApgEx1.falseFails} FPR=${card.external.w3cApgEx1.fpr}%`)
  if (card.external.cogniumSafe)
    console.log(`  cognium/a11y-bench safe   files=${card.external.cogniumSafe.files} els=${card.external.cogniumSafe.elements} falseFails=${card.external.cogniumSafe.falseFails} FPR=${card.external.cogniumSafe.fpr}%`)
  if (card.external.veduisNonAxe)
    console.log(`  veduis non-axe pairs      pairs=${card.external.veduisNonAxe.pairs} reachable=${card.external.veduisNonAxe.reachablePairs} flipAcc=${card.external.veduisNonAxe.pairFlipAcc}% (failHits=${card.external.veduisNonAxe.failHits} passFPs=${card.external.veduisNonAxe.passFps})`)

  const history: Record<string, Scorecard> = existsSync(HISTORY_PATH)
    ? JSON.parse(readFileSync(HISTORY_PATH, 'utf8'))
    : {}

  if (compareTo && history[compareTo]) {
    const prev = history[compareTo]
    const dF1 = (card.slices['ALL-v4-421'].f1 - prev.slices['ALL-v4-421'].f1).toFixed(2)
    const dFpr = (card.slices['ALL-v4-421'].fpr - prev.slices['ALL-v4-421'].fpr).toFixed(2)
    const dSize = (card.payloadGzipKb - prev.payloadGzipKb).toFixed(1)
    console.log(`\nDiff vs [${compareTo}]: F1=${dF1}pp | FPR=${dFpr}pp | Size=${dSize} KB gz`)
  }

  const gates = evaluateShipGates(card)
  const allPassed = gates.every(g => g.passed)
  console.log(`\nShip Gate Verdict: ${allPassed ? 'PASS' : 'BLOCK'}`)
  for (const g of gates)
    console.log(`  [${g.passed ? 'PASS' : 'FAIL'}] ${g.name.padEnd(28)} actual=${g.actual.padEnd(22)} target=${g.target}`)

  if (record) {
    history[version] = card
    writeFileSync(HISTORY_PATH, `${JSON.stringify(history, null, 2)}\n`, 'utf8')
    console.log(`\nRecorded scorecard "${version}" to ${HISTORY_PATH}`)
  }

  if (args.includes('--gate') && !allPassed)
    process.exitCode = 1
}

main()
