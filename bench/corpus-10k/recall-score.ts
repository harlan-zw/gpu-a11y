import { bootstrapSiteRatio } from './sample.ts'

const families = ['link', 'button', 'field', 'heading', 'image', 'description', 'status'] as const
const defects = ['missing-name', 'unclear-purpose', 'label-mismatch', 'unclear-heading', 'bad-alt', 'unclear-description', 'unclear-status'] as const

export type RecallFamily = typeof families[number]
export type RecallDefect = typeof defects[number]
export interface RecallFinding { defect: RecallDefect, status: 'fail' | 'review' }
export interface RecallCase {
  id: string
  site: string
  family: RecallFamily
  weight: number
  v9: { extracted: boolean, findings: RecallFinding[] }
  axe: RecallFinding[]
}
export type RecallLabel = { id: string, grade: 'pass' | 'unknown', defect?: never } | { id: string, grade: 'fail', defect: RecallDefect }

function record(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function nonempty(value: unknown): value is string {
  return typeof value === 'string' && value.trim().length > 0
}

function member<T extends string>(values: readonly T[], value: unknown): value is T {
  return typeof value === 'string' && (values as readonly string[]).includes(value)
}

function parseLabel(value: unknown): RecallLabel {
  if (!record(value) || !nonempty(value.id))
    throw new Error('Each recall label needs an ID.')
  const { id, grade, defect } = value
  if (grade === 'fail' && member(defects, defect))
    return { id, grade, defect }
  if ((grade === 'pass' || grade === 'unknown') && !('defect' in value))
    return { id, grade }
  throw new Error(`Invalid grade or defect for recall label ${id}.`)
}

function indexLabels(values: readonly unknown[]): Map<string, RecallLabel> {
  const indexed = new Map<string, RecallLabel>()
  for (const value of values) {
    const label = parseLabel(value)
    if (indexed.has(label.id))
      throw new Error(`Duplicate recall label ${label.id}.`)
    indexed.set(label.id, label)
  }
  return indexed
}

const LINE_BREAK = /\r?\n/

/** Read one JSON label per line. Blank lines are allowed. */
export function parseRecallLabels(text: string): RecallLabel[] {
  const values = text.split(LINE_BREAK).filter(line => line.trim()).map(line => JSON.parse(line))
  return [...indexLabels(values).values()]
}

function validFindings(value: unknown): value is RecallFinding[] {
  return Array.isArray(value) && value.every(finding =>
    record(finding) && member(defects, finding.defect) && (finding.status === 'fail' || finding.status === 'review'))
}

function checkCase(value: RecallCase): void {
  if (!record(value) || !nonempty(value.id) || !nonempty(value.site) || !member(families, value.family)
    || !Number.isFinite(value.weight) || value.weight <= 0 || !record(value.v9) || typeof value.v9.extracted !== 'boolean'
    || !validFindings(value.axe) || !validFindings(value.v9.findings) || (!value.v9.extracted && value.v9.findings.length > 0)) {
    throw new Error('Invalid recall case, extraction state, findings, or sampling weight.')
  }
}

interface Graded { sample: RecallCase, label: RecallLabel }

function weighted(rows: Graded[]): number {
  return rows.reduce((sum, row) => sum + row.sample.weight, 0)
}

function ratio(numerator: number, denominator: number): number | null {
  return denominator > 0 ? numerator / denominator : null
}

function interval(population: Graded[], hits: Graded[], seed: string, benchmark: Graded[] = []): ReturnType<typeof bootstrapSiteRatio> {
  const hitSet = new Set(hits)
  const benchmarkSet = new Set(benchmark)
  const groups = Map.groupBy(population, row => row.sample.site)
  const sites = Array.from(groups.values(), rows => ({
    numerator: weighted(rows.filter(row => hitSet.has(row))) - weighted(rows.filter(row => benchmarkSet.has(row))),
    denominator: weighted(rows),
  }))
  return bootstrapSiteRatio(sites, seed)
}

interface RecallAtThreshold {
  predicted: number
  falseWarnings: number
  precision: number | null
  caught: number
  caughtWeight: number
  incremental: number
  incrementalWeight: number
  axeCaught: number
  axeRecall: number | null
  combinedCaught: number
  combinedRecall: number | null
  judgmentRecall: number | null
  endToEndRecall: number | null
  recallCi95: ReturnType<typeof bootstrapSiteRatio>
  recallDifferenceFromAxeCi95: ReturnType<typeof bootstrapSiteRatio>
}

interface RecallSummary {
  cases: number
  sites: number
  inventory: { skipped: number, pass: number, review: number, fail: number }
  unknown: number
  confirmed: number
  confirmedWeight: number
  extracted: number
  extractedWeight: number
  extractionCoverage: number | null
  extractionCoverageCi95: ReturnType<typeof bootstrapSiteRatio>
  fail: RecallAtThreshold
  includeReview: RecallAtThreshold
}

function summarize(rows: Graded[], seed: string): RecallSummary {
  const positive = rows.filter(row => row.label.grade === 'fail')
  const known = rows.filter(row => row.label.grade !== 'unknown')
  const extracted = positive.filter(row => row.sample.v9.extracted)
  const positiveWeight = weighted(positive)
  const extractedWeight = weighted(extracted)

  function scoreAt(includeReview: boolean): RecallAtThreshold {
    function caught(row: Graded, findings: RecallFinding[]): boolean {
      return findings.some(f => f.defect === row.label.defect && (includeReview || f.status === 'fail'))
    }
    const hits = extracted.filter(row => caught(row, row.sample.v9.findings))
    const predicted = known.filter(row => row.sample.v9.findings.some(finding => includeReview || finding.status === 'fail'))
    const axeHits = positive.filter(row => caught(row, row.sample.axe))
    const incremental = hits.filter(row => !caught(row, row.sample.axe))
    const hitWeight = weighted(hits)
    const axeWeight = weighted(axeHits)
    const incrementalWeight = weighted(incremental)
    return {
      predicted: predicted.length,
      falseWarnings: predicted.length - hits.length,
      precision: ratio(hitWeight, weighted(predicted)),
      caught: hits.length,
      caughtWeight: hitWeight,
      incremental: incremental.length,
      incrementalWeight,
      axeCaught: axeHits.length,
      axeRecall: ratio(axeWeight, positiveWeight),
      combinedCaught: axeHits.length + incremental.length,
      combinedRecall: ratio(axeWeight + incrementalWeight, positiveWeight),
      judgmentRecall: ratio(hitWeight, extractedWeight),
      endToEndRecall: ratio(hitWeight, positiveWeight),
      recallCi95: interval(positive, hits, seed),
      recallDifferenceFromAxeCi95: interval(positive, hits, seed, axeHits),
    }
  }
  const inventory = { skipped: 0, pass: 0, review: 0, fail: 0 }
  for (const { sample: { v9 } } of rows) {
    if (!v9.extracted)
      inventory.skipped++
    else if (v9.findings.some(finding => finding.status === 'fail'))
      inventory.fail++
    else if (v9.findings.length)
      inventory.review++
    else
      inventory.pass++
  }
  return {
    cases: rows.length,
    sites: new Set(rows.map(row => row.sample.site)).size,
    inventory,
    unknown: rows.filter(row => row.label.grade === 'unknown').length,
    confirmed: positive.length,
    confirmedWeight: positiveWeight,
    extracted: extracted.length,
    extractedWeight,
    extractionCoverage: ratio(extractedWeight, positiveWeight),
    extractionCoverageCi95: interval(positive, extracted, seed),
    fail: scoreAt(false),
    includeReview: scoreAt(true),
  }
}

export function scoreRecall(cases: readonly RecallCase[], labels: readonly RecallLabel[]): { totals: RecallSummary, families: Record<RecallFamily, RecallSummary> } {
  const indexed = indexLabels(labels)
  const seen = new Set<string>()
  const rows: Graded[] = []
  for (const sample of cases) {
    checkCase(sample)
    if (seen.has(sample.id))
      throw new Error(`Duplicate recall case ${sample.id}.`)
    seen.add(sample.id)
    const label = indexed.get(sample.id)
    if (!label)
      throw new Error(`Missing recall label ${sample.id}.`)
    rows.push({ sample, label })
  }
  for (const id of indexed.keys()) {
    if (!seen.has(id))
      throw new Error(`Unknown recall case ${id} in labels.`)
  }
  const byFamily = Object.fromEntries(families.map(family =>
    [family, summarize(rows.filter(row => row.sample.family === family), family)])) as Record<RecallFamily, RecallSummary>
  return { totals: summarize(rows, 'recall'), families: byFamily }
}
