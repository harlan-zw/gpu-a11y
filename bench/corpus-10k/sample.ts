import type { DatabaseSync } from 'node:sqlite'
import type { Finding } from './audit.ts'
import type { Evidence } from './evidence.ts'
import { readRun } from './audit.ts'
import { all, get } from './store.ts'
import { sha256 } from './targets.ts'

const LINES = /\r?\n/
const DEFECT_SLUG = /^[a-z][a-z\d-]+$/

type Stratum = Pick<Finding, 'source' | 'head' | 'rule_id' | 'stack' | 'status'>
  & { decile: number, boundary: number, population: number }

interface Selected {
  id: string
  site: string
  stratum: number
  defect: string
}

interface SampleKey {
  purpose: 'evaluation-only'
  schema: 1
  run_id: string
  corpus_sha256: string
  seed: string
  strata: Stratum[]
  selected: Selected[]
}

export interface JudgeRow {
  id: string
  defects: string[] | null
}

const stratification = `
  source, head, rule_id, stack, status,
  min(9, max(0, CAST(confidence * 10 AS INTEGER))) AS decile,
  (status = 'review' AND confidence BETWEEN 0.50 AND 0.75) AS boundary
`

function cellKey(row: Omit<Stratum, 'population'>): string {
  return JSON.stringify([row.source, row.head, row.rule_id, row.stack, row.status, row.decile, row.boundary])
}

function rng(seed: string): () => number {
  let value = Number.parseInt(sha256(seed).slice(0, 8), 16) || 1
  return () => {
    value ^= value << 13
    value ^= value >>> 17
    value ^= value << 5
    return (value >>> 0) / 2 ** 32
  }
}

function allocate(strata: Stratum[], amount: number, seed: string): number[] {
  const marginal = new Map<string, number>()
  const cells = strata.map((stratum, index) => ({
    index,
    stratum,
    size: 0,
    order: sha256(`${seed}\0${cellKey(stratum)}`),
    groups: [
      `source:${stratum.source}`,
      `head:${stratum.head}`,
      `rule:${stratum.rule_id}`,
      `stack:${stratum.stack}`,
      `decile:${stratum.decile}`,
      `status:${stratum.status}`,
    ],
  })).sort((a, b) => a.order.localeCompare(b.order))
  for (let index = 0; index < amount; index++) {
    let chosen: (typeof cells)[number] | undefined
    let best = -Infinity
    for (const cell of cells) {
      if (cell.size >= cell.stratum.population)
        continue
      const balance = cell.groups.reduce((sum, group) => sum + 1 / Math.sqrt(1 + (marginal.get(group) ?? 0)), 0)
      const priority = balance / Math.sqrt(1 + cell.size) * (cell.stratum.boundary ? 1.6 : 1)
      if (priority > best) {
        chosen = cell
        best = priority
      }
    }
    if (!chosen)
      break
    chosen.size++
    for (const group of chosen.groups)
      marginal.set(group, (marginal.get(group) ?? 0) + 1)
  }
  return cells.sort((a, b) => a.index - b.index).map(cell => cell.size)
}

interface Observations extends Evidence {
  locator: { line: number, column: number | null, selector: string } | null
  supplied_text: string
  visible_label: string
  adjacent_text: string
  target_path: string
}

interface BlindRow extends Observations {
  id: string
  url: string
}

export function sampleRun(db: DatabaseSync, runId: string, amount = 400, seed = 'blind-eval-1'): { blind: BlindRow[], key: SampleKey } {
  if (!Number.isInteger(amount) || amount < 300 || amount > 500 || !seed)
    throw new Error('Choose a sample size from 300 to 500 and a non-empty seed.')
  const run = readRun(db, runId)
  const strata = all<Stratum>(db, `
    SELECT ${stratification}, count(*) AS population FROM findings WHERE run_id = ?
    GROUP BY source, head, rule_id, stack, status, decile, boundary
    ORDER BY source, head, rule_id, stack, status, decile, boundary
  `, runId)
  const quotas = allocate(strata, amount, seed)
  type Candidate = Omit<Stratum, 'population'> & Pick<Finding, 'page_id' | 'identity' | 'site' | 'defect'>
  const buckets = new Map(strata.map((stratum, index) => [cellKey(stratum), {
    index,
    take: quotas[index]!,
    seen: 0,
    random: rng(`${seed}\0${cellKey(stratum)}`),
    rows: [] as Candidate[],
  }]))
  const candidates = db.prepare(`
    SELECT ${stratification}, page_id, identity, site, defect FROM findings WHERE run_id = ? ORDER BY page_id, identity
  `)
  for (const raw of candidates.iterate(runId)) {
    const row = raw as unknown as Candidate
    const bucket = buckets.get(cellKey(row))!
    if (!bucket.take)
      continue
    bucket.seen++
    const index = bucket.rows.length < bucket.take ? bucket.rows.length : Math.floor(bucket.random() * bucket.seen)
    if (index < bucket.take)
      bucket.rows[index] = row
  }

  const chosen = [...buckets.values()].flatMap(bucket => bucket.rows.map(row => ({
    row,
    stratum: bucket.index,
    id: sha256(`${seed}\0${run.corpus_sha256}\0${runId}\0${row.page_id}\0${row.identity}`).slice(0, 24),
  }))).sort((a, b) => a.id.localeCompare(b.id))
  const blind = chosen.map(({ row, id }) => {
    const finding = get<Pick<Finding, 'url' | 'evidence'>>(db, `
      SELECT url, evidence FROM findings WHERE run_id = ? AND page_id = ? AND identity = ?
    `, runId, row.page_id, row.identity)!
    const facts = JSON.parse(finding.evidence) as Observations
    const url = new URL(finding.url)
    url.search = ''
    url.hash = ''
    return {
      id,
      url: url.href,
      locator: facts.locator,
      tag: facts.tag,
      attributes: facts.attributes,
      text: facts.text,
      nearby_text: facts.nearby_text,
      referenced_text: facts.referenced_text,
      page_title: facts.page_title,
      document_language: facts.document_language,
      page_excerpt: facts.page_excerpt,
      supplied_text: facts.supplied_text,
      visible_label: facts.visible_label,
      adjacent_text: facts.adjacent_text,
      target_path: facts.target_path,
    }
  })
  const key: SampleKey = {
    purpose: 'evaluation-only',
    schema: 1,
    run_id: runId,
    corpus_sha256: run.corpus_sha256,
    seed,
    strata,
    selected: chosen.map(({ id, row, stratum }) => ({ id, stratum, site: row.site, defect: row.defect })),
  }
  return { blind, key }
}

export function parseJudgeRows(input: string): JudgeRow[] {
  return input.split(LINES).filter(line => line.trim()).map((line, index) => {
    const row = JSON.parse(line) as JudgeRow
    if (!row || typeof row.id !== 'string' || !(row.defects === null || (Array.isArray(row.defects) && row.defects.every(defect => typeof defect === 'string' && DEFECT_SLUG.test(defect)))))
      throw new Error(`Invalid judge row ${index + 1}. Supply id and defects, or null for insufficient evidence.`)
    return { id: row.id, defects: row.defects }
  })
}

export function bootstrapSiteRatio(sites: { numerator: number, denominator: number }[], seed: string): readonly [number, number] | null {
  if (sites.length < 2)
    return null
  const random = rng(seed)
  const values: number[] = []
  for (let iteration = 0; iteration < 1000; iteration++) {
    let numerator = 0
    let denominator = 0
    for (const _site of sites) {
      const row = sites[Math.floor(random() * sites.length)]!
      numerator += row.numerator
      denominator += row.denominator
    }
    values.push(numerator / denominator)
  }
  values.sort((a, b) => a - b)
  return [values[25]!, values[974]!] as const
}

interface PrecisionGroup {
  field: string
  value: string
  population: number
  covered: number
  picked: number
  graded: number
  correct: number
  sites: number
  population_coverage: number
  precision: number | null
  ci_95: readonly [number, number] | null
  below_90: boolean | null
}

interface Precision {
  purpose: 'evaluation-only'
  run_id: string
  corpus_sha256: string
  submitted: number
  ungraded: number
  insufficient_evidence: number
  bootstrap_resamples: number
  groups: PrecisionGroup[]
}

export function scoreSample(key: SampleKey, judgements: JudgeRow[]): Precision {
  if (key?.schema !== 1 || key.purpose !== 'evaluation-only' || !Array.isArray(key.strata) || !Array.isArray(key.selected))
    throw new Error('Supply the evaluation key generated by sample.')
  const known = new Set(key.selected.map(item => item.id))
  const grade = new Map<string, string[] | null>()
  for (const row of judgements) {
    if (!known.has(row.id) || grade.has(row.id))
      throw new Error(`Unknown or duplicate sample ID: ${row.id}`)
    grade.set(row.id, row.defects)
  }
  const counts = new Map<number, { picked: number, graded: number }>()
  for (const row of key.selected) {
    const count = counts.get(row.stratum) ?? { picked: 0, graded: 0 }
    count.picked++
    if (grade.get(row.id) != null)
      count.graded++
    counts.set(row.stratum, count)
  }
  const groups = new Map<string, {
    field: string
    value: string
    population: number
    covered: number
    picked: number
    graded: number
    correct: number
    sites: Map<string, { numerator: number, denominator: number }>
  }>()
  const groupKeys = (row: Stratum) => [
    ['overall', 'all'],
    ['source', row.source],
    ['head', row.head],
    ['rule_id', row.rule_id],
    ['status', row.status],
  ] as const
  for (const [index, row] of key.strata.entries()) {
    for (const [field, value] of groupKeys(row)) {
      const label = `${field}:${value}`
      const group = groups.get(label) ?? { field, value, population: 0, covered: 0, picked: 0, graded: 0, correct: 0, sites: new Map() }
      group.population += row.population
      if (counts.get(index)?.graded)
        group.covered += row.population
      groups.set(label, group)
    }
  }
  for (const row of key.selected) {
    const stratum = key.strata[row.stratum]
    if (!stratum)
      throw new Error('Sample key contains an unknown stratum.')
    const defects = grade.get(row.id)
    for (const [field, value] of groupKeys(stratum)) {
      const group = groups.get(`${field}:${value}`)!
      group.picked++
      if (defects == null)
        continue
      group.graded++
      const correct = Number(defects.includes(row.defect))
      group.correct += correct
      const weight = stratum.population / counts.get(row.stratum)!.graded
      const site = group.sites.get(row.site) ?? { numerator: 0, denominator: 0 }
      site.numerator += correct * weight
      site.denominator += weight
      group.sites.set(row.site, site)
    }
  }
  return {
    purpose: 'evaluation-only',
    run_id: key.run_id,
    corpus_sha256: key.corpus_sha256,
    submitted: grade.size,
    ungraded: key.selected.length - grade.size,
    insufficient_evidence: [...grade.values()].filter(defects => defects === null).length,
    bootstrap_resamples: 1000,
    groups: Array.from(groups.values(), ({ sites, ...group }) => {
      const rows = [...sites.values()]
      const precision = rows.length
        ? rows.reduce((sum, row) => sum + row.numerator, 0) / rows.reduce((sum, row) => sum + row.denominator, 0)
        : null
      return {
        ...group,
        sites: sites.size,
        population_coverage: group.covered / group.population,
        precision,
        ci_95: bootstrapSiteRatio(rows, `${key.seed}\0${group.field}\0${group.value}`),
        below_90: precision === null ? null : precision < 0.90,
      }
    }),
  }
}
