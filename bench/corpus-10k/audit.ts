import type { DatabaseSync } from 'node:sqlite'
import type { AuditOptions, PageAuditReport } from '../../src/types.ts'
import type { Evidence } from './evidence.ts'
import type { Snapshot } from './store.ts'
import { createHash } from 'node:crypto'
import { existsSync, globSync } from 'node:fs'
import { readFile } from 'node:fs/promises'
import { dirname, join, resolve } from 'node:path'
import { pathToFileURL } from 'node:url'
import { evidenceFrom } from './evidence.ts'
import { all, get, readSnapshot } from './store.ts'
import { sha256 } from './targets.ts'

const ABSOLUTE_URL = /https?:\/\/\S+/gu
const HEX_ID = /\b[\da-f]{12,}\b/gu
const NUMBERS = /\p{N}+/gu
const WHITESPACE = /\s+/gu
const QUERY_OR_FRAGMENT = /[?#]/
const RUN_ID = /^[a-z\d][\w.-]{0,127}$/i

export interface Engine {
  version: string
  engineSha256: string
  weightsSha256: string
  audit: (html: string) => Pick<PageAuditReport, 'findings' | 'total'> & Partial<Pick<PageAuditReport, 'entries'>>
}

export interface Run {
  run_id: string
  corpus_sha256: string
  gpu_a11y_version: string
  engine_sha256: string
  weights_sha256: string
  pages_audited: number
  elements_audited: number
  duration_ms: number
}

export interface Finding {
  page_id: number
  identity: string
  site: string
  url: string
  stack: string
  head: string
  role: string
  rule_id: string
  defect: string
  source: 'rule' | 'model'
  confidence: number
  status: 'fail' | 'review'
  acc_name: string
  visible_label: string
  adjacent_text: string
  url_hint: string
  selector: string
  normalized_pattern: string
  evidence: string
}

export async function loadEngine(packageDir: string, mode: NonNullable<AuditOptions['mode']> = 'hybrid', expectedVersion?: string): Promise<Engine> {
  const pkg = JSON.parse(await readFile(join(packageDir, 'package.json'), 'utf8')) as {
    name?: string
    version?: string
    main?: string
    exports?: { '.': string | { import: string } }
  }
  if (pkg.name !== 'gpu-a11y' || !pkg.version || (expectedVersion && expectedVersion !== pkg.version))
    throw new Error(`Expected a local gpu-a11y package${expectedVersion ? ` at version ${expectedVersion}` : ''}.`)
  const entry = pkg.exports?.['.']
  const script = resolve(packageDir, (typeof entry === 'string' ? entry : entry?.import) ?? pkg.main ?? 'dist/index.mjs')
  const build = dirname(script)
  const sources = globSync('**/*.{js,mjs,cjs}', { cwd: build }).sort()
  if (!sources.length)
    throw new Error('Build gpu-a11y first or supply an installed package with --engine.')
  const codeHash = createHash('sha256')
  codeHash.update(`${mode}\0`)
  for (const name of sources)
    codeHash.update(`${name}\0${sha256(await readFile(join(build, name)))}\n`)

  const api = await import(pathToFileURL(script).href) as Partial<typeof import('../../src/index.ts')>
  if (typeof api.auditHtml !== 'function')
    throw new TypeError('This gpu-a11y version does not export auditHtml.')
  const auditHtml = api.auditHtml
  const dir = join(packageDir, 'weights')
  const weight = ['gpu_a11y_v8_int8.bin', 'gpu_a11y_v4_int8.bin'].find(name => existsSync(join(dir, name)))
  if (!weight)
    throw new Error('This gpu-a11y package has no recognized lite weights.')
  const weightsSha256 = sha256(await readFile(join(dir, weight)))
  const metadata = weight.includes('_v8_') ? 'meta_v8.json' : 'meta_v4.json'
  codeHash.update(await readFile(join(dir, metadata)))
  const loaded = mode === 'rules' ? undefined : await api.loadModelFromDir?.(dir)
  if (loaded?._tag === 'Err')
    throw new Error(loaded.error.message)
  return {
    version: pkg.version,
    engineSha256: codeHash.digest('hex'),
    weightsSha256,
    audit: html => auditHtml(html, { mode, model: loaded?.value }),
  }
}

export function readRun(db: DatabaseSync, runId: string): Run {
  const run = get<Run>(db, 'SELECT * FROM runs WHERE run_id = ?', runId)
  if (!run)
    throw new Error(`Unknown audit run: ${runId}`)
  return run
}

function normalizePattern(value: string): string {
  return value.normalize('NFKC').toLowerCase().replace(ABSOLUTE_URL, '<url>').replace(HEX_ID, '<id>').replace(NUMBERS, '#').replace(WHITESPACE, ' ').trim().slice(0, 200) || '<empty>'
}

function auditedFindings(page: Snapshot, html: string, result: ReturnType<Engine['audit']>): Finding[] {
  if (!result.findings.length)
    return []
  const observe = evidenceFrom(html)
  const duplicates = new Map<string, number>()
  const rows: Finding[] = []
  for (const entry of result.entries ?? result.findings) {
    // Consume non-findings as well so repeated elements keep stable locations across engine versions.
    const observed = observe(entry)
    const { input, outcome } = entry
    if (outcome.status === 'pass')
      continue
    const head = entry.head ?? 'accname'
    const key = JSON.stringify([observed.location, head, outcome.ruleId, outcome.defect, outcome.source])
    const ordinal = duplicates.get(key) ?? 0
    duplicates.set(key, ordinal + 1)
    const evidence: Evidence = observed.evidence()
    const context = input.context
    rows.push({
      page_id: page.id,
      identity: sha256(`${key}\0${ordinal}`),
      site: page.site,
      url: page.url,
      stack: page.stack,
      head,
      role: evidence.attributes.role || (head === 'accname' ? input.role : evidence.tag || input.role),
      rule_id: outcome.ruleId,
      defect: outcome.defect,
      source: outcome.source,
      confidence: outcome.confidence,
      status: outcome.status,
      acc_name: input.accName,
      visible_label: context?.visibleLabel ?? '',
      adjacent_text: context?.adjacentVisibleTextNoSelf ?? '',
      url_hint: context?.urlHint ?? '',
      selector: input.selector ?? '',
      normalized_pattern: normalizePattern(input.accName || context?.urlHint || ''),
      evidence: JSON.stringify({
        ...evidence,
        locator: input.line ? { line: input.line, column: input.column ?? null, selector: input.selector ?? '' } : null,
        supplied_text: input.accName.slice(0, 1200),
        visible_label: (context?.visibleLabel ?? '').slice(0, 800),
        adjacent_text: (context?.adjacentVisibleTextNoSelf ?? '').slice(0, 800),
        target_path: (context?.urlHint ?? '').split(QUERY_OR_FRAGMENT, 1)[0],
      }),
    })
  }
  return rows
}

export interface AuditedPage {
  id: number
  total: number
  findings: Finding[]
}

export interface Replay {
  batchSize: number
  score: (pages: Snapshot[]) => Promise<AuditedPage[]>
}

export async function scorePages(dir: string, engine: Engine, pages: Snapshot[]): Promise<AuditedPage[]> {
  const batch = await Promise.all(pages.map(async page => ({ page, html: await readSnapshot(dir, page) })))
  return batch.map(({ page, html }) => {
    const result = engine.audit(html)
    return { id: page.id, total: result.total, findings: auditedFindings(page, html, result) }
  })
}

export async function auditCorpus(
  db: DatabaseSync,
  dir: string,
  runId: string,
  engine: Engine,
  options: { now?: () => number, replay?: Replay } = {},
): Promise<Run> {
  const now = options.now ?? performance.now.bind(performance)
  const started = now()
  if (!RUN_ID.test(runId))
    throw new Error('Use a run ID of 1 to 128 letters, digits, dots, underscores, or hyphens.')
  if (!get<{ sealed: number }>(db, 'SELECT sealed FROM corpus')?.sealed)
    throw new Error('Finish crawling this corpus before auditing.')
  const pages = all<Snapshot>(db, 'SELECT id, site, url, stack, lang, hash, content_type FROM pages WHERE state = \'cached\' ORDER BY site, url')
  if (!pages.length)
    throw new Error('This corpus has no cached HTML pages.')
  const corpusHash = createHash('sha256')
  for (const page of pages)
    corpusHash.update(`${JSON.stringify([page.site, page.url, page.stack, page.lang, page.hash, page.content_type])}\n`)
  const run: Run = {
    run_id: runId,
    corpus_sha256: corpusHash.digest('hex'),
    gpu_a11y_version: engine.version,
    engine_sha256: engine.engineSha256,
    weights_sha256: engine.weightsSha256,
    pages_audited: pages.length,
    elements_audited: 0,
    duration_ms: 0,
  }
  db.exec('BEGIN IMMEDIATE')
  try {
    if (get(db, 'SELECT 1 FROM runs WHERE run_id = ?', runId))
      throw new Error(`Audit run already exists: ${runId}`)
    db.prepare('INSERT INTO runs VALUES (?, ?, ?, ?, ?, ?, 0, 0)')
      .run(runId, run.corpus_sha256, engine.version, engine.engineSha256, engine.weightsSha256, pages.length)
    const pageEntry = db.prepare('INSERT INTO audit_pages VALUES (?, ?, ?)')
    const save = db.prepare('INSERT INTO findings VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)')
    const size = options.replay?.batchSize ?? 8
    for (let offset = 0; offset < pages.length; offset += size) {
      const batch = pages.slice(offset, offset + size)
      const results = await (options.replay ? options.replay.score(batch) : scorePages(dir, engine, batch))
      for (const page of results) {
        pageEntry.run(runId, page.id, page.total)
        run.elements_audited += page.total
        for (const finding of page.findings) {
          save.run(
            runId,
            finding.page_id,
            finding.identity,
            finding.site,
            finding.url,
            finding.stack,
            finding.head,
            finding.role,
            finding.rule_id,
            finding.defect,
            finding.source,
            finding.confidence,
            finding.status,
            finding.acc_name,
            finding.visible_label,
            finding.adjacent_text,
            finding.url_hint,
            finding.selector,
            finding.normalized_pattern,
            finding.evidence,
          )
        }
      }
    }
    run.duration_ms = Math.round(now() - started)
    db.prepare('UPDATE runs SET elements_audited = ?, duration_ms = ? WHERE run_id = ?').run(run.elements_audited, run.duration_ms, runId)
    db.exec('COMMIT')
    return run
  }
  catch (error) {
    db.exec('ROLLBACK')
    throw error
  }
}
