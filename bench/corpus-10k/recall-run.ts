import type { IncomingMessage, ServerResponse } from 'node:http'
import type { RecallCapture, RecallPage } from './recall-sample.ts'
import type { RecallCase } from './recall-score.ts'
import type { Snapshot } from './store.ts'
import { spawn } from 'node:child_process'
import { randomUUID } from 'node:crypto'
import { once } from 'node:events'
import { existsSync } from 'node:fs'
import { link, mkdir, readFile, rename, rm, writeFile } from 'node:fs/promises'
import { createServer } from 'node:http'
import { createRequire } from 'node:module'
import { join } from 'node:path'
import { DatabaseSync } from 'node:sqlite'
import { loadDefaultModelSync } from '../../src/node-loader.ts'
import { evaluateRecallPage, RECALL_FAMILIES, selectRecallElements, selectRecallPages } from './recall-sample.ts'
import { get, readSnapshot } from './store.ts'
import { sha256 } from './targets.ts'

interface RecallRunOptions {
  cache: string
  folder: string
  pages: number
  size: number
  seed: string
  lanes: number
  exclusions: readonly string[]
}

interface RecallManifest {
  schema: 1
  seed: string
  size: number
  captureSha256: string
  pages: RecallPage[]
}

interface CaptureRecipe {
  script: string
  axeSource: string
}

export interface RecallKey {
  schema: 1
  samples: number
  pages: number
  weightsSha256: string
  axeVersion: string
  chromiumVersion: string
  blindSha256: string
  cases: RecallCase[]
}

const MAX_CAPTURE_BYTES = 32 * 1024 * 1024
const ROUTE = /^\/(page|result)\/(\d+)$/
const REQUIRE = createRequire(import.meta.url)
const BROWSER_RUNNER = new URL('./recall-browser.js', import.meta.url)
const WEIGHTS = new URL('../../weights/gpu_a11y_v8_int8.bin', import.meta.url)
const EMAIL = /[\w.+-]+@[\w.-]+\.[a-z]{2,}/gi
const WEB_URL = /https?:\/\/[^\s<>"]+/gi

async function readExclusionSites(files: readonly string[]): Promise<Set<string>> {
  const sites = new Set<string>()
  for (const file of files) {
    const parsed: unknown = JSON.parse(await readFile(file, 'utf8'))
    const rows = typeof parsed === 'object' && parsed !== null && 'pages' in parsed ? parsed.pages : parsed
    if (!Array.isArray(rows))
      throw new Error('An exclusion file must contain site names, page records, or a recall manifest.')
    for (const value of rows) {
      const site: unknown = typeof value === 'object' && value !== null && 'site' in value ? value.site : value
      if (typeof site !== 'string' || !site.trim())
        throw new Error('Each exclusion needs a site.')
      sites.add(site.toLowerCase())
    }
  }
  return sites
}

async function writeFrozen(file: string, content: string): Promise<void> {
  if (existsSync(file)) {
    if (await readFile(file, 'utf8') !== content)
      throw new Error('The run directory contains different evaluation data. Choose a new directory.')
    return
  }
  const temporary = `${file}.${randomUUID()}.partial`
  try {
    await writeFile(temporary, content, { mode: 0o600, flag: 'wx' })
    await link(temporary, file)
  }
  catch (error) {
    if ((error as NodeJS.ErrnoException).code !== 'EEXIST')
      throw error
    if (await readFile(file, 'utf8') !== content)
      throw new Error('The run directory contains different evaluation data. Choose a new directory.')
  }
  finally {
    await rm(temporary, { force: true })
  }
}

async function freezeManifest(options: RecallRunOptions, recipe: CaptureRecipe): Promise<RecallManifest> {
  const excluded = await readExclusionSites(options.exclusions)
  const db = new DatabaseSync(join(options.cache, 'corpus.sqlite'), { readOnly: true })
  let snapshots: Snapshot[]
  try {
    if (!get<{ sealed: number }>(db, 'SELECT sealed FROM corpus')?.sealed)
      throw new Error('Use a sealed corpus for recall sampling.')
    snapshots = db.prepare(`
      SELECT id, site, url, stack, lang, hash, content_type
      FROM pages
      WHERE state = 'cached' AND (lang = 'en' OR lang LIKE 'en-%')
      ORDER BY site, id
    `).all() as unknown as Snapshot[]
  }
  finally {
    db.close()
  }
  const manifest: RecallManifest = {
    schema: 1,
    seed: options.seed,
    size: options.size,
    captureSha256: sha256(JSON.stringify(recipe)),
    pages: selectRecallPages(snapshots, excluded, options.pages, options.seed),
  }
  const file = join(options.folder, 'page-manifest.json')
  const data = `${JSON.stringify(manifest, null, 2)}\n`
  await mkdir(options.folder, { recursive: true, mode: 0o700 })
  await writeFrozen(file, data)
  return manifest
}

function validateCapture(value: RecallCapture): void {
  if (value?.offline !== true || typeof value.chromium !== 'string' || !Array.isArray(value.nodes) || !value.attrs || !value.evidence
    || typeof value.axe?.version !== 'string' || !Array.isArray(value.axe.violations) || !Array.isArray(value.axe.incomplete)) {
    throw new Error('Invalid offline Chromium capture.')
  }
  for (const observation of Object.values(value.evidence)) {
    if (!RECALL_FAMILIES.includes(observation.family))
      throw new Error('Invalid inventory family.')
  }
}

async function handleCapture(
  request: IncomingMessage,
  response: ServerResponse,
  cache: string,
  captureDir: string,
  pages: ReadonlyMap<number, RecallPage>,
): Promise<void> {
  if (request.url === '/probe') {
    response.writeHead(200, { 'content-type': 'text/plain' }).end('recall')
    return
  }
  const route = ROUTE.exec(request.url ?? '')
  const page = pages.get(Number(route?.[2]))
  if (!route || !page) {
    response.writeHead(404).end()
    return
  }
  if (route[1] === 'page' && request.method === 'GET') {
    const data = await readSnapshot(cache, page)
    response.writeHead(200, { 'content-type': 'text/plain; charset=utf-8', 'cache-control': 'no-store' }).end(data)
    return
  }
  if (route[1] !== 'result' || request.method !== 'POST') {
    response.writeHead(405).end()
    return
  }
  const chunks: Buffer[] = []
  let count = 0
  for await (const data of request) {
    const chunk = Buffer.from(data)
    count += chunk.length
    if (count > MAX_CAPTURE_BYTES) {
      response.writeHead(413).end()
      return
    }
    chunks.push(chunk)
  }
  const result = Buffer.concat(chunks)
  validateCapture(JSON.parse(result.toString('utf8')))
  const file = join(captureDir, `${page.id}.json`)
  const temporary = `${file}.${randomUUID()}.partial`
  try {
    await writeFile(temporary, result, { mode: 0o600 })
    await rename(temporary, file)
  }
  finally {
    await rm(temporary, { force: true })
  }
  response.writeHead(204).end()
}

async function browserBatch(browser: string, source: string): Promise<string> {
  const child = spawn('dev-browser', ['--headless', '--browser', browser, '--timeout', '240'], { stdio: ['pipe', 'ignore', 'pipe'] })
  let errors = ''
  child.stderr.setEncoding('utf8')
  child.stderr.on('data', (text: string) => {
    errors = (errors + text).slice(-6_000)
  })
  child.stdin.on('error', (error: NodeJS.ErrnoException) => {
    if (error.code !== 'EPIPE')
      child.kill()
  })
  child.stdin.end(source)
  await once(child, 'close')
  return errors.trim()
}

async function capturePages(options: RecallRunOptions, pages: readonly RecallPage[], { script, axeSource }: CaptureRecipe): Promise<string> {
  const dir = join(options.folder, 'captured')
  await mkdir(dir, { recursive: true, mode: 0o700 })
  const fileFor = (id: number): string => join(dir, `${id}.json`)
  const pending = pages.filter(page => !existsSync(fileFor(page.id)))
  if (!pending.length)
    return dir
  const allowed = new Map(pending.map(page => [page.id, page]))
  const server = createServer((request, response) => {
    void handleCapture(request, response, options.cache, dir, allowed).catch((error: unknown) => {
      process.stderr.write(`Capture transport: ${error instanceof Error ? error.message : String(error)}\n`)
      response.writeHead(500).end()
    })
  })
  server.listen(0, '127.0.0.1')
  await once(server, 'listening')
  try {
    const address = server.address()
    if (!address || typeof address === 'string')
      throw new Error('Could not bind the local capture transport.')
    const browser = `gpu-a11y-recall-${sha256(options.folder).slice(0, 10)}`
    const origin = `http://127.0.0.1:${address.port}`
    for (let start = 0; start < pending.length; start += 40) {
      let batch = pending.slice(start, start + 40)
      let errors = ''
      for (let attempt = 0; batch.length && attempt < 2; attempt++) {
        const source = `const origin = ${JSON.stringify(origin)};\nconst pageIds = ${JSON.stringify(batch.map(page => page.id))};\nconst axeSource = ${JSON.stringify(axeSource)};\nconst laneCount = ${options.lanes};\n${script}`
        errors = await browserBatch(browser, source)
        batch = batch.filter(page => !existsSync(fileFor(page.id)))
      }
      if (batch.length)
        throw new Error(`Chromium did not capture pages ${batch.map(page => page.id).join(', ')}. ${errors}`)
      process.stderr.write(`Captured ${Math.min(start + 40, pending.length)} of ${pending.length} pending pages.\n`)
    }
  }
  finally {
    server.close()
    server.closeAllConnections()
  }
  return dir
}

export function parseRecallKey(value: unknown): RecallKey {
  if (typeof value !== 'object' || value === null || !('schema' in value) || value.schema !== 1
    || !('cases' in value) || !Array.isArray(value.cases) || !('samples' in value) || value.samples !== value.cases.length
    || !('chromiumVersion' in value) || typeof value.chromiumVersion !== 'string') {
    throw new Error('Supply the private key from recall-sample.')
  }
  return value as RecallKey
}

export async function runRecallSample(options: RecallRunOptions): Promise<{ samples: number, pages: number, folder: string }> {
  if (!Number.isInteger(options.size) || options.size < 1
    || !Number.isInteger(options.pages) || options.pages < 1 || !options.seed.trim()
    || !Number.isInteger(options.lanes) || options.lanes < 1 || options.lanes > 8) {
    throw new Error('Choose positive element and site counts, 1 to 8 workers, and a seed.')
  }
  const [script, axeSource] = await Promise.all([readFile(BROWSER_RUNNER, 'utf8'), readFile(REQUIRE.resolve('axe-core/axe.min.js'), 'utf8')])
  const recipe = { script, axeSource }
  const manifest = await freezeManifest(options, recipe)
  const captureDir = await capturePages(options, manifest.pages, recipe)
  const loadCapture = async (page: RecallPage): Promise<RecallCapture> => {
    const capture = JSON.parse(await readFile(join(captureDir, `${page.id}.json`), 'utf8')) as RecallCapture
    validateCapture(capture)
    return capture
  }
  const inventories = []
  for (const page of manifest.pages)
    inventories.push({ page, evidence: (await loadCapture(page)).evidence })
  const selection = selectRecallElements(inventories, manifest.size, manifest.seed)
  const byPage = Map.groupBy(selection, row => row.page.id)
  const loaded = loadDefaultModelSync()
  if (loaded._tag === 'Err')
    throw new Error(loaded.error.message)
  const model = loaded.value
  const blindRows = []
  const cases = []
  const axeVersions = new Set<string>()
  const chromiumVersions = new Set<string>()
  for (const page of manifest.pages) {
    const capture = await loadCapture(page)
    axeVersions.add(capture.axe.version)
    chromiumVersions.add(capture.chromium)
    const batch = byPage.get(page.id)
    if (!batch)
      continue
    const evaluated = evaluateRecallPage(batch, capture, model)
    blindRows.push(...evaluated.blind)
    cases.push(...evaluated.cases)
  }
  if (axeVersions.size !== 1 || chromiumVersions.size !== 1)
    throw new Error('Captured pages use different Chromium or axe versions.')
  const blind = `${blindRows.sort((left, right) => left.id.localeCompare(right.id)).map(row =>
    JSON.stringify(row, (_key, value: unknown) => typeof value === 'string' ? value.replace(EMAIL, '[email]').replace(WEB_URL, '[url]') : value),
  ).join('\n')}\n`
  const key: RecallKey = {
    schema: 1,
    samples: blindRows.length,
    pages: manifest.pages.length,
    weightsSha256: sha256(await readFile(WEIGHTS)),
    axeVersion: [...axeVersions][0]!,
    chromiumVersion: [...chromiumVersions][0]!,
    blindSha256: sha256(blind),
    cases: cases.sort((left, right) => left.id.localeCompare(right.id)),
  }
  await writeFrozen(join(options.folder, 'blind.jsonl'), blind)
  await writeFrozen(join(options.folder, 'private-key.json'), `${JSON.stringify(key, null, 2)}\n`)
  return { samples: key.samples, pages: key.pages, folder: options.folder }
}
