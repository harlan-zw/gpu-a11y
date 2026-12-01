import type { SQLInputValue } from 'node:sqlite'
import type { Manifest } from './targets.ts'
import { randomUUID } from 'node:crypto'
import { mkdirSync } from 'node:fs'
import { mkdir, readFile, rename, rm, writeFile } from 'node:fs/promises'
import { dirname, join } from 'node:path'
import { DatabaseSync } from 'node:sqlite'
import { promisify } from 'node:util'
import { gunzip, gzip } from 'node:zlib'
import { sha256 } from './targets.ts'

const SHA256_HEX = /^[a-f\d]{64}$/
const HEADER_CHARSET = /charset\s*=\s*["']?([\w-]+)/i
const META_CHARSET = /<meta\s[^>]*?charset\s*=\s*["']?([\w-]+)/i

export interface Snapshot {
  id: number
  site: string
  url: string
  stack: string
  lang: string
  hash: string
  content_type: string
}

const zip = promisify(gzip)
const unzip = promisify(gunzip)
export const MAX_HTML = 2 * 1024 * 1024

export function openCorpus(dir: string): { db: DatabaseSync, close: () => void } {
  mkdirSync(dir, { recursive: true })
  const db = new DatabaseSync(join(dir, 'corpus.sqlite'))
  db.exec(`
    PRAGMA journal_mode = WAL;
    PRAGMA busy_timeout = 5000;
    CREATE TABLE IF NOT EXISTS corpus (
      id INTEGER PRIMARY KEY CHECK (id = 1),
      manifest_hash TEXT NOT NULL,
      manifest_json TEXT NOT NULL,
      sealed INTEGER NOT NULL DEFAULT 0
    ) STRICT;
    CREATE TABLE IF NOT EXISTS sites (
      site TEXT PRIMARY KEY,
      position INTEGER NOT NULL UNIQUE,
      home TEXT NOT NULL,
      active INTEGER NOT NULL DEFAULT 0,
      planned INTEGER NOT NULL DEFAULT 0
    ) STRICT;
    CREATE TABLE IF NOT EXISTS pages (
      id INTEGER PRIMARY KEY,
      site TEXT NOT NULL REFERENCES sites(site),
      requested_url TEXT NOT NULL,
      kind TEXT NOT NULL,
      attempts INTEGER NOT NULL DEFAULT 0,
      state TEXT NOT NULL DEFAULT 'pending' CHECK (state IN ('pending', 'cached', 'skipped')),
      url TEXT,
      status INTEGER,
      reason TEXT,
      stack TEXT,
      lang TEXT,
      hash TEXT,
      content_type TEXT,
      fetched_at TEXT,
      UNIQUE(site, requested_url)
    ) STRICT;
    CREATE INDEX IF NOT EXISTS pages_site_state ON pages(site, state);
    CREATE TABLE IF NOT EXISTS retry_after (
      page_id INTEGER PRIMARY KEY REFERENCES pages(id),
      at INTEGER NOT NULL
    ) STRICT;
    CREATE TABLE IF NOT EXISTS runs (
      run_id TEXT PRIMARY KEY,
      corpus_sha256 TEXT NOT NULL,
      gpu_a11y_version TEXT NOT NULL,
      engine_sha256 TEXT NOT NULL,
      weights_sha256 TEXT NOT NULL,
      pages_audited INTEGER NOT NULL,
      elements_audited INTEGER NOT NULL,
      duration_ms INTEGER NOT NULL
    ) STRICT;
    CREATE TABLE IF NOT EXISTS audit_pages (
      run_id TEXT NOT NULL REFERENCES runs(run_id),
      page_id INTEGER NOT NULL REFERENCES pages(id),
      elements INTEGER NOT NULL,
      PRIMARY KEY (run_id, page_id)
    ) STRICT, WITHOUT ROWID;
    CREATE TABLE IF NOT EXISTS findings (
      run_id TEXT NOT NULL REFERENCES runs(run_id),
      page_id INTEGER NOT NULL REFERENCES pages(id),
      identity TEXT NOT NULL,
      site TEXT NOT NULL,
      url TEXT NOT NULL,
      stack TEXT NOT NULL,
      head TEXT NOT NULL,
      role TEXT NOT NULL,
      rule_id TEXT NOT NULL,
      defect TEXT NOT NULL,
      source TEXT NOT NULL,
      confidence REAL NOT NULL,
      status TEXT NOT NULL,
      acc_name TEXT NOT NULL,
      visible_label TEXT NOT NULL,
      adjacent_text TEXT NOT NULL,
      url_hint TEXT NOT NULL,
      selector TEXT NOT NULL,
      normalized_pattern TEXT NOT NULL,
      evidence TEXT NOT NULL,
      PRIMARY KEY (run_id, page_id, identity)
    ) STRICT, WITHOUT ROWID;
    CREATE INDEX IF NOT EXISTS findings_cluster ON findings(run_id, rule_id, defect, source, role, normalized_pattern);
  `)
  return { db, close: () => db.close() }
}

export function get<T>(db: DatabaseSync, sql: string, ...args: SQLInputValue[]): T | undefined {
  return db.prepare(sql).get(...args) as T | undefined
}

export function all<T>(db: DatabaseSync, sql: string, ...args: SQLInputValue[]): T[] {
  return db.prepare(sql).all(...args) as T[]
}

export function transaction<T>(db: DatabaseSync, execute: () => T): T {
  db.exec('BEGIN IMMEDIATE')
  try {
    const value = execute()
    db.exec('COMMIT')
    return value
  }
  catch (error) {
    db.exec('ROLLBACK')
    throw error
  }
}

export function initManifest(db: DatabaseSync, manifest: Manifest): void {
  const json = JSON.stringify(manifest)
  const hash = sha256(json)
  transaction(db, () => {
    const record = get<{ manifest_hash: string }>(db, 'SELECT manifest_hash FROM corpus')
    if (record) {
      if (record.manifest_hash !== hash)
        throw new Error('This cache belongs to another target manifest. Use a different --cache directory.')
      return
    }
    db.prepare('INSERT INTO corpus (id, manifest_hash, manifest_json) VALUES (1, ?, ?)').run(hash, json)
    const insert = db.prepare('INSERT INTO sites (site, position, home) VALUES (?, ?, ?)')
    manifest.targets.forEach((target, index) => insert.run(target.site, index, target.url))
  })
}

export function lockCrawl(dir: string): () => void {
  const lock = new DatabaseSync(join(dir, 'crawl-lock.sqlite'))
  try {
    // A process exit releases SQLite's lock without a lease or PID cleanup.
    lock.exec('BEGIN EXCLUSIVE')
    return () => lock.close()
  }
  catch (error) {
    lock.close()
    throw new Error('Cannot lock this cache for crawling.', { cause: error })
  }
}

function blobPath(dir: string, hash: string): string {
  if (!SHA256_HEX.test(hash))
    throw new Error('Invalid snapshot SHA-256.')
  return join(dir, 'snapshots', hash.slice(0, 2), `${hash}.html.gz`)
}

export async function cacheHtml(dir: string, bytes: Uint8Array): Promise<string> {
  const hash = sha256(bytes)
  const file = blobPath(dir, hash)
  const temporary = `${file}.${randomUUID()}.tmp`
  await mkdir(dirname(file), { recursive: true })
  try {
    await writeFile(temporary, await zip(bytes, { level: 3 }), { flush: true })
    await rename(temporary, file)
  }
  finally {
    await rm(temporary, { force: true })
  }
  return hash
}

export function decodeHtml(bytes: Uint8Array, contentType: string): string {
  const header = HEADER_CHARSET.exec(contentType)?.[1]
  const prefix = new TextDecoder().decode(bytes.subarray(0, 1024))
  const meta = META_CHARSET.exec(prefix)?.[1]
  const encoding = (header ?? meta ?? 'utf-8').toLowerCase()
  try {
    return new TextDecoder(encoding).decode(bytes)
  }
  catch (error) {
    if (!(error instanceof RangeError))
      throw error
    return new TextDecoder().decode(bytes)
  }
}

export async function readSnapshot(dir: string, page: Pick<Snapshot, 'hash' | 'content_type'>): Promise<string> {
  const bytes = await unzip(await readFile(blobPath(dir, page.hash)), { maxOutputLength: MAX_HTML })
  if (sha256(bytes) !== page.hash)
    throw new Error(`Snapshot failed SHA-256 verification: ${page.hash}`)
  return decodeHtml(bytes, page.content_type)
}
