import { mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, describe, expect, it } from 'vitest'
import { auditCorpus } from '../bench/corpus-10k/audit.ts'
import { crawlCorpus } from '../bench/corpus-10k/crawl.ts'
import { diffRuns, reportRun } from '../bench/corpus-10k/report.ts'
import { sampleRun, scoreSample } from '../bench/corpus-10k/sample.ts'
import { openCorpus } from '../bench/corpus-10k/store.ts'
import { blocklistFrom, buildTargets } from '../bench/corpus-10k/targets.ts'
import { auditHtml } from '../src/index.ts'

const home = '<html lang="en"><title>Home</title><body><nav><a href="/docs"><img src="/test.png"></a><a href="/contact">Contact</a></nav></body></html>'
const roots: string[] = []
afterEach(() => {
  for (const dir of roots.splice(0))
    rmSync(dir, { recursive: true, force: true })
})

function fixture() {
  const dir = mkdtempSync(join(tmpdir(), 'corpus-'))
  roots.push(dir)
  const blocked = blocklistFrom(['training.example.org'])
  const manifest = buildTargets('1,example.com\n1001,example.net\n', blocked, { count: 2, reserve: 0, seed: 'test', lang: '*', holdout: 1 })
  const { db, close } = openCorpus(dir)
  return { dir, manifest, db, close }
}

describe('corpus runner', () => {
  it('excludes registrable domains, private-suffix tenant aliases and named dataset sites', () => {
    const blocked = blocklistFrom(['https://www.Example.co.uk/path', 'tranco10k:foo.github.io', 'm2w_test:somebrand'])
    const csv = '1,shop.example.co.uk\n2,www.foo.github.io\n3,bar.github.io\n8,somebrand.com.au\n20,another.org'
    const options = { count: 2, reserve: 0, seed: 'test', lang: 'en', holdout: 1 }
    const manifest = buildTargets(csv, blocked, options)
    expect(manifest.targets.map(target => target.site).sort()).toEqual(['another.org', 'bar.github.io'])
    expect(buildTargets(csv, blocked, options)).toEqual(manifest)
  })

  it('resumes only unfinished URLs after reopening SQLite and rejects cross-site redirects', async () => {
    const { db, close, dir, manifest } = fixture()
    const requests: string[] = []
    const abort = new AbortController()
    const fetcher = async (url: URL) => {
      requests.push(url.href)
      if (url.pathname === '/robots.txt' || url.pathname === '/sitemap.xml')
        return new Response(null, { status: 404 })
      if (url.pathname === '/docs' && !abort.signal.aborted) {
        abort.abort()
        throw new Error('disconnected')
      }
      if (url.pathname === '/contact')
        return new Response(null, { status: 302, headers: { location: 'https://training.example.org/' } })
      return new Response(home, { headers: { 'content-type': 'text/html' } })
    }
    try {
      await crawlCorpus(db, dir, manifest, { fetcher, signal: abort.signal, concurrency: 1, minDelayMs: 0 })
    }
    finally {
      close()
    }
    const before = requests.length
    const reopened = openCorpus(dir)
    try {
      const result = await crawlCorpus(reopened.db, dir, manifest, { fetcher, concurrency: 1, minDelayMs: 0 })
      expect(result.sites_cached).toBe(2)
      expect(requests.filter(url => new URL(url).hostname === 'example.com' && new URL(url).pathname === '/')).toHaveLength(1)
      expect(requests.slice(before).some(url => url.endsWith('/docs'))).toBe(true)
      expect(requests.some(url => url.includes('training.example.org'))).toBe(false)
    }
    finally {
      reopened.close()
    }
  })

  it('replays identical snapshots offline, diffs findings, and deduplicates recurring layout', async () => {
    const { db, close, dir, manifest } = fixture()
    try {
      await crawlCorpus(db, dir, manifest, { minDelayMs: 0, fetcher: async (url) => {
        if (url.pathname === '/robots.txt' || url.pathname === '/sitemap.xml')
          return new Response(null, { status: 404 })
        return new Response(home, { headers: { 'content-type': 'text/html' } })
      } })
      const engine = {
        version: 'fixture',
        weightsSha256: 'a'.repeat(64),
        engineSha256: 'b'.repeat(64),
        audit: (html: string) => auditHtml(html, { mode: 'rules' }),
      }
      const before = await auditCorpus(db, dir, 'before', engine)
      const after = await auditCorpus(db, dir, 'after', {
        ...engine,
        audit: (html) => {
          const result = engine.audit(html)
          return { total: result.total, findings: [] }
        },
      })
      expect(before.pages_audited).toBe(6)
      expect(before.corpus_sha256).toBe(after.corpus_sha256)
      const diff = diffRuns(db, 'before', 'after')
      expect(diffRuns(db, 'after', 'before').added).toEqual(diff.removed)
      expect(diff.removed.length).toBeGreaterThan(0)
      expect(diff.added).toEqual([])
      expect(diffRuns(db, 'before', 'before').removed).toEqual([])
      const report = reportRun(db, 'before')
      expect(report.clusters.some(cluster => cluster.sites === 2 && cluster.layout_repeats >= 2)).toBe(true)

      const sample = sampleRun(db, 'before', 300, 'judge')
      const sampleRow = sample.blind[0]!
      expect(sampleRow.url).toMatch(/^https:/)
      expect(sampleRow).not.toHaveProperty('confidence')
      expect(sampleRow).not.toHaveProperty('source')
      expect(sampleRow).not.toHaveProperty('rule_id')
      expect(sampleRow).not.toHaveProperty('defect')
      expect(sampleRow).not.toHaveProperty('head')
      expect(sampleRow).not.toHaveProperty('status')
      const precision = scoreSample(sample.key, sample.blind.map(({ id }) => ({ id, defects: [] })))
      expect(precision.groups.some(group => group.precision === 0 && group.below_90)).toBe(true)
    }
    finally {
      close()
    }
  })
})
