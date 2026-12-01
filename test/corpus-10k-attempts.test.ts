import type { FetchPage } from '../bench/corpus-10k/network.ts'
import { mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, expect, it } from 'vitest'
import { crawlCorpus } from '../bench/corpus-10k/crawl.ts'
import { openCorpus } from '../bench/corpus-10k/store.ts'
import { blocklistFrom, buildTargets } from '../bench/corpus-10k/targets.ts'

const roots: string[] = []
afterEach(() => {
  for (const dir of roots.splice(0))
    rmSync(dir, { recursive: true, force: true })
})

function fixture() {
  const dir = mkdtempSync(join(tmpdir(), 'corpus-attempts-'))
  roots.push(dir)
  const manifest = buildTargets('1,example.com\n1001,example.net\n10001,fixture-reserve.org', blocklistFrom([]), {
    count: 2,
    reserve: 1,
    seed: 'attempts',
    lang: '*',
    holdout: 1,
  })
  let time = Date.UTC(2026, 10, 29)
  const homes: string[] = []
  const fetcher: FetchPage = async (url) => {
    if (url.pathname !== '/')
      return new Response(null, { status: 404 })
    homes.push(url.hostname)
    const count = homes.filter(host => host === url.hostname).length
    if (url.hostname === manifest.targets[0]!.site && count <= 2)
      return new Response(null, { status: 503, headers: count === 2 ? { 'retry-after': '120' } : {} })
    return new Response('<html lang="en"><title>Home</title></html>', { headers: { 'content-type': 'text/html' } })
  }
  const options = { fetcher, concurrency: 1, minDelayMs: 0, now: () => time += 1000 }
  return { dir, manifest, homes, options }
}

it('uses the next reserve after a site spends its final configured attempt', async () => {
  const { dir, manifest, homes, options } = fixture()
  const { db, close } = openCorpus(dir)
  try {
    const result = await crawlCorpus(db, dir, manifest, { ...options, maxAttempts: 2 })
    expect(result).toMatchObject({ sealed: true, sites_cached: 2, sites_attempted: 3, retry_at: null })
    expect(homes.filter(host => host === manifest.targets[0]!.site)).toHaveLength(2)
    expect(homes.filter(host => host === manifest.targets[2]!.site)).toHaveLength(1)
  }
  finally {
    close()
  }
})

it('clears a deferred retry already past the new attempt limit on resume', async () => {
  const { dir, manifest, homes, options } = fixture()
  const { db, close } = openCorpus(dir)
  try {
    const partial = await crawlCorpus(db, dir, manifest, options)
    expect(partial).toMatchObject({ sealed: false, sites_cached: 1 })
    expect(partial.retry_at).not.toBeNull()
  }
  finally {
    close()
  }

  const resumed = openCorpus(dir)
  try {
    const result = await crawlCorpus(resumed.db, dir, manifest, { ...options, maxAttempts: 2 })
    expect(result).toMatchObject({ sealed: true, sites_cached: 2, sites_attempted: 3, retry_at: null })
    expect(homes.filter(host => host === manifest.targets[0]!.site)).toHaveLength(2)
  }
  finally {
    resumed.close()
  }
})
