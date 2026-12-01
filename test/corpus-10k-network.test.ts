import { mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { expect, it } from 'vitest'
import { crawlCorpus } from '../bench/corpus-10k/crawl.ts'
import { openCorpus } from '../bench/corpus-10k/store.ts'
import { blocklistFrom, buildTargets } from '../bench/corpus-10k/targets.ts'

it.each([
  { policyPath: '/robots.txt', expectedPages: 2 },
  { policyPath: '/custom-policy.txt', expectedPages: 0 },
])('applies the correct policy after a www redirect ($policyPath)', async ({ policyPath, expectedPages }) => {
  const dir = mkdtempSync(join(tmpdir(), 'corpus-network-'))
  const { db, close } = openCorpus(dir)
  const manifest = buildTargets('1,example.com', blocklistFrom([]), { count: 1, reserve: 0, seed: 'network', lang: '*', holdout: 1 })
  const requested: string[] = []
  try {
    const result = await crawlCorpus(db, dir, manifest, {
      minDelayMs: 0,
      fetcher: async (url) => {
        requested.push(url.href)
        if (url.hostname === 'example.com') {
          const path = url.pathname === '/robots.txt' ? policyPath : url.pathname
          return new Response(null, { status: 301, headers: { location: `https://www.example.com${path}` } })
        }
        if (url.pathname === policyPath)
          return new Response('User-agent: *\nDisallow: /contact')
        if (url.pathname === '/robots.txt')
          return new Response('User-agent: *\nDisallow: /')
        return new Response('<html lang="en"><a href="/docs">Docs</a><a href="/contact">Contact</a></html>', {
          headers: { 'content-type': 'text/html' },
        })
      },
    })
    expect(requested.filter(url => url === 'https://www.example.com/robots.txt')).toHaveLength(1)
    expect(requested).not.toContain('https://www.example.com/contact')
    expect(result.pages_cached).toBe(expectedPages)
  }
  finally {
    close()
    rmSync(dir, { recursive: true, force: true })
  }
})

it('discovers links from the cached homepage after an interruption', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'corpus-network-'))
  const { db, close } = openCorpus(dir)
  const manifest = buildTargets('1,example.com', blocklistFrom([]), { count: 1, reserve: 0, seed: 'network', lang: '*', holdout: 1 })
  const abort = new AbortController()
  const requests: string[] = []
  const fetcher = async (url: URL): Promise<Response> => {
    requests.push(url.pathname)
    if (url.pathname === '/sitemap.xml' && !abort.signal.aborted)
      abort.abort()
    if (url.pathname === '/robots.txt' || url.pathname === '/sitemap.xml')
      return new Response(null, { status: 404 })
    return new Response('<html lang="en"><a href="/docs">Docs</a></html>', {
      headers: { 'content-type': 'text/html' },
    })
  }
  try {
    const options = { minDelayMs: 0, fetcher }
    const partial = await crawlCorpus(db, dir, manifest, { ...options, signal: abort.signal })
    const complete = await crawlCorpus(db, dir, manifest, options)
    expect(partial.pages_cached).toBe(1)
    expect(complete.pages_cached).toBe(2)
    expect(requests.filter(path => path === '/')).toHaveLength(1)
    expect(requests).toContain('/docs')
  }
  finally {
    close()
    rmSync(dir, { recursive: true, force: true })
  }
})
