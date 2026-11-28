import type { DatabaseSync } from 'node:sqlite'
import type { FetchPage, ResponseHeaders } from './network.ts'
import type { Manifest } from './targets.ts'
import { setTimeout } from 'node:timers/promises'
import { parse } from 'parse5'
import robotsParser from 'robots-parser'
import { detectProseLanguage, normalizePrimaryLang } from '../../src/checks/page-lang.ts'
import { all, cacheHtml, decodeHtml, get, initManifest, lockCrawl, MAX_HTML, readSnapshot, transaction } from './store.ts'
import { hostname, registeredDomain, sha256 } from './targets.ts'

const HTML_CONTENT_TYPE = /^text\/html(?:\s*;|$)/i
const WORDPRESS_MARKERS = /wp-(?:content|includes)\/|generator["'][^>]*wordpress/i
const SHOPIFY_MARKERS = /cdn\.shopify\.com|Shopify\.theme|x-shopify/i
const NEXT_MARKERS = /\/_next\/|__NEXT_DATA__|Next\.js/i
const NUXT_MARKERS = /\/_nuxt\/|__NUXT__|__NUXT_DATA__/i
const WEBFLOW_MARKERS = /data-wf-(?:page|site)=|webflow\.js|assets\.website-files\.com/i
const REACT_MARKERS = /data-reactroot|react-dom(?:\.min)?\.js|react\.production/i
const GOV_EDU_DOMAIN = /\.(?:gov|edu|ac)(?:\.[a-z]{2})?$/
const DOCS_PATH = /(?:^|\/)(?:docs?|documentation|guides?|developers?|reference|manual|help)(?:[./_-]|$)/i
const FORM_PATH = /(?:^|\/)(?:contacts?|support|feedback|forms?|apply|enquir\w+)(?:[./_-]|$)/i
const PRODUCT_PATH = /(?:^|\/)(?:products?|services?|blogs?|articles?|news|shop|stories)(?:[./_-]|$)/i
const ASSET_PATH = /\.(?:xml|gz|zip|pdf|jpg|png|gif|svg|csv|js|json|webp|mp[34])$/i
const ACTION_PATH = /(?:^|\/)(?:logout|log-out|signout|sign-out|delete|checkout|cart|unsubscribe)(?:[./_-]|$)/i
const SITEMAP_ROOT = /<(?:urlset|sitemapindex)\b/i
const SITEMAP_LOCATION = /<loc>([^<]+)<\/loc>/gi
const SITEMAP_INDEX = /<sitemapindex\b/i
const SECONDS = /^\d+$/

const USER_AGENT = 'gpu-a11y-corpus/1.0 (+https://github.com/harlan-zw/gpu-a11y)'
const ROBOT = 'gpu-a11y-corpus'
const REDIRECTS = new Set([301, 302, 303, 307, 308])
const MAX_ATTEMPTS = 3
const BLOCK_PAGE = /^(?:just a moment[.!…]*|attention required[.!]?|access denied|request blocked|verify you are human|403 forbidden|page not found)$/i

interface CrawlOptions {
  fetcher: FetchPage
  concurrency?: number
  signal?: AbortSignal
  now?: () => number
  minDelayMs?: number
  requestTimeoutMs?: number
  waitForRetries?: boolean
}

interface Page {
  id: number
  requested_url: string
  kind: string
  attempts: number
  state: 'pending' | 'cached' | 'skipped'
  url: string | null
  hash: string | null
  lang: string | null
  content_type: string | null
}

interface Site {
  site: string
  planned: number
}

interface RequestError {
  reason: string
  status: number | null
  retry: boolean
  retryAfter?: string | null
}

type Reply
  = | { _tag: 'Ok', url: URL, bytes: Uint8Array, status: number, headers: ResponseHeaders }
    | { _tag: 'Redirect', url: URL, status: number }
    | { _tag: 'Err', error: RequestError }

type Robots
  = | { _tag: 'Ok', rules: ReturnType<typeof robotsParser> }
    | { _tag: 'Err', error: RequestError }

function failure(reason: string, status: number | null = null, retry = false, retryAfter?: string | null): Extract<Reply, { _tag: 'Err' }> {
  return { _tag: 'Err', error: { reason, status, retry, retryAfter } }
}

function sameSite(url: URL, site: string): boolean {
  return ['https:', 'http:'].includes(url.protocol) && !url.port && !url.username && !url.password
    && hostname(url.hostname) === url.hostname && registeredDomain(url.hostname) === site
}

interface Transport {
  get: (url: URL, site: string, kind: 'page' | 'sitemap') => Promise<Exclude<Reply, { _tag: 'Redirect' }>>
  allowed: (url: URL, site: string) => Promise<Robots>
  resetUnavailablePolicies: () => Promise<void>
}

function transport(options: CrawlOptions, signal: AbortSignal, now: () => number): Transport {
  const robots = new Map<string, Promise<Robots>>()
  const hostLastRequest = new Map<string, number>()

  async function request(url: URL, kind: 'page' | 'robots' | 'sitemap', crawlDelayMs = 0): Promise<Reply> {
    signal.throwIfAborted()
    const pace = Math.max(options.minDelayMs ?? 250, crawlDelayMs)
    const wait = (hostLastRequest.get(url.hostname) ?? -Infinity) + pace - now()
    if (wait > 0)
      await setTimeout(wait, undefined, { signal })
    hostLastRequest.set(url.hostname, now())
    const deadline = AbortSignal.any([signal, AbortSignal.timeout(options.requestTimeoutMs ?? 10_000)])
    let response: Awaited<ReturnType<FetchPage>> | undefined
    try {
      response = await options.fetcher(url, {
        redirect: 'manual',
        headers: {
          'user-agent': USER_AGENT,
          'accept': kind === 'page' ? 'text/html' : kind === 'robots' ? 'text/plain' : '*/*',
        },
        signal: deadline,
      })
      const { status, headers, body } = response
      if (REDIRECTS.has(status)) {
        const location = headers.get('location')
        const next = location ? URL.parse(location, url) : null
        if (next) {
          next.hash = ''
          return { _tag: 'Redirect', url: next, status }
        }
        return failure('invalid redirect', status)
      }
      if (status < 200 || status >= 300)
        return failure(`HTTP ${status}`, status, status === 429 || status === 408 || status >= 500, headers.get('retry-after'))
      if (kind === 'page' && !HTML_CONTENT_TYPE.test(headers.get('content-type') ?? ''))
        return failure('non-HTML response', status)
      const max = kind === 'robots' ? 512 * 1024 : MAX_HTML
      if (Number(headers.get('content-length')) > max)
        return failure('response too large', status)
      const chunks: Uint8Array[] = []
      let size = 0
      if (body) {
        const reader = body.getReader()
        try {
          for (let item = await reader.read(); !item.done; item = await reader.read()) {
            size += item.value.length
            if (size > max)
              return failure('response too large', status)
            chunks.push(item.value)
          }
        }
        finally {
          reader.releaseLock()
        }
      }
      if (!size && kind === 'page')
        return failure('empty HTML response', status)
      return { _tag: 'Ok', url, bytes: Buffer.concat(chunks, size), status, headers }
    }
    catch (error) {
      signal.throwIfAborted()
      const cause = error instanceof Error ? error.cause as { code?: string } | undefined : undefined
      return failure(deadline.aborted ? 'request timed out' : cause?.code ?? (error instanceof Error ? error.message : 'network error'), response?.status ?? null, true)
    }
    finally {
      // A failed or skipped request can leave a body unread.
      if (response?.body && !response.body.locked)
        await response.body.cancel().catch(() => { /* The transport can already be closed. */ })
    }
  }

  async function readRobots(origin: string, site: string): Promise<Robots> {
    const initial = new URL('/robots.txt', origin)
    let url = initial
    for (let hop = 0; hop <= 5; hop++) {
      const reply = await request(url, 'robots')
      if (reply._tag === 'Redirect') {
        if (!sameSite(reply.url, site))
          return failure('cross-site robots redirect', reply.status)
        url = reply.url
        continue
      }
      if (reply._tag === 'Ok')
        return { _tag: 'Ok', rules: robotsParser(initial.href, new TextDecoder().decode(reply.bytes)) }
      if (reply.error.status !== null && [400, 404, 410].includes(reply.error.status))
        return { _tag: 'Ok', rules: robotsParser(initial.href, '') }
      return reply
    }
    return failure('too many robots redirects')
  }

  async function allowed(url: URL, site: string): Promise<Robots> {
    const pending = robots.get(url.origin) ?? readRobots(url.origin, site)
    robots.set(url.origin, pending)
    const result = await pending
    if (result._tag === 'Ok' && result.rules.isAllowed(url.href, ROBOT) !== true)
      return failure('robots.txt disallows URL')
    return result
  }

  async function get(url: URL, site: string, kind: 'page' | 'sitemap'): Promise<Exclude<Reply, { _tag: 'Redirect' }>> {
    for (let hop = 0; hop <= 5; hop++) {
      const policy = await allowed(url, site)
      if (policy._tag === 'Err')
        return policy
      const delay = (policy.rules.getCrawlDelay(ROBOT) ?? 0) * 1000
      if (delay > 30_000)
        return failure('robots.txt crawl delay exceeds 30 seconds')
      const reply = await request(url, kind, delay)
      if (reply._tag !== 'Redirect')
        return reply
      if (!sameSite(reply.url, site))
        return failure('cross-site redirect', reply.status)
      url = reply.url
    }
    return failure('too many redirects')
  }

  return {
    get,
    allowed,
    async resetUnavailablePolicies() {
      for (const [origin, pending] of robots) {
        const policy = await pending
        if (policy._tag === 'Err' && policy.error.retry)
          robots.delete(origin)
      }
    },
  }
}

function inspectHtml(html: string): { links: string[], lang: string, title: string } {
  const document = parse(html)
  const nodes: (typeof document.childNodes)[number][] = [...document.childNodes]
  const links: string[] = []
  let lang = ''
  let prose = ''
  let title = ''
  while (nodes.length) {
    const node = nodes.pop()!
    if ('tagName' in node) {
      if (['script', 'style', 'noscript', 'template'].includes(node.tagName))
        continue
      if (node.tagName === 'title') {
        title = node.childNodes.map(child => 'value' in child ? child.value : '').join('').trim()
      }
      if (node.tagName === 'html')
        lang = normalizePrimaryLang(node.attrs.find(attr => attr.name === 'lang')?.value)
      if (node.tagName === 'a' && !node.attrs.some(attr => attr.name === 'download')) {
        const href = node.attrs.find(attr => attr.name === 'href')?.value
        if (href && links.length < 10_000)
          links.push(href)
      }
    }
    if ('value' in node && node.nodeName === '#text' && prose.length < 3000)
      prose += ` ${node.value.slice(0, 3000 - prose.length)}`
    if ('childNodes' in node) {
      for (let i = node.childNodes.length - 1; i >= 0; i--)
        nodes.push(node.childNodes[i]!)
    }
  }
  return { links, lang: detectProseLanguage(prose)?.lang ?? lang, title }
}

function stackFor(site: string, html: string, headers: ResponseHeaders): string {
  const evidence = `${headers.get('x-powered-by') ?? ''}\n${html}`
  if (WORDPRESS_MARKERS.test(evidence))
    return 'WordPress'
  if (SHOPIFY_MARKERS.test(evidence) || headers.has('x-shopify-stage'))
    return 'Shopify'
  if (NEXT_MARKERS.test(evidence))
    return 'Next.js'
  if (NUXT_MARKERS.test(evidence))
    return 'Nuxt'
  if (WEBFLOW_MARKERS.test(evidence))
    return 'Webflow'
  if (REACT_MARKERS.test(evidence))
    return 'React'
  if (GOV_EDU_DOMAIN.test(site))
    return 'Gov/Edu'
  return 'Static/Other'
}

function pageKind(path: string): 'docs' | 'form' | 'product/blog' | 'other' {
  if (DOCS_PATH.test(path))
    return 'docs'
  if (FORM_PATH.test(path))
    return 'form'
  if (PRODUCT_PATH.test(path))
    return 'product/blog'
  return 'other'
}

function candidate(href: string, home: URL, site: string): URL | null {
  const url = URL.parse(href, home)
  if (!url || !sameSite(url, site) || url.pathname === '/' || url.pathname === home.pathname
    || ASSET_PATH.test(url.pathname)
    || ACTION_PATH.test(url.pathname)) {
    return null
  }
  url.hash = ''
  url.search = ''
  return url
}

function sitemapLocations(text: string): string[] {
  if (!SITEMAP_ROOT.test(text))
    return []
  return [...text.matchAll(SITEMAP_LOCATION)].slice(0, 10_000).map(match => match[1]!.trim().replaceAll('&amp;', '&'))
}

async function discover(network: Transport, site: string, home: URL, html: string, seed: string): Promise<{ url: URL, kind: string }[]> {
  const links = inspectHtml(html).links
  const known = new Set(links.flatMap((link) => {
    const url = candidate(link, home, site)
    return url ? [pageKind(url.pathname)] : []
  }))
  if ([...known].filter(kind => kind !== 'other').length < 2) {
    const policy = await network.allowed(home, site)
    const sitemap = policy._tag === 'Ok' ? policy.rules.getSitemaps()[0] : undefined
    const url = URL.parse(sitemap ?? '/sitemap.xml', home)
    if (url && sameSite(url, site)) {
      const root = await network.get(url, site, 'sitemap')
      if (root._tag === 'Ok') {
        const text = new TextDecoder().decode(root.bytes)
        const locations = sitemapLocations(text)
        if (SITEMAP_INDEX.test(text)) {
          const next = locations.map(loc => URL.parse(loc, root.url)).find(loc => loc && sameSite(loc, site))
          if (next) {
            const child = await network.get(next, site, 'sitemap')
            if (child._tag === 'Ok')
              links.push(...sitemapLocations(new TextDecoder().decode(child.bytes)))
          }
        }
        else {
          links.push(...locations)
        }
      }
    }
  }
  const choices = new Map<string, { url: URL, kind: string, section: string, hash: string }>()
  for (const link of links) {
    const url = candidate(link, home, site)
    if (url && !choices.has(url.href)) {
      const kind = pageKind(url.pathname)
      const section = url.pathname.split('/')[1]!.toLowerCase()
      choices.set(url.href, { url, kind, section, hash: sha256(`${seed}\0${url.href}`) })
    }
  }
  const ordered = [...choices.values()].sort((a, b) => Number(a.kind === 'other') - Number(b.kind === 'other') || a.hash.localeCompare(b.hash))
  const allowed = []
  for (const choice of ordered) {
    // Test same-origin candidates first. Discovery does not request arbitrary linked subdomains.
    if (choice.url.origin !== home.origin)
      continue
    if ((await network.allowed(choice.url, site))._tag === 'Ok')
      allowed.push(choice)
  }
  const first = allowed[0]
  if (!first)
    return []
  const second = allowed.find(item => item.kind !== first.kind && item.section !== first.section)
    ?? allowed.find(item => item.section !== first.section)
    ?? allowed[1]
  return second ? [first, second] : [first]
}

function retryDelay(value: string | null | undefined, now: number): number {
  if (!value)
    return 0
  return SECONDS.test(value) ? Number(value) * 1000 : Math.max(0, Date.parse(value) - now) || 0
}

interface CrawlResult {
  sites_cached: number
  sites_attempted: number
  pages_cached: number
  page_outcomes: { state: string, status: number | null, reason: string | null, pages: number }[]
  sealed: boolean
  interrupted: boolean
  retry_at: number | null
  duration_ms: number
}

export async function crawlCorpus(db: DatabaseSync, dir: string, manifest: Manifest, options: CrawlOptions): Promise<CrawlResult> {
  const concurrency = options.concurrency ?? 24
  if (!Number.isInteger(concurrency) || concurrency < 1 || concurrency > 64)
    throw new Error('Use a concurrency between 1 and 64.')
  const unlock = lockCrawl(dir)
  const abort = new AbortController()
  const signal = options.signal ? AbortSignal.any([options.signal, abort.signal]) : abort.signal
  const now = options.now ?? Date.now
  const started = now()
  const network = transport(options, signal, now)
  try {
    initManifest(db, manifest)
    const insert = db.prepare('INSERT OR IGNORE INTO pages (site, requested_url, kind) VALUES (?, ?, ?)')
    const finish = db.prepare(`
      UPDATE pages SET state = ?, url = ?, status = ?, reason = ?, stack = ?, lang = ?,
        hash = ?, content_type = ?, fetched_at = ?, attempts = attempts + 1 WHERE id = ?
    `)
    const retry = db.prepare('INSERT OR REPLACE INTO retry_after (page_id, at) VALUES (?, ?)')
    const defer = db.prepare('DELETE FROM retry_after WHERE page_id = ?')
    const homeCount = (): number => get<{ count: number }>(db, 'SELECT count(*) AS count FROM pages WHERE kind = \'home\' AND state = \'cached\'')!.count

    async function fetchPage(site: string, page: Page): Promise<void> {
      const url = new URL(page.requested_url)
      let reply = await network.get(url, site, 'page')
      if (reply._tag === 'Err' && reply.error.retry && reply.error.status === null && page.kind === 'home' && url.hostname === site) {
        // Some sites only publish a working www origin.
        url.hostname = `www.${site}`
        const alternate = await network.get(url, site, 'page')
        if (alternate._tag === 'Ok')
          reply = alternate
      }
      signal.throwIfAborted()
      if (reply._tag === 'Err') {
        transaction(db, () => {
          const pending = reply.error.retry && page.attempts + 1 < MAX_ATTEMPTS
          finish.run(pending ? 'pending' : 'skipped', null, reply.error.status, reply.error.reason, null, null, null, null, new Date(now()).toISOString(), page.id)
          defer.run(page.id)
          if (pending) {
            const time = now()
            const delay = retryDelay(reply.error.retryAfter, time) || (reply.error.status === 429 ? 60_000 : 0)
            retry.run(page.id, Math.min(time + Math.max(delay, 1000 * 2 ** page.attempts), Number.MAX_SAFE_INTEGER))
          }
        })
        return
      }
      const type = reply.headers.get('content-type')!
      const html = decodeHtml(reply.bytes, type)
      const { lang, title } = inspectHtml(html)
      const stack = stackFor(site, html, reply.headers)
      const duplicate = get(db, 'SELECT 1 FROM pages WHERE site = ? AND url = ? AND state = \'cached\'', site, reply.url.href)
      let reason: string | null = null
      if (duplicate)
        reason = 'duplicate final URL'
      else if (BLOCK_PAGE.test(title))
        reason = 'HTML access or error page'
      else if (manifest.lang !== '*' && lang !== manifest.lang)
        reason = `language: ${lang || 'unknown'}`
      const hash = reason ? null : await cacheHtml(dir, reply.bytes)
      finish.run(reason ? 'skipped' : 'cached', reply.url.href, reply.status, reason, stack, lang, hash, type, new Date(now()).toISOString(), page.id)
      defer.run(page.id)
    }

    async function visit(site: Site): Promise<void> {
      const home = get<Page>(db, 'SELECT * FROM pages WHERE site = ? AND kind = \'home\'', site.site)!
      const runnable = (id: number): boolean => !get(db, 'SELECT 1 FROM retry_after WHERE page_id = ? AND at > ?', id, now())
      if (home.state === 'pending' && runnable(home.id))
        await fetchPage(site.site, home)
      if (!site.planned) {
        const updated = get<Page>(db, 'SELECT * FROM pages WHERE id = ?', home.id)!
        if (updated.state === 'pending')
          return
        const links = updated.state === 'cached'
          ? await discover(network, site.site, new URL(updated.url!), await readSnapshot(dir, { hash: updated.hash!, content_type: updated.content_type! }), manifest.seed)
          : []
        signal.throwIfAborted()
        transaction(db, () => {
          for (const link of links)
            insert.run(site.site, link.url.href, link.kind)
          db.prepare('UPDATE sites SET planned = 1 WHERE site = ?').run(site.site)
        })
      }
      for (const page of all<Page>(db, 'SELECT * FROM pages WHERE site = ? AND kind != \'home\' AND state = \'pending\' ORDER BY id', site.site)) {
        if (runnable(page.id))
          await fetchPage(site.site, page)
      }
    }

    while (!signal.aborted && !get<{ sealed: number }>(db, 'SELECT sealed FROM corpus')?.sealed) {
      const work = all<Site>(db, `
        SELECT site, planned FROM sites s WHERE active = 1 AND (
          (planned = 0 AND EXISTS (SELECT 1 FROM pages p WHERE p.site = s.site AND p.state != 'pending'))
          OR EXISTS (
            SELECT 1 FROM pages p WHERE p.site = s.site AND p.state = 'pending'
            AND NOT EXISTS (SELECT 1 FROM retry_after r WHERE r.page_id = p.id AND r.at > ?)
          )
        ) ORDER BY position
      `, now())
      if (!work.length) {
        const pending = get<{ count: number, homes: number }>(db, `
          SELECT count(*) AS count, count(*) FILTER (WHERE kind = 'home') AS homes FROM pages WHERE state = 'pending'
        `)!
        const slots = Math.max(0, manifest.count - homeCount() - pending.homes)
        const remaining = all<{ site: string, home: string }>(db, 'SELECT site, home FROM sites WHERE active = 0 ORDER BY position LIMIT ?', slots)
        if (!remaining.length) {
          if (!pending.count) {
            db.exec('UPDATE corpus SET sealed = 1')
            break
          }
          const next = get<{ at: number | null }>(db, 'SELECT min(at) AS at FROM retry_after')?.at
          if (next == null)
            throw new Error('Pending URLs have no retry time.')
          const delay = Math.max(0, next - now())
          if (!options.waitForRetries && delay > 30_000)
            break
          await setTimeout(Math.min(delay, 30_000), undefined, { signal }).catch((error: unknown) => {
            if (!signal.aborted)
              throw error
          })
          continue
        }
        transaction(db, () => {
          const activate = db.prepare('UPDATE sites SET active = 1 WHERE site = ?')
          for (const row of remaining) {
            activate.run(row.site)
            insert.run(row.site, row.home, 'home')
          }
        })
        continue
      }
      let cursor = 0
      const workers = Array.from({ length: Math.min(concurrency, work.length) }, async () => {
        try {
          while (!signal.aborted && cursor < work.length)
            await visit(work[cursor++]!)
        }
        catch (error) {
          if (!signal.aborted) {
            abort.abort(error)
            throw error
          }
        }
      })
      const outcomes = await Promise.allSettled(workers)
      for (const outcome of outcomes) {
        if (outcome.status === 'rejected')
          throw outcome.reason
      }
      if (!signal.aborted)
        await network.resetUnavailablePolicies()
    }
    return {
      sites_cached: homeCount(),
      sites_attempted: get<{ count: number }>(db, 'SELECT count(*) AS count FROM sites WHERE active = 1')!.count,
      pages_cached: get<{ count: number }>(db, 'SELECT count(*) AS count FROM pages WHERE state = \'cached\'')!.count,
      page_outcomes: all(db, 'SELECT state, status, reason, count(*) AS pages FROM pages GROUP BY state, status, reason ORDER BY pages DESC, state, status, reason'),
      sealed: Boolean(get<{ sealed: number }>(db, 'SELECT sealed FROM corpus')?.sealed),
      interrupted: Boolean(options.signal?.aborted),
      retry_at: get<{ at: number | null }>(db, 'SELECT min(at) AS at FROM retry_after')?.at ?? null,
      duration_ms: now() - started,
    }
  }
  finally {
    unlock()
  }
}
