import { lookup } from 'node:dns/promises'
import { createReadStream, existsSync, statSync } from 'node:fs'
import { createServer } from 'node:http'
import { isIP } from 'node:net'
import { extname, resolve } from 'node:path'

const ROOT = resolve(import.meta.dirname, '..')
const PORT = Number(process.env.PORT ?? 4173)
const LEADING_SLASHES_RE = /^\/+/
const MAX_HTML_BYTES = 2 * 1024 * 1024
const FETCH_TIMEOUT_MS = 10_000

const MIME: Record<string, string> = {
  '.html': 'text/html; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.bin': 'application/octet-stream',
  '.css': 'text/css; charset=utf-8',
}

function isPrivateIp(ip: string): boolean {
  if (ip === '::1' || ip === '::' || ip.startsWith('fc') || ip.startsWith('fd') || ip.startsWith('fe80:'))
    return true
  const parts = ip.split('.').map(Number)
  if (parts.length !== 4 || parts.some(n => Number.isNaN(n)))
    return false
  const [a, b] = parts
  return a === 10
    || a === 127
    || a === 0
    || (a === 169 && b === 254)
    || (a === 172 && b !== undefined && b >= 16 && b <= 31)
    || (a === 192 && b === 168)
    || (a === 100 && b !== undefined && b >= 64 && b <= 127)
}

async function isSafePublicUrl(raw: string): Promise<URL | undefined> {
  let parsed: URL
  try {
    parsed = new URL(raw)
  }
  catch {
    return undefined
  }
  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:')
    return undefined
  const host = parsed.hostname.toLowerCase()
  if (host === 'localhost' || host.endsWith('.local') || host.endsWith('.internal'))
    return undefined
  if (isIP(host))
    return isPrivateIp(host) ? undefined : parsed
  try {
    const addrs = await lookup(host, { all: true })
    if (addrs.length === 0 || addrs.some(a => isPrivateIp(a.address)))
      return undefined
  }
  catch {
    return undefined
  }
  return parsed
}

async function handleFetchProxy(rawUrl: string): Promise<{ status: number, body: Record<string, unknown> }> {
  const parsed = await isSafePublicUrl(rawUrl)
  if (!parsed)
    return { status: 400, body: { error: 'Enter a valid public http(s) URL.' } }

  const t0 = performance.now()
  try {
    const resp = await fetch(parsed, {
      redirect: 'follow',
      signal: AbortSignal.timeout(FETCH_TIMEOUT_MS),
      headers: {
        'user-agent': 'gpu-a11y-demo/0.3 (+https://github.com/harlan-zw/gpu-a11y)',
        'accept': 'text/html,application/xhtml+xml;q=0.9,*/*;q=0.1',
      },
    })
    if (!(await isSafePublicUrl(resp.url)))
      return { status: 400, body: { error: 'Redirect target is not a public URL.' } }

    const buf = new Uint8Array(await resp.arrayBuffer())
    if (buf.byteLength > MAX_HTML_BYTES)
      return { status: 413, body: { error: 'Page HTML exceeds the 2 MB demo limit.' } }

    const html = new TextDecoder('utf-8', { fatal: false }).decode(buf)
    return {
      status: 200,
      body: {
        url: parsed.href,
        finalUrl: resp.url,
        httpStatus: resp.status,
        bytes: buf.byteLength,
        fetchMs: Math.round(performance.now() - t0),
        html,
      },
    }
  }
  catch (err) {
    return { status: 502, body: { error: err instanceof Error ? err.message : 'Failed to fetch URL.' } }
  }
}

const server = createServer(async (req, res) => {
  const reqUrl = new URL(req.url ?? '/', `http://127.0.0.1:${PORT}`)

  if (reqUrl.pathname === '/api/fetch') {
    const target = reqUrl.searchParams.get('url') ?? ''
    const result = await handleFetchProxy(target)
    res.writeHead(result.status, {
      'content-type': 'application/json; charset=utf-8',
      'cache-control': 'no-store',
    })
    res.end(JSON.stringify(result.body))
    return
  }

  const rel = reqUrl.pathname === '/' ? 'demo/index.html' : reqUrl.pathname.replace(LEADING_SLASHES_RE, '')
  const filePath = resolve(ROOT, rel)
  if (!filePath.startsWith(ROOT) || !existsSync(filePath) || !statSync(filePath).isFile()) {
    res.writeHead(404, { 'content-type': 'text/plain; charset=utf-8' })
    res.end('Not found')
    return
  }
  res.writeHead(200, { 'content-type': MIME[extname(filePath)] ?? 'application/octet-stream' })
  createReadStream(filePath).pipe(res)
})

server.listen(PORT, '127.0.0.1', () => {
  process.stdout.write(`gpu-a11y browser demo: http://127.0.0.1:${PORT}/demo/index.html\n`)
})
