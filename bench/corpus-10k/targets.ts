import { createHash } from 'node:crypto'
import { createReadStream, globSync } from 'node:fs'
import { isIP } from 'node:net'
import { basename, join } from 'node:path'
import { createInterface } from 'node:readline'
import { domainToASCII } from 'node:url'
import { parse } from 'tldts'

const TRAILING_DOT = /\.$/
const HOSTNAME = /^(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$/
const NON_ALPHANUMERIC = /[^a-z0-9]/g
const DATASET_PREFIX = /^(?:tranco10k|m2w(?:_[a-z]+)?|mind2web|cdp|live):/i
const URL_PATH = /[/?#]/
const DATASET_ALIAS = /^[a-z0-9][\w.-]*$/i
const DOMAIN_FIELD = /^(?:site|website|domain|host|hostname|url|href|sourceurl|pageurl|urlhint)$/i
const EXPLICIT_URL = /(?:https?:\/\/|\bwww\.)([^\s<>"'()[\]{},;]+)/gi
const DOMAIN_TOKEN = /(?:[\p{L}\p{N}-]+\.)+(?:xn--[a-z\d-]+|\p{L}{2,63})\b/giu
const TRAILING_PUNCTUATION = /[.!?]+$/
const ARRAY_INDEX = /^\d+$/
const FIELD_SEPARATORS = /[_-]/g
const CSV_RANK = /^\d+,/
const LANGUAGE = /^(?:[a-z]{2,8}|\*)$/
const LINES = /\r?\n/
const SHA256_HEX = /^[a-f\d]{64}$/

export interface Target {
  site: string
  rank: number
  url: string
}

interface TargetOptions {
  count: number
  reserve: number
  seed: string
  lang: string
  holdout: number
}

interface DomainSource {
  file: string
  sha256: string
  entries: number
}

export interface Manifest extends TargetOptions {
  schema: 1
  rankingSha256: string
  exclusionSha256: string
  sources: DomainSource[]
  targets: Target[]
}

export function sha256(input: string | Uint8Array): string {
  return createHash('sha256').update(input).digest('hex')
}

export function hostname(value: string): string {
  const host = domainToASCII(value.toLowerCase().replace(TRAILING_DOT, ''))
  return host.length <= 253 && HOSTNAME.test(host) && !isIP(host) ? host : ''
}

export function registeredDomain(host: string): string | null {
  const result = parse(host, { allowPrivateDomains: true })
  return result.isIcann || result.isPrivate ? result.domain : null
}

function aliasKey(value: string): string {
  return value.toLowerCase().replace(NON_ALPHANUMERIC, '')
}

const knownAliases: Record<string, string[]> = {
  'archive-org': ['archive.org'],
  'devto': ['dev.to'],
  'guardian': ['theguardian.com'],
  'hackernews': ['ycombinator.com'],
  'w3c-act': ['w3.org'],
}

function exclusion(value: string, domains: Set<string>, aliases: Set<string>): void {
  // Dataset sites can be framed as m2w_test:brand or tranco10k:domain.
  const raw = value.trim().replace(DATASET_PREFIX, '')
  const absolute = URL.parse(raw)
  const candidate = absolute?.hostname || raw.split(URL_PATH, 1)[0] || ''
  const host = hostname(candidate)
  if (host && registeredDomain(host)) {
    // Keep the exact host. Parent and child domains are checked independently of the PSL.
    domains.add(host)
    domains.add(registeredDomain(host)!)
    return
  }
  const lookup = raw.toLowerCase().split(':', 1)[0]!
  for (const alias of Object.hasOwn(knownAliases, lookup) ? knownAliases[lookup]! : [])
    domains.add(alias)
  if (DATASET_ALIAS.test(raw)) {
    for (const part of raw.split('.'))
      aliases.add(aliasKey(part))
  }
}

interface Blocklist {
  sha256: string
  size: number
  has: (host: string) => boolean
}

export function blocklistFrom(values: Iterable<string>): Blocklist {
  const domains = new Set<string>()
  const aliases = new Set<string>()
  for (const value of values)
    exclusion(value, domains, aliases)
  return {
    sha256: sha256(JSON.stringify([[...domains].sort(), [...aliases].sort()])),
    size: domains.size + aliases.size,
    has(host: string) {
      const parts = host.split('.')
      const apex = registeredDomain(host)
      for (let i = 0; i < parts.length - 1; i++) {
        if (domains.has(parts.slice(i).join('.')))
          return true
      }
      return !!apex && aliases.has(aliasKey(apex.split('.')[0]!))
    },
  }
}

function* domainValues(value: unknown, key = ''): Generator<string> {
  if (typeof value === 'string') {
    if (DOMAIN_FIELD.test(key))
      yield value
    // URLs can also occur in notes, contexts, or raw text fields.
    for (const match of value.matchAll(EXPLICIT_URL))
      yield match[0].replace(TRAILING_PUNCTUATION, '')
    for (const match of value.matchAll(DOMAIN_TOKEN)) {
      const host = hostname(match[0])
      if (host && registeredDomain(host))
        yield host
    }
  }
  else if (value && typeof value === 'object') {
    for (const [field, entry] of Object.entries(value))
      yield* domainValues(entry, ARRAY_INDEX.test(field) ? key : field.replace(FIELD_SEPARATORS, ''))
  }
}

export async function readExclusions(repo: string, training: readonly string[]): Promise<{ blocklist: Blocklist, sources: DomainSource[] }> {
  if (!training.length)
    throw new Error('Supply the known training domain manifests with --training-domains.')
  const evaluation = [
    'eval/tranco-10k-gold.jsonl',
    'eval/hard-gold-web.jsonl',
    'eval/real-web-1k.jsonl',
    ...globSync('training/v4/eval/*.jsonl', { cwd: repo }).sort(),
  ]
  if (evaluation.length === 3)
    throw new Error('The training/v4/eval domain sources are missing.')
  const files = [...evaluation.map(file => join(repo, file)), ...training]
  const domains: string[] = []
  const sources: DomainSource[] = []
  for (const file of files) {
    let entries = 0
    const hash = createHash('sha256')
    const input = createReadStream(file)
    input.on('data', chunk => hash.update(chunk))
    const index = domains.length
    for await (const line of createInterface({ input, crlfDelay: Infinity })) {
      if (!line.trim())
        continue
      entries++
      if (file.endsWith('.jsonl')) {
        domains.push(...domainValues(JSON.parse(line)))
      }
      else {
        const entry = line.trim().replace(CSV_RANK, '')
        if (entry !== 'domain' && !entry.startsWith('#'))
          domains.push(entry)
      }
    }
    if (training.includes(file) && !domains.slice(index).some(value => blocklistFrom([value]).size > 0))
      throw new Error(`Training domain manifest has no usable entries: ${file}`)
    sources.push({ file: basename(file), sha256: hash.digest('hex'), entries })
  }
  return { blocklist: blocklistFrom(domains), sources }
}

const rankBoundaries = [1000, 10_000, 100_000, Infinity]

export function buildTargets(csv: string, blocked: Blocklist, options: TargetOptions, sources: DomainSource[] = []): Manifest {
  const { count, reserve, seed, lang, holdout } = options
  if (!Number.isSafeInteger(count) || count < 1 || !Number.isSafeInteger(reserve) || reserve < 0
    || !(holdout > 0 && holdout <= 1) || !seed || !LANGUAGE.test(lang)) {
    throw new Error('Invalid target count, reserve, seed, holdout, or language.')
  }
  const bands = rankBoundaries.map(() => new Map<string, Target & { hash: string }>())
  const seen = new Set<string>()
  for (const row of csv.split(LINES)) {
    const [rankText, raw] = row.split(',')
    const rank = Number(rankText)
    if (!Number.isSafeInteger(rank) || rank < 1 || !raw)
      continue
    const host = hostname(raw.trim())
    const site = host && registeredDomain(host)
    if (!site || seen.has(site) || blocked.has(host) || blocked.has(site))
      continue
    const hash = sha256(`${seed}\0split\0${site}`)
    if (Number.parseInt(hash.slice(0, 8), 16) / 2 ** 32 >= holdout)
      continue
    seen.add(site)
    const band = rankBoundaries.findIndex(bound => rank <= bound)
    bands[band]!.set(site, { rank, site, url: `https://${host}/`, hash: sha256(`${seed}\0rank\0${site}`) })
  }
  const sorted = bands.map(band => [...band.values()].sort((a, b) => a.hash.localeCompare(b.hash)))
  const targets: Target[] = []
  // Keep each rank band represented. Spill into other bands when a band runs out.
  for (let i = 0; targets.length < count + reserve && sorted.some(band => i < band.length); i++) {
    for (const band of sorted) {
      const target = band[i]
      if (target && targets.length < count + reserve)
        targets.push({ site: target.site, rank: target.rank, url: target.url })
    }
  }
  if (targets.length < count + reserve)
    throw new Error(`Only ${targets.length} domains qualify for ${count + reserve} targets.`)
  return { schema: 1, count, reserve, seed, lang, holdout, rankingSha256: sha256(csv), exclusionSha256: blocked.sha256, sources, targets }
}

export function parseManifest(value: unknown): Manifest {
  if (!value || typeof value !== 'object')
    throw new Error('Invalid target manifest.')
  const manifest = value as Manifest
  if (manifest.schema !== 1 || !Array.isArray(manifest.targets) || !Array.isArray(manifest.sources) || !manifest.sources.length
    || !Number.isSafeInteger(manifest.count) || manifest.count < 1
    || !Number.isSafeInteger(manifest.reserve) || manifest.reserve < 0
    || manifest.targets.length !== manifest.count + manifest.reserve
    || !LANGUAGE.test(manifest.lang)
    || typeof manifest.seed !== 'string' || !manifest.seed
    || !(manifest.holdout > 0 && manifest.holdout <= 1)
    || ![manifest.rankingSha256, manifest.exclusionSha256].every(hash => typeof hash === 'string' && SHA256_HEX.test(hash))
    || manifest.sources.some(source => !source || typeof source.file !== 'string'
      || typeof source.sha256 !== 'string' || !SHA256_HEX.test(source.sha256)
      || !Number.isSafeInteger(source.entries) || source.entries < 1)) {
    throw new Error('Invalid target manifest metadata.')
  }
  const sites = new Set<string>()
  for (const target of manifest.targets) {
    const url = target && URL.parse(target.url)
    if (!url || url.href !== `https://${url.hostname}/` || registeredDomain(url.hostname) !== target.site
      || !Number.isSafeInteger(target.rank) || target.rank < 1 || sites.has(target.site)) {
      throw new Error('Invalid or duplicate target in manifest.')
    }
    sites.add(target.site)
  }
  return manifest
}
