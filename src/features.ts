import type { NormalizedAccNameInput } from './types.ts'

const WORD_RE = /[a-z0-9\u00C0-\u024F\u3040-\u9FFF]+/g
const WS_RE = /\s+/g
const LEADING_UPPER_RE = /^[A-Z]/
const FILE_EXT_RE = /\.(?:jpe?g|png|gif|bmp|svg|webp|tiff?|ico|avif|heic|pdf)\b/i
const CAMERA_RE = /^(?:img|dsc|dscn|dcim|photo|image|pic|screen\s*shot|capture|pxl|mvimg)[_\-\s]?\d{2,}/i
const RAW_URL_RE = /^(?:https?:\/\/|www\.)\S+$/i
const SNAKE_RE = /^[a-z0-9]+(?:[_-][a-z0-9]+)+$/
const CAMEL_CODE_RE = /^(?:[a-z]+[A-Z][A-Za-z0-9]*|[A-Z][a-z]+[A-Z][A-Za-z0-9]*(?:Icon|Img|Image|Logo|Banner|Btn|Button))$/
const INTERNAL_UPPER_BRAND_RE = /\b[A-Z][a-z]+[A-Z][a-z]+\b/

const GENERIC_WORDS = new Set([
  'image',
  'img',
  'photo',
  'picture',
  'pic',
  'graphic',
  'banner',
  'hero',
  'logo',
  'icon',
  'thumbnail',
  'thumb',
  'placeholder',
  'untitled',
  'blank',
  'spacer',
  'null',
  'undefined',
  'none',
  'alt',
  'click here',
  'read more',
  'learn more',
  'more',
  'here',
  'go',
  'link',
  'details',
  'continue',
])

const STOPWORDS = new Set(['a', 'an', 'the', 'of', 'in', 'on', 'at', 'to', 'for', 'and', 'or', 'with', 'by', 'is', 'are'])

/** 32-bit FNV-1a hash over UTF-16 code units matching training/03_train_students.py. */
export function fnv1a32(input: string): number {
  let h = 0x811C9DC5
  for (let i = 0; i < input.length; i++) {
    h ^= input.charCodeAt(i)
    h = Math.imul(h, 0x01000193) >>> 0
  }
  return h
}

export function tokenizeWords(text: string): string[] {
  return (text || '').toLowerCase().match(WORD_RE) ?? []
}

export function extractCharHashes(text: string, buckets: number): number[] {
  const s = `^${(text || '').trim().toLowerCase()}$`
  const out: number[] = []
  for (const n of [3, 4]) {
    if (s.length >= n) {
      for (let i = 0; i <= s.length - n; i++)
        out.push(fnv1a32(s.slice(i, i + n)) % buckets)
    }
  }
  return out
}

function charTrigrams(text: string): Set<string> {
  const s = text.replace(WS_RE, '')
  const out = new Set<string>()
  for (let i = 0; i <= s.length - 3; i++)
    out.add(s.slice(i, i + 3))
  return out
}

/** Exact 24 deterministic features matching training/03_train_students.py. */
export function extractRuleFeatures(sample: Pick<NormalizedAccNameInput, 'role' | 'accName' | 'context'>): Float32Array {
  const role = sample.role
  const name = (sample.accName || '').replace(WS_RE, ' ').trim()
  const lower = name.toLowerCase()
  const ctx = sample.context
  const adj = (ctx.adjacentVisibleTextNoSelf || '').replace(WS_RE, ' ').trim()
  const adjLower = adj.toLowerCase()
  const url = (ctx.urlHint || '').replace(WS_RE, ' ').trim()
  const visible = (ctx.visibleLabel || '').replace(WS_RE, ' ').trim().toLowerCase()

  const isDownload = Boolean(ctx.isDownload)
  const isFilename = !isDownload && (FILE_EXT_RE.test(name) || CAMERA_RE.test(name) || RAW_URL_RE.test(name))
  const isCodeId = SNAKE_RE.test(name) || CAMEL_CODE_RE.test(name)
  const isGeneric = GENERIC_WORDS.has(lower)
  const isExactRedundantImg = role === 'img' && adjLower.length >= 4 && lower.length >= 4 && (lower === adjLower || adjLower.includes(lower))
  const isLabelMismatch = Boolean(visible && visible.length >= 2 && !lower.includes(visible))

  const rawWords = name ? name.split(' ') : []
  const capWords = rawWords.filter(w => LEADING_UPPER_RE.test(w)).length
  const isTitleCaseMultiWord = rawWords.length >= 2 && rawWords.length <= 5 && capWords >= 2 ? 1 : 0
  const hasInternalUpperBrand = INTERNAL_UPPER_BRAND_RE.test(name) && !CAMEL_CODE_RE.test(name) ? 1 : 0

  const nameToks = new Set(tokenizeWords(lower).filter(t => !STOPWORDS.has(t)))
  const adjToks = new Set(tokenizeWords(adjLower).filter(t => !STOPWORDS.has(t)))
  let inter = 0
  for (const t of nameToks) {
    if (adjToks.has(t))
      inter++
  }
  const union = nameToks.size + adjToks.size - inter
  const tokenJaccardAdj = union > 0 ? inter / union : 0
  const tokenContainmentAdj = nameToks.size > 0 ? inter / nameToks.size : 0

  const nameTri = charTrigrams(lower)
  const adjTri = charTrigrams(adjLower)
  let triInter = 0
  for (const g of nameTri) {
    if (adjTri.has(g))
      triInter++
  }
  const char3ContainmentAdj = nameTri.size > 0 ? triInter / nameTri.size : 0
  const wordCountRatioLong = Math.min(rawWords.length / 25, 2)

  return new Float32Array([
    role === 'img' ? 1 : 0,
    role === 'link' ? 1 : 0,
    role === 'button' ? 1 : 0,
    role === 'heading' ? 1 : 0,
    role === 'input' ? 1 : 0,
    ctx.interactive ? 1 : 0,
    isDownload ? 1 : 0,
    Math.log1p(Math.max(1, ctx.duplicateCount || 1)),
    visible ? 1 : 0,
    Math.log1p(name.length),
    Math.log1p(rawWords.length),
    Math.log1p(adj.length),
    Math.log1p(url.length),
    isFilename ? 1 : 0,
    isCodeId ? 1 : 0,
    isGeneric ? 1 : 0,
    isExactRedundantImg ? 1 : 0,
    isLabelMismatch ? 1 : 0,
    isTitleCaseMultiWord,
    hasInternalUpperBrand,
    tokenJaccardAdj,
    tokenContainmentAdj,
    char3ContainmentAdj,
    wordCountRatioLong,
  ])
}
