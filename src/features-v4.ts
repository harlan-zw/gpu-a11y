export type V4HeadName = 'accname' | 'aria-label' | 'aria-description' | 'aria-live'

export const V4_HEAD_ORDER: readonly V4HeadName[] = [
  'accname',
  'aria-label',
  'aria-description',
  'aria-live',
] as const

export interface V4SampleInput {
  head?: V4HeadName
  role: string
  primaryText: string
  secondaryText?: string
  context?: {
    adjacentVisibleTextNoSelf?: string
    urlHint?: string
    interactive?: boolean
    duplicateCount?: number
    visibleLabel?: string
    isDownload?: boolean
    politeness?: string
    fieldsetLegend?: string
    tableHeaders?: string
  }
}

const WORD_RE = /[\p{L}\p{N}]+/gu
const WS_RE = /\s+/g
const LEADING_UPPER_RE = /^[A-Z]/
const FILE_EXT_RE = /\.(?:jpe?g|png|gif|bmp|svg|webp|tiff?|ico|avif|heic|pdf)\b/i
const CAMERA_RE = /^(?:img|dsc|dscn|dcim|photo|image|pic|screen\s*shot|capture|pxl|mvimg)[_\-\s]?\d{2,}/i
const RAW_URL_RE = /^(?:https?:\/\/|www\.)\S+$/i
const SNAKE_RE = /^[a-z0-9]+(?:_[a-z0-9]+)+$/
const KEBAB_RE = /^[a-z0-9]+(?:-[a-z0-9]+)+$/
const CAMEL_CODE_RE = /^(?:[a-z]{2,}[A-Z][a-z][A-Za-z0-9]*|[A-Z][a-z]+[A-Z][A-Za-z0-9]*(?:Icon|Img|Image|Logo|Banner|Btn|Button))$/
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
const LANDMARK_ROLES = new Set(['navigation', 'nav', 'region', 'section', 'complementary', 'aside', 'banner', 'contentinfo', 'main', 'search', 'table'])
const DIALOG_ROLES = new Set(['dialog', 'alertdialog'])

const ROLE_ECHO_TERMS: Record<string, Set<string>> = {
  nav: new Set(['nav', 'navigation', 'navbar', 'menu']),
  navigation: new Set(['nav', 'navigation', 'navbar', 'menu']),
  button: new Set(['button', 'btn']),
  link: new Set(['link', 'hyperlink']),
  table: new Set(['table', 'grid']),
  dialog: new Set(['dialog', 'modal', 'popup', 'popover', 'window']),
  alertdialog: new Set(['dialog', 'modal', 'popup', 'alert']),
  section: new Set(['section', 'region', 'area', 'container', 'panel']),
  region: new Set(['section', 'region', 'area', 'container', 'panel']),
  aside: new Set(['aside', 'sidebar', 'complementary']),
  complementary: new Set(['aside', 'sidebar', 'complementary']),
  banner: new Set(['banner', 'header']),
  contentinfo: new Set(['footer', 'contentinfo']),
  search: new Set(['search']),
}

export function fnv1a32V4(input: string): number {
  let h = 0x811C9DC5
  for (let i = 0; i < input.length; i++) {
    h ^= input.charCodeAt(i)
    h = Math.imul(h, 0x01000193) >>> 0
  }
  return h
}

export function tokenizeWordsV4(text: string): string[] {
  return (text || '').toLowerCase().match(WORD_RE) ?? []
}

export function extractCharHashesV4(text: string, buckets: number): number[] {
  const s = `^${(text || '').trim().toLowerCase()}$`
  const out: number[] = []
  for (const n of [3, 4]) {
    if (s.length >= n) {
      for (let i = 0; i <= s.length - n; i++)
        out.push(fnv1a32V4(s.slice(i, i + n)) % buckets)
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

/** Exact 28 deterministic shared features matching training/v4/features_v4.py. */
export function extractV4Features(sample: V4SampleInput): Float32Array {
  const role = (sample.role || 'img').toLowerCase()
  const name = (sample.primaryText || '').replace(WS_RE, ' ').trim()
  const lower = name.toLowerCase()
  const ctx = sample.context ?? {}
  const secondaryRaw = sample.secondaryText ?? ctx.adjacentVisibleTextNoSelf ?? ''
  const adj = secondaryRaw.replace(WS_RE, ' ').trim()
  const adjLower = adj.toLowerCase()
  const url = (ctx.urlHint || '').replace(WS_RE, ' ').trim()
  const visible = (ctx.visibleLabel || '').replace(WS_RE, ' ').trim().toLowerCase()
  const politeness = (ctx.politeness || '').toLowerCase()

  const isDownload = Boolean(ctx.isDownload)
  const isFilename = !isDownload && (FILE_EXT_RE.test(name) || CAMERA_RE.test(name) || RAW_URL_RE.test(name))
  const isCodeId = SNAKE_RE.test(name) || CAMEL_CODE_RE.test(name) || (role === 'img' && KEBAB_RE.test(name))
  const isGeneric = GENERIC_WORDS.has(lower)
  const isExactRedundantImg = role === 'img' && adjLower.length >= 4 && lower.length >= 4 && (lower === adjLower || adjLower.includes(lower))
  const isLabelMismatch = Boolean(visible && visible.length >= 2 && !lower.includes(visible))

  const rawWords = name ? name.split(' ') : []
  const capWords = rawWords.filter(w => LEADING_UPPER_RE.test(w)).length
  const isTitleCaseMulti = rawWords.length >= 2 && rawWords.length <= 5 && capWords >= 2 ? 1 : 0
  const hasInternalUpperBrand = INTERNAL_UPPER_BRAND_RE.test(name) && !CAMEL_CODE_RE.test(name) ? 1 : 0

  const nameToks = new Set(tokenizeWordsV4(lower).filter(t => !STOPWORDS.has(t)))
  const adjToks = new Set(tokenizeWordsV4(adjLower).filter(t => !STOPWORDS.has(t)))
  let inter = 0
  for (const t of nameToks) {
    if (adjToks.has(t))
      inter++
  }
  const union = nameToks.size + adjToks.size - inter
  const tokenJaccard = union > 0 ? inter / union : 0
  const tokenContainment = nameToks.size > 0 ? inter / nameToks.size : 0

  const nameTri = charTrigrams(lower)
  const adjTri = charTrigrams(adjLower)
  let triInter = 0
  for (const g of nameTri) {
    if (adjTri.has(g))
      triInter++
  }
  const char3Containment = nameTri.size > 0 ? triInter / nameTri.size : 0
  const wordRatioLong = Math.min(rawWords.length / 25, 2)

  const isLandmarkOrTable = LANDMARK_ROLES.has(role) ? 1 : 0
  const isDialog = DIALOG_ROLES.has(role) ? 1 : 0
  const isAssertive = (politeness === 'assertive' || role === 'alert') ? 1 : 0

  const echoTerms = ROLE_ECHO_TERMS[role]
  let hasRoleWord = 0
  if (echoTerms) {
    for (const t of tokenizeWordsV4(lower)) {
      if (echoTerms.has(t)) {
        hasRoleWord = 1
        break
      }
    }
  }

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
    isTitleCaseMulti,
    hasInternalUpperBrand,
    tokenJaccard,
    tokenContainment,
    char3Containment,
    wordRatioLong,
    isLandmarkOrTable,
    isDialog,
    isAssertive,
    hasRoleWord,
  ])
}

const URL_TOKEN_RE = /[a-z0-9]+/g
const URL_STOPWORDS = new Set([
  'a',
  'an',
  'the',
  'of',
  'in',
  'on',
  'at',
  'to',
  'for',
  'and',
  'or',
  'with',
  'by',
  'is',
  'are',
  'http',
  'https',
  'www',
  'com',
  'org',
  'net',
  'html',
  'htm',
  'php',
  'png',
  'jpg',
  'jpeg',
  'svg',
  'webp',
  'gif',
  'assets',
  'images',
  'img',
  'static',
  'cdn',
])

/** Tokenize a URL/slug hint into meaningful lowercase tokens matching `training/v8/train_v8_lite_ablation.py`. */
export function tokenizeUrlV8(url: string): string[] {
  const matches = (url || '').toLowerCase().match(URL_TOKEN_RE)
  if (!matches)
    return []
  return matches.filter(t => t.length >= 2 && !URL_STOPWORDS.has(t))
}

/** Exact 32 deterministic shared features matching `training/v8/train_v8_lite_ablation.py`. */
export function extractV8RuleFeatures(sample: V4SampleInput): Float32Array {
  const base28 = extractV4Features(sample)
  const ctx = sample.context ?? {}
  const legend = (ctx.fieldsetLegend || '').trim()
  const tbl = (ctx.tableHeaders || '').trim()
  const url = (ctx.urlHint || '').trim()
  const role = (sample.role || 'img').toLowerCase()

  const hasLegend = legend ? 1 : 0
  const legToks = new Set(tokenizeWordsV4(legend))
  const ptToks = new Set(tokenizeWordsV4(sample.primaryText || ''))
  let inter = 0
  for (const t of ptToks) {
    if (legToks.has(t))
      inter++
  }
  const legOverlap = (legToks.size > 0 && ptToks.size > 0) ? inter / ptToks.size : 0
  const hasTbl = tbl ? 1 : 0
  const isImgUrl = (role === 'img' && url.length >= 4) ? 1 : 0

  const out = new Float32Array(32)
  out.set(base28, 0)
  out[28] = hasLegend
  out[29] = legOverlap
  out[30] = hasTbl
  out[31] = isImgUrl
  return out
}

const DATE_SEQ_RE_V9 = /^\d{6,8}[_-]\d{1,4}$/
const HEX_HASH_RE_V9 = /^(?:[0-9a-f]{16,}|[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})$/i
const SYMBOLS_ONLY_RE_V9 = /^[^\p{L}\p{N}]+$/u
const OBJECT_LEAK_RE_V9 = /\[object\s+object\]/i
const RAW_HTML_TAG_RE_V9 = /<\/?(?:em|strong|span|div|[abip]|br|img|svg|h[1-6])\b[^>]*>/i
const USER_PROFILE_URL_RE_V9 = /(?:^|\/)(?:user\?id=|users?\/|u\/|@|profile\/)/i
const REDUNDANT_PREFIX_RE_V9 = /^(?:(?:a|an)\s+|this\s+contains\s+an?\s+)?(?:image\s+(?:of|for)|picture\s+(?:of|for)|photo(?:graph)?\s+(?:of|for)|graphic\s+of|icon\s+of|illustration\s+of|screenshot\s+of)\b/i
const AI_SLOP_OPENER_RE_V9 = /^(?:a\s+(?:high[- ]resolution|photorealistic|minimalist|vibrant|detailed|stunning|close[- ]up|wide[- ]angle)\s+(?:photo(?:graph)?|image|illustration|render|depiction)|the\s+image\s+(?:shows|depicts|features|captures)|this\s+(?:image|photograph|picture)\s+(?:shows|depicts|features))/i
const COMPACT_METRIC_RE_V9 = /^\d+(?:[.,]\d+)?[kmb]\+?$/i
const BARE_NUMERIC_RE_V9 = /^\d{1,3}(?:,\d{3})*$/
const ANY_SNAKE_RE_V9 = /^[A-Z0-9]+(?:_[A-Z0-9]+)+$/i
const TRAILING_PUNCT_RE_V9 = /[:*]+$/g
const HTML_ENTITY_RE_V9 = /&(?:#\d+|#x[0-9a-f]+|[a-z]+);/gi
const NON_ALNUM_CLEAN_RE_V9 = /[^a-z0-9\u00C0-\u024F\s]+/g
const GENERIC_INTERACTIVE_V9 = new Set([
  'click here',
  'click',
  'here',
  'read more',
  'learn more',
  'more',
  'see more',
  'view more',
  'more info',
  'link',
  'go',
  'info',
  'this link',
  'website',
  'page',
])
const GENERIC_LINK_ONLY_V9 = new Set(['details', 'continue', 'download'])
const GENERIC_HEADING_V9 = new Set(['heading', 'title', 'untitled', 'placeholder', 'blank', 'null', 'undefined', 'none', 'text', 'header', 'section', 'content'])
const GENERIC_INPUT_V9 = new Set(['info', 'menu', 'data', 'value', 'text', 'enter', 'item', 'detail', 'details', 'input', 'field', 'search here', 'heading', 'title'])

/** Exact 40 deterministic features (32 v8 + 8 soft/hard arbiter signals) matching `training/v9/features_v9.py`. */
export function extractV9RuleFeatures(sample: V4SampleInput): Float32Array {
  const base32 = extractV8RuleFeatures(sample)
  const out = new Float32Array(40)
  out.set(base32, 0)

  const role = (sample.role || 'img').toLowerCase()
  const name = (sample.primaryText || '').replace(WS_RE, ' ').trim()
  const lower = name.toLowerCase()
  const strippedLower = lower.replace(TRAILING_PUNCT_RE_V9, '').trim()
  const ctx = sample.context ?? {}
  const secondaryRaw = sample.secondaryText ?? ctx.adjacentVisibleTextNoSelf ?? ''
  const adj = secondaryRaw.replace(WS_RE, ' ').trim()
  const url = (ctx.urlHint || '').replace(WS_RE, ' ').trim()
  const visibleRaw = (ctx.visibleLabel || '').replace(WS_RE, ' ').trim()
  const dup = Math.max(1, ctx.duplicateCount || 1)
  const wc = name ? name.split(' ').length : 0
  const isDownload = Boolean(ctx.isDownload)

  const isUserHandle = role === 'link' && USER_PROFILE_URL_RE_V9.test(url)
  const softCodeId = (ANY_SNAKE_RE_V9.test(name) && !isUserHandle) || CAMEL_CODE_RE.test(name) || (role === 'img' && KEBAB_RE.test(name))

  let softLabelInName = false
  if (visibleRaw && !COMPACT_METRIC_RE_V9.test(visibleRaw) && !BARE_NUMERIC_RE_V9.test(visibleRaw)) {
    const nClean = lower.replace(HTML_ENTITY_RE_V9, ' ').replace(NON_ALNUM_CLEAN_RE_V9, ' ').replace(WS_RE, ' ').trim()
    const vClean = visibleRaw.toLowerCase().replace(HTML_ENTITY_RE_V9, ' ').replace(NON_ALNUM_CLEAN_RE_V9, ' ').replace(WS_RE, ' ').trim()
    const isHeadlinePrefix = nClean.split(' ').length >= 3 && vClean.startsWith(`${nClean} `)
    if (vClean.length >= 2 && !` ${nClean} `.includes(` ${vClean} `) && !isHeadlinePrefix)
      softLabelInName = true
  }

  const softGenericInteractive = (role === 'link' || role === 'button')
    && (GENERIC_INTERACTIVE_V9.has(lower) || (role === 'link' && GENERIC_LINK_ONLY_V9.has(lower)))

  const softDuplicateInteractive = (role === 'link' && url.length > 0 && ((dup >= 3 && wc <= 3) || (dup >= 2 && wc === 1)))
    || (role === 'button' && dup >= 3 && wc <= 2 && !adj && !(ctx.tableHeaders || '').trim())

  const softAiSlop = role === 'img' && (AI_SLOP_OPENER_RE_V9.test(name) || name.length > 180)

  const softFilenameUrl = !isDownload && (
    FILE_EXT_RE.test(name)
    || CAMERA_RE.test(name)
    || DATE_SEQ_RE_V9.test(name)
    || HEX_HASH_RE_V9.test(name)
    || RAW_URL_RE.test(name)
  )

  const softGenericLabel = (role === 'heading' && GENERIC_HEADING_V9.has(strippedLower))
    || (role === 'input' && (GENERIC_WORDS.has(strippedLower) || GENERIC_INPUT_V9.has(strippedLower)))

  const hardDetSignal = SYMBOLS_ONLY_RE_V9.test(name)
    || OBJECT_LEAK_RE_V9.test(name)
    || RAW_HTML_TAG_RE_V9.test(name)
    || (role === 'img' && (base32[16] > 0.5 || GENERIC_WORDS.has(lower) || REDUNDANT_PREFIX_RE_V9.test(name)))

  out[32] = softCodeId ? 1 : 0
  out[33] = softLabelInName ? 1 : 0
  out[34] = softGenericInteractive ? 1 : 0
  out[35] = softDuplicateInteractive ? 1 : 0
  out[36] = softAiSlop ? 1 : 0
  out[37] = softFilenameUrl ? 1 : 0
  out[38] = softGenericLabel ? 1 : 0
  out[39] = hardDetSignal ? 1 : 0
  return out
}
