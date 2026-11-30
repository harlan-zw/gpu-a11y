import type { AccNameInput, AuditOutcome, DefectClass, NormalizedAccNameInput } from './types.ts'

const WS_RE = /\s+/g
const FILE_EXT_RE = /\.(?:jpe?g|png|gif|bmp|svg|webp|tiff?|ico|avif|heic|pdf)\b/i
const FILE_NAME_RE = /^[^\s<>]+\.(?:jpe?g|png|gif|bmp|svg|webp|tiff?|ico|avif|heic|pdf)(?:[?#]\S*)?$/i
const CAMERA_NAME_RE = /^(?:img|dsc|dscn|dcim|photo|image|pic|screen\s*shot|capture|pxl|mvimg)[_\-\s]?\d{2,}/i
const DATE_SEQ_RE = /^\d{6,8}[_-]\d{1,4}$/
const HEX_HASH_RE = /^(?:[0-9a-f]{16,}|[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})$/i
const RAW_URL_RE = /^(?:https?:\/\/|www\.)\S+$/i
const SYMBOLS_ONLY_RE = /^[^\p{L}\p{N}]+$/u
const OBJECT_LEAK_RE = /\[object\s+object\]/i
const RAW_HTML_TAG_RE = /<\/?(?:em|strong|span|div|[abip]|br|img|svg|h[1-6])\b[^>]*>/i
const RAW_HTML_WRAPPED_RE = /^<(?:em|strong|span|div|[abip]|br|img|svg|h[1-6])\b|<\/(?:em|strong|span|div|[abip]|img|svg|h[1-6])>/i
const EMPTY_TEMPLATE_SLOTS_RE = /,\s*,/
const IMG_TEMPLATE_LEAK_RE = /\b(?:undefined|null|nan)\s+(?:logo|avatar|icon|image|photo|picture|banner|thumbnail|graphic)\b/i
const IMAGE_UNAVAILABLE_RE = /^image\s+unavailable\b/i
const COMPACT_METRIC_RE = /^\d+(?:[.,]\d+)?[kmb]\+?$/i
const BARE_NUMERIC_BADGE_RE = /^\d{1,3}$/
const TRAILING_COUNT_BADGE_RE = /\s+\d{1,3}$/
const KEYBOARD_HINT_RE = /\b(?:press|use)\s+(?:the\s+)?(?:enter|space|escape|esc|tab|arrow|up|down|left|right)\b/i
const KBD_SHORTCUT_SUFFIX_RE = /(?:\s+(?:ctrl|cmd|command|meta|alt|shift|[⌘⌃⌥])(?:\s?\+)?){1,3}\s*[a-z0-9/]$/i
const TRAILING_SLASH_KEY_RE = /\s+\/$/
const USER_PROFILE_URL_RE = /(?:^|\/)(?:user\?id=|users?\/|u\/|@|profile\/)/i
const DIGIT_COMMA_RE = /(\d),(\d)/g
const AMPERSAND_RE = /\s*&\s*/g
const LEADING_LETTER_RE = /^\p{L}/u
const HAS_DIGIT_RE = /\d/
const SNAKE_ID_RE = /^[a-z0-9]+(?:_[a-z0-9]+)+$/i
const KEBAB_ID_RE = /^[a-z0-9]+(?:-[a-z0-9]+)+$/
const CAMEL_ICON_ID_RE = /^(?:[a-z]{2,}[A-Z][a-z][A-Za-z0-9]*|[A-Z][a-z]+[A-Z][A-Za-z0-9]*(?:Icon|Img|Image|Logo|Banner|Btn|Button))$/
const API_SYMBOL_RE = /^(?:use|define|create|on|get|set|is|has|to|with)[A-Z][a-zA-Z0-9]*$/
const UI_CODE_SUFFIX_RE = /(?:Icon|Img|Image|Logo|Banner|Btn|Button|Modal|Sidebar|Nav|Header|Footer)$/
const ACTION_PREFIX_COLON_RE = /^(?:enlarge|open|view|show|preview|expand|copy|download)\s+(?:image|diagram|photo|screenshot|chart|prompt|code|snippet):/i
const IMG_CAMEL_VAR_PREFIX_RE = /^[a-z]{2,}[A-Z][a-zA-Z0-9]*\s+(?:logo|avatar|icon|image|photo|banner)$/
const REDUNDANT_PREFIX_RE = /^(?:(?:a|an)\s+|this\s+contains\s+an?\s+)?(?:image\s+(?:of|for)|picture\s+(?:of|for)|photo(?:graph)?\s+(?:of|for)|graphic\s+of|icon\s+of|illustration\s+of|screenshot\s+of)\b/i
const TRAILING_INPUT_ROLE_RE = /\s+checkbox$/i
const AI_SLOP_OPENER_RE = /^(?:a\s+(?:high[- ]resolution|photorealistic|minimalist|vibrant|detailed|stunning|close[- ]up|wide[- ]angle)\s+(?:photo(?:graph)?|image|illustration|render|depiction)|the\s+image\s+(?:shows|depicts|features|captures)|this\s+(?:image|photograph|picture)\s+(?:shows|depicts|features))/i
const HTML_ENTITY_RE = /&(?:gt|lt|amp|quot|nbsp|times|divide|minus|plus|ndash|mdash|hellip|#x?[0-9a-f]+);/gi
const PAREN_HINT_RE = /\([^)]*\)/g
const SOFT_HYPHEN_CTRL_RE = /[\u00AD\u200B-\u200D\uFEFF]/g
const NON_ALNUM_RE = /[^a-z0-9\u00C0-\u024F\u3040-\u9FFF\s]+/g
const STOPWORDS = new Set(['a', 'an', 'the', 'of', 'in', 'on', 'at', 'to', 'for', 'and', 'or', 'with', 'by', 'is', 'are', 'be', 'from'])
const ABBREV_DOT_RE = /\b(?:mr|mrs|ms|dr|st|jr|sr|vs|oz|fl|no|inc|ltd|co)\./gi
const SENTENCE_BREAK_GLOBAL_RE = /[.!?]\s+[A-Z]/g

const GENERIC_HEADING_LABELS = new Set([
  'heading',
  'title',
  'untitled',
  'placeholder',
  'blank',
  'null',
  'undefined',
  'none',
  'text',
  'header',
  'section',
  'content',
])

const GENERIC_INPUT_LABELS = new Set([
  'info',
  'menu',
  'data',
  'value',
  'text',
  'enter',
  'item',
  'detail',
  'details',
  'input',
  'field',
  'search here',
  'heading',
  'title',
])

type InputSlot = 'email' | 'phone' | 'date' | 'url' | 'address' | 'postal' | 'person_name' | 'password' | 'age' | 'card'

const SINGLE_ALPHA_RE = /[a-z]/
const TRAILING_LABEL_PUNCT_RE = /[:*]+$/g
const SLOT_CLEAN_RE = /[^a-z0-9\s_-]+/g
const FIELD_SPLIT_RE = /[^a-z0-9]+/
const LABEL_EMAIL_RE = /\b(?:e-?mail|email\s*address)\b/
const LABEL_PHONE_RE = /\b(?:phone|telephone|mobile|cell|tel)\b/
const LABEL_PASSWORD_RE = /\b(?:password|passphrase|passcode)\b/
const LABEL_CARD_RE = /\b(?:credit\s*card|card\s*number|debit\s*card|cvv|cvc)\b/
const LABEL_DATE_RE = /\b(?:date\s*of\s*birth|birth\s*date|birthday|dob|date)\b/
const LABEL_AGE_RE = /\b(?:age|years\s*old)\b/
const LABEL_POSTAL_RE = /\b(?:zip\s*code|postal\s*code|postcode)\b/
const LABEL_ADDRESS_RE = /\b(?:street|address|addr|city|state|country)\b/
const LABEL_PERSON_NAME_RE = /\b(?:first\s*name|last\s*name|full\s*name|given\s*name|family\s*name|surname|your\s*name)\b/
const LABEL_URL_RE = /\b(?:website|url|homepage|domain)\b/

const FIELD_EMAIL_RE = /\b(?:email|e_mail|mail)\b/
const FIELD_PHONE_RE = /\b(?:phone|tel|telephone|mobile)\b/
const FIELD_PASSWORD_RE = /\b(?:password|passwd|pwd)\b/
const FIELD_DATE_RE = /\b(?:dob|birthdate|birthday|bday)\b/
const FIELD_AGE_RE = /\bage\b/
const FIELD_POSTAL_RE = /\b(?:zip|zipcode|postal|postcode)\b/
const FIELD_ADDRESS_RE = /\b(?:street|addr|address|address1|address2|city)\b/
const FIELD_PERSON_NAME_RE = /\b(?:fname|lname|firstname|lastname|fullname|givenname|familyname|surname)\b/
const FIELD_URL_RE = /\b(?:website|url|homepage)\b/

function inferInputLabelSlot(text: string): InputSlot | undefined {
  const s = text.toLowerCase().replace(SLOT_CLEAN_RE, ' ').replace(WS_RE, ' ').trim()
  if (LABEL_EMAIL_RE.test(s))
    return 'email'
  if (LABEL_PHONE_RE.test(s))
    return 'phone'
  if (LABEL_PASSWORD_RE.test(s))
    return 'password'
  if (LABEL_CARD_RE.test(s))
    return 'card'
  if (LABEL_DATE_RE.test(s))
    return 'date'
  if (LABEL_AGE_RE.test(s))
    return 'age'
  if (LABEL_POSTAL_RE.test(s))
    return 'postal'
  if (LABEL_ADDRESS_RE.test(s))
    return 'address'
  if (LABEL_PERSON_NAME_RE.test(s))
    return 'person_name'
  if (LABEL_URL_RE.test(s))
    return 'url'
  return undefined
}

function inferFieldNameSlot(fieldHint: string): InputSlot | undefined {
  const tokens = fieldHint.toLowerCase().split(FIELD_SPLIT_RE).filter(Boolean)
  const joined = tokens.join(' ')
  if (!joined)
    return undefined
  if (FIELD_EMAIL_RE.test(joined))
    return 'email'
  if (FIELD_PHONE_RE.test(joined))
    return 'phone'
  if (FIELD_PASSWORD_RE.test(joined))
    return 'password'
  if (FIELD_DATE_RE.test(joined))
    return 'date'
  if (FIELD_AGE_RE.test(joined))
    return 'age'
  if (FIELD_POSTAL_RE.test(joined))
    return 'postal'
  if (FIELD_ADDRESS_RE.test(joined))
    return 'address'
  if (FIELD_PERSON_NAME_RE.test(joined))
    return 'person_name'
  if (FIELD_URL_RE.test(joined))
    return 'url'
  return undefined
}

const COMPATIBLE_INPUT_SLOTS = new Set([
  'address:postal',
  'postal:address',
  'date:age',
  'age:date',
])

type SiteLinkSlot = 'privacy' | 'terms' | 'pricing' | 'login'
type SocialLinkSlot = 'github' | 'linkedin' | 'twitter' | 'youtube' | 'instagram' | 'facebook' | 'discord' | 'tiktok'

const HREF_REDIRECT_OR_SHARE_RE = /sharer|intent\/|share\?|oauth|redirect|return_to=|next=|callback|url=/i
const HREF_PRIVACY_RE = /(?:^|\/)(?:privacy(?:-?policy)?|data-privacy)(?:\/|$|\.)/i
const HREF_TERMS_RE = /(?:^|\/)(?:terms(?:-of-(?:service|use)|-and-conditions)?|tos|eula)(?:\/|$|\.)/i
const HREF_PRICING_RE = /(?:^|\/)pricing(?:\/|$|\.)/i
const HREF_LOGIN_RE = /(?:^|\/)(?:login|log-in|signin|sign-in)(?:\/|$|\.)/i

const LINK_TEXT_PRIVACY_RE = /^(?:privacy|privacy\s+policy|your\s+privacy|data\s+privacy)$/
const LINK_TEXT_TERMS_RE = /^(?:terms|terms\s+of\s+(?:service|use)|terms\s+(?:and|&)\s+conditions|user\s+agreement)$/
const LINK_TEXT_PRICING_RE = /^(?:pricing|plans?\s+(?:and|&)\s+pricing|view\s+pricing)$/
const LINK_TEXT_LOGIN_RE = /^(?:log\s*in|sign\s*in|member\s+login|account\s+login)$/

const SOCIAL_HOST_PATTERNS: ReadonlyArray<readonly [SocialLinkSlot, RegExp]> = [
  ['github', /^(?:www\.)?github\.com$/i],
  ['linkedin', /^(?:www\.)?linkedin\.com$/i],
  ['twitter', /^(?:www\.|mobile\.)?(?:twitter\.com|x\.com)$/i],
  ['youtube', /^(?:www\.|m\.)?(?:youtube\.com|youtu\.be)$/i],
  ['instagram', /^(?:www\.)?instagram\.com$/i],
  ['facebook', /^(?:www\.|m\.)?facebook\.com$/i],
  ['discord', /^(?:www\.)?(?:discord\.gg|discord\.com)$/i],
  ['tiktok', /^(?:www\.)?tiktok\.com$/i],
]

const SOCIAL_TEXT_PATTERNS: ReadonlyArray<readonly [SocialLinkSlot, RegExp]> = [
  ['github', /\bgithub\b/i],
  ['linkedin', /\blinkedin\b/i],
  ['twitter', /\b(?:twitter|x\.com)\b|\bon\s+x\b/i],
  ['youtube', /\byoutube\b/i],
  ['instagram', /\binstagram\b/i],
  ['facebook', /\bfacebook\b/i],
  ['discord', /\bdiscord\b/i],
  ['tiktok', /\btiktok\b/i],
]

const HREF_QUERY_HASH_RE = /[?#]/

function inferSiteHrefSlot(href: string): SiteLinkSlot | undefined {
  let path = href.trim()
  if (path.startsWith('http://') || path.startsWith('https://')) {
    try {
      path = new URL(path).pathname
    }
    catch {
      return undefined
    }
  }
  else {
    path = path.split(HREF_QUERY_HASH_RE)[0] ?? ''
  }
  if (HREF_PRIVACY_RE.test(path))
    return 'privacy'
  if (HREF_TERMS_RE.test(path))
    return 'terms'
  if (HREF_PRICING_RE.test(path))
    return 'pricing'
  if (HREF_LOGIN_RE.test(path))
    return 'login'
  return undefined
}

function inferSiteTextSlot(lower: string): SiteLinkSlot | undefined {
  if (LINK_TEXT_PRIVACY_RE.test(lower))
    return 'privacy'
  if (LINK_TEXT_TERMS_RE.test(lower))
    return 'terms'
  if (LINK_TEXT_PRICING_RE.test(lower))
    return 'pricing'
  if (LINK_TEXT_LOGIN_RE.test(lower))
    return 'login'
  return undefined
}

function inferSocialHrefSlot(href: string): SocialLinkSlot | undefined {
  if (!href.startsWith('http://') && !href.startsWith('https://'))
    return undefined
  let parsed: URL
  try {
    parsed = new URL(href)
  }
  catch {
    return undefined
  }
  // Never treat legal/auth subpages hosted on social domains as profile links.
  if (HREF_PRIVACY_RE.test(parsed.pathname) || HREF_TERMS_RE.test(parsed.pathname) || HREF_LOGIN_RE.test(parsed.pathname))
    return undefined
  for (const [slot, re] of SOCIAL_HOST_PATTERNS) {
    if (re.test(parsed.hostname))
      return slot
  }
  return undefined
}

function inferSocialTextSlot(name: string): SocialLinkSlot | undefined {
  let matched: SocialLinkSlot | undefined
  for (const [slot, re] of SOCIAL_TEXT_PATTERNS) {
    if (re.test(name)) {
      if (matched)
        return undefined
      matched = slot
    }
  }
  return matched
}

const GENERIC_ALT = new Set([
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
  'avatar',
  'profile',
  'photo1',
  'short description',
  'enter alt text',
  'insert alt text',
  'insert alt text here',
  'alt text goes here',
  'image description',
  'describe this image',
  'default alt text',
  'screenshot image',
  'meta image',
])

const GENERIC_INTERACTIVE = new Set([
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
  'cliquez ici',
  'en savoir plus',
  'plus d\'infos',
  'mehr erfahren',
  'hier klicken',
  'leer más',
  'haz clic aquí',
  '詳細はこちら',
  'こちらをクリック',
  'もっと見る',
])

const GENERIC_LINK_ONLY = new Set([
  'details',
  'continue',
  'download',
])

const LINK_LABEL_SUFFIX_RE = /[.!…›»→➜]+$/u
const WELCOME_HEADING_RE = /^welcome(?:\s+to\b|$)/i
const PURPOSE_WORD_RE = /\p{L}{3,}/u
const LINK_PATH_WORD_RE = /[\p{L}\p{N}]+/gu
const DIACRITIC_RE = /\p{M}/gu
const GENERIC_REPEATED_LINK_LABELS = new Set([
  'clickable link',
  'open',
  'read',
  'see',
  'social icon',
  'view',
])
const ENGLISH_LOCALE_ROOT_RE = /^\/en-[a-z]{2}\/?$/i
const RELATIVE_PRODUCT_GROUP_RE = /^(?:related|similar) (?:items|products)$/
const GENERIC_LINK_PATH_WORDS = new Set(['account', 'article', 'content', 'data', 'detail', 'document', 'download', 'edit', 'entry', 'file', 'image', 'item', 'open', 'page', 'photo', 'picture', 'post', 'profile', 'read', 'report', 'result', 'see', 'show', 'story', 'view', 'visit'])
const LINK_CONTINUATIONS = new Set([
  'learn more',
  'read more',
  'read full story',
  'find out more',
  'see more',
  'view more',
  'more',
  'more info',
  'more information',
  'here',
  'click here',
  'this link',
  'details',
])
const GENERIC_LINK_PURPOSES = new Set(['home', 'main', 'menu', 'navigation', 'overview', 'welcome', 'links', 'content', 'resources', 'information', 'updates', 'latest', 'latest updates'])

function normalizeLinkLabel(name: string): string {
  return normalizeText(name).toLowerCase().replace(LINK_LABEL_SUFFIX_RE, '').trimEnd()
}

export function isContextualLinkLabel(name: string): boolean {
  return LINK_CONTINUATIONS.has(normalizeLinkLabel(name))
}

export function isGenericRepeatedLinkLabel(name: string): boolean {
  return GENERIC_REPEATED_LINK_LABELS.has(normalizeLinkLabel(name))
}

export function isLinkPurposeText(name: string): boolean {
  const text = normalizeLinkLabel(name)
  return PURPOSE_WORD_RE.test(text) && !WELCOME_HEADING_RE.test(text) && !RAW_URL_RE.test(text) && !FILE_NAME_RE.test(text)
    && !GENERIC_LINK_PURPOSES.has(text) && !GENERIC_HEADING_LABELS.has(text) && !LINK_CONTINUATIONS.has(text)
    && !GENERIC_REPEATED_LINK_LABELS.has(text)
    && !GENERIC_INTERACTIVE.has(text) && !GENERIC_LINK_ONLY.has(text)
}

function isRepeatedShortLink(sample: NormalizedAccNameInput): boolean {
  if (sample.role !== 'link' || !sample.context.urlHint || sample.context.duplicateCount < 2)
    return false
  const wordCount = normalizeText(sample.accName).split(' ').length
  return wordCount === 1 || isGenericRepeatedLinkLabel(sample.accName) || (wordCount <= 3 && sample.context.duplicateCount >= 3)
}

export function isLinkPurposeCandidate(sample: NormalizedAccNameInput): boolean {
  return sample.role === 'link' && (isContextualLinkLabel(sample.accName)
    || (isRepeatedShortLink(sample) && (isLinkPurposeText(sample.accName) || isGenericRepeatedLinkLabel(sample.accName))))
}

function isUnqualifiedEnglishLocaleLink(sample: NormalizedAccNameInput): boolean {
  const { urlHint } = sample.context
  if (normalizeLinkLabel(sample.accName) !== 'english' || !URL.canParse(urlHint, 'https://relative.invalid'))
    return false
  const target = new URL(urlHint, 'https://relative.invalid')
  return (target.protocol === 'https:' || target.protocol === 'http:') && ENGLISH_LOCALE_ROOT_RE.test(target.pathname)
}

export function hasLinkPurposeEvidence(sample: NormalizedAccNameInput): boolean {
  const evidence = sample.context.linkPurpose
  // An individual product name cannot explain which products form a related group.
  return Boolean(evidence && isLinkPurposeCandidate(sample) && isLinkPurposeText(evidence.text)
    && !RELATIVE_PRODUCT_GROUP_RE.test(normalizeLinkLabel(sample.accName)))
}

function linkPathWords(text: string): string[] {
  return (text.normalize('NFKD').replace(DIACRITIC_RE, '').toLowerCase().match(LINK_PATH_WORD_RE) ?? [])
    .filter(word => !STOPWORDS.has(word))
    .map(word => word.length > 4 && word.endsWith('s') && !word.endsWith('ss') ? word.slice(0, -1) : word)
}

export function hasRepeatedLinkTargetEvidence(sample: NormalizedAccNameInput): boolean {
  if (!sample.context.linkContextInspected || !isRepeatedShortLink(sample) || !isLinkPurposeText(sample.accName)
    || !URL.canParse(sample.context.urlHint, 'https://relative.invalid')) {
    return false
  }
  const target = new URL(sample.context.urlHint, 'https://relative.invalid')
  if (target.protocol !== 'https:' && target.protocol !== 'http:')
    return false
  let path: string
  try {
    path = decodeURIComponent(target.pathname)
  }
  catch {
    // A malformed URL cannot corroborate the label.
    return false
  }
  const labelWords = linkPathWords(sample.accName)
  const pathWords = new Set(linkPathWords(path))
  return labelWords.some(word => PURPOSE_WORD_RE.test(word) && !GENERIC_LINK_PATH_WORDS.has(word))
    && labelWords.every(word => pathWords.has(word))
}

export function normalizeText(input: string): string {
  return input.normalize('NFKC').replace(WS_RE, ' ').trim()
}

export function normalizeAccNameInput(input: AccNameInput): NormalizedAccNameInput {
  const ctx = input.context ?? {}
  return {
    role: input.role,
    accName: input.accName,
    selector: input.selector,
    line: input.line,
    column: input.column,
    context: {
      adjacentVisibleTextNoSelf: ctx.adjacentVisibleTextNoSelf ?? '',
      urlHint: ctx.urlHint ?? '',
      interactive: ctx.interactive ?? (input.role === 'link' || input.role === 'button'),
      duplicateCount: ctx.duplicateCount ?? 1,
      visibleLabel: ctx.visibleLabel,
      isDownload: ctx.isDownload ?? false,
      politeness: ctx.politeness,
      tableHeaders: ctx.tableHeaders,
      fieldsetLegend: ctx.fieldsetLegend,
      enclosingText: ctx.enclosingText,
      linkPurpose: ctx.linkPurpose,
      linkContextInspected: ctx.linkContextInspected,
      unlabeledCartCount: ctx.unlabeledCartCount,
      lang: ctx.lang,
    },
  }
}

function deduplicateDoubledLabel(s: string): string {
  const words = s.split(' ')
  if (words.length >= 2 && words.length % 2 === 0) {
    const half = words.length / 2
    const first = words.slice(0, half).join(' ')
    const second = words.slice(half).join(' ')
    if (first === second)
      return first
  }
  return s
}

function normalizeForLabelInName(input: string, stripParenHints = false): string {
  let s = input
    .replace(SOFT_HYPHEN_CTRL_RE, '')
    .replace(HTML_ENTITY_RE, ' ')
    .replace(KBD_SHORTCUT_SUFFIX_RE, '')
    .replace(TRAILING_SLASH_KEY_RE, '')
    .replace(DIGIT_COMMA_RE, '$1$2')
    .replace(AMPERSAND_RE, ' and ')
  if (stripParenHints)
    s = s.replace(PAREN_HINT_RE, ' ')
  const clean = s
    .toLowerCase()
    .replace(NON_ALNUM_RE, ' ')
    .replace(WS_RE, ' ')
    .trim()
  return deduplicateDoubledLabel(clean)
}

function isContiguousWordMatch(haystack: string, needle: string): boolean {
  if (!needle)
    return true
  return ` ${haystack} `.includes(` ${needle} `)
}

function pass(confidence = 0.85, reason = 'No deterministic rule triggered'): AuditOutcome {
  return { _tag: 'Pass', status: 'pass', defect: 'ok', confidence, reason }
}

function flag(
  defect: Exclude<DefectClass, 'ok'>,
  ruleId: string,
  reason: string,
  confidence = 0.95,
  status: 'fail' | 'review' = 'fail',
): AuditOutcome {
  return { _tag: 'Flag', status, defect, confidence, reason, ruleId, source: 'rule' }
}

/** Soft heuristic rules optionally delegated to a v9 neural arbiter in hybrid mode (empty by default so deterministic high-precision rules retain full recall). */
export const SOFT_ARBITER_RULES: ReadonlySet<string> = new Set()

/** High-precision deterministic DOM accessible-name rules (Layer 1). */
export function auditRules(rawInput: AccNameInput): AuditOutcome {
  const sample = normalizeAccNameInput(rawInput)
  const name = normalizeText(sample.accName)
  const lower = name.toLowerCase()
  const adj = normalizeText(sample.context.adjacentVisibleTextNoSelf).toLowerCase()
  if (!name) {
    if (sample.role === 'img' && sample.accName.length > 0)
      return flag('generic-placeholder', 'gpu-a11y/blank-alt', 'Image alt attribute contains only whitespace (use alt="" for decorative images)')
    return pass(0.5, 'Empty accessible name is outside semantic audit scope')
  }

  // Respect download links where filenames can be valid accessible names (W3C ACT 9eb3f6).
  const filenamePattern = sample.role === 'link' && !name.includes('<') ? FILE_NAME_RE : FILE_EXT_RE
  if (!sample.context.isDownload && (filenamePattern.test(name) || CAMERA_NAME_RE.test(name) || DATE_SEQ_RE.test(name) || HEX_HASH_RE.test(name) || RAW_URL_RE.test(name)))
    return flag('filename-or-code', 'gpu-a11y/filename', 'Accessible name is a filename, camera ID, or raw URL')

  // Hyphenated slugs like "web-bot-auth" are valid link/heading text; user profile handles like "dr_red_dog" and JS/Vue API symbols like "useHead" on docs links/buttons/headings are valid text.
  const isUserHandleLink = sample.role === 'link' && USER_PROFILE_URL_RE.test(sample.context.urlHint)
  const isDocsApiSymbol = sample.role !== 'img' && API_SYMBOL_RE.test(name) && !UI_CODE_SUFFIX_RE.test(name)
  if ((SNAKE_ID_RE.test(name) && !isUserHandleLink) || (CAMEL_ICON_ID_RE.test(name) && !isDocsApiSymbol) || (sample.role === 'img' && KEBAB_ID_RE.test(name)))
    return flag('filename-or-code', 'gpu-a11y/code-id', 'Accessible name looks like a code identifier')

  const hasRawHtmlLeak = sample.role === 'img' ? RAW_HTML_TAG_RE.test(name) : RAW_HTML_WRAPPED_RE.test(name)
  if (OBJECT_LEAK_RE.test(name) || hasRawHtmlLeak || (sample.role === 'img' && (IMG_TEMPLATE_LEAK_RE.test(name) || IMG_CAMEL_VAR_PREFIX_RE.test(name) || EMPTY_TEMPLATE_SLOTS_RE.test(name))))
    return flag('filename-or-code', 'gpu-a11y/template-leak', 'Accessible name leaks an unrendered JS template or HTML markup')

  if (IMAGE_UNAVAILABLE_RE.test(name))
    return flag('generic-placeholder', 'gpu-a11y/generic-alt', 'Accessible name leaks a broken image-unavailable placeholder')

  if (SYMBOLS_ONLY_RE.test(name))
    return flag('generic-placeholder', 'gpu-a11y/symbols', 'Accessible name contains only symbols')

  // WCAG 2.5.3 Label in Name: visible label must appear as a contiguous word-bounded substring of accName.
  if (sample.context.visibleLabel) {
    const visibleRaw = normalizeText(sample.context.visibleLabel)
    const isDescriptiveName = name.split(' ').length >= 2 && LEADING_LETTER_RE.test(name)
    const isExpandedMetricBadge = COMPACT_METRIC_RE.test(visibleRaw) && (HAS_DIGIT_RE.test(name) || isDescriptiveName)
    const isNumericCounterBadge = BARE_NUMERIC_BADGE_RE.test(visibleRaw) && isDescriptiveName
    if (!isExpandedMetricBadge && !isNumericCounterBadge) {
      const nameClean = normalizeForLabelInName(name, false)
      const visibleFull = normalizeForLabelInName(sample.context.visibleLabel, false)
      const visibleStripped = normalizeForLabelInName(sample.context.visibleLabel, true)
      const visibleNoTrailCount = visibleStripped.replace(TRAILING_COUNT_BADGE_RE, '').trim()
      const isSingleAlphaIcon = visibleStripped.length === 1 && SINGLE_ALPHA_RE.test(visibleStripped)
      const matchesFull = visibleFull.length >= 1 && isContiguousWordMatch(nameClean, visibleFull)
      const matchesStripped = visibleStripped.length >= 1 && isContiguousWordMatch(nameClean, visibleStripped)
      const matchesNoTrailCount = visibleNoTrailCount.length >= 2 && HAS_DIGIT_RE.test(nameClean) && isContiguousWordMatch(nameClean, visibleNoTrailCount)
      // Card links often put the exact headline in aria-label while visible child text appends a timestamp/excerpt.
      const isHeadlinePrefix = nameClean.split(' ').length >= 3 && visibleFull.startsWith(`${nameClean} `)
      if (visibleStripped.length >= 1 && !isSingleAlphaIcon && !matchesFull && !matchesStripped && !matchesNoTrailCount && !isHeadlinePrefix)
        return flag('ambiguous-in-context', 'gpu-a11y/label-in-name', 'Accessible name does not contain the visible label (WCAG 2.5.3)')
    }
  }

  if (sample.role === 'img' && adj.length >= 4 && lower.length >= 4) {
    const adjClean = adj.replace(NON_ALNUM_RE, ' ').replace(WS_RE, ' ').trim()
    const nameClean = lower.replace(NON_ALNUM_RE, ' ').replace(WS_RE, ' ').trim()
    const isExactCaption = lower === adj
    const isProportionalDuplicate = adj.length <= Math.min(220, Math.max(48, name.length * 2.5))
      && nameClean.length >= 4
      && isContiguousWordMatch(adjClean, nameClean)
    if (isExactCaption || isProportionalDuplicate)
      return flag('redundant-with-context', 'gpu-a11y/exact-redundant', 'Image alt text duplicates adjacent visible text')
  }

  // Catch reordered full-content-word redundancy on short captions (e.g. "Black leather running shoes" vs "Leather Running Shoes in Black - $120").
  if (sample.role === 'img' && adj.length >= 4 && adj.length <= Math.max(220, name.length * 2.5)) {
    const nameTokens = lower.replace(NON_ALNUM_RE, ' ').trim().split(WS_RE).filter(t => t.length >= 2 && !STOPWORDS.has(t))
    const adjTokenSet = new Set(adj.replace(NON_ALNUM_RE, ' ').trim().split(WS_RE).filter(t => t.length >= 2 && !STOPWORDS.has(t)))
    if (nameTokens.length >= 3 && nameTokens.every(t => adjTokenSet.has(t)))
      return flag('redundant-with-context', 'gpu-a11y/token-redundant', 'Image alt text repeats every content word of adjacent visible text')
  }

  if (sample.role === 'img' && (GENERIC_ALT.has(lower) || REDUNDANT_PREFIX_RE.test(name)))
    return flag('generic-placeholder', 'gpu-a11y/generic-alt', 'Alt text uses a generic word or redundant media prefix')

  const strippedLower = lower.replace(TRAILING_LABEL_PUNCT_RE, '').trim()
  if (sample.role === 'heading' && GENERIC_HEADING_LABELS.has(strippedLower))
    return flag('generic-placeholder', 'gpu-a11y/generic-label', 'Heading uses a generic placeholder')

  if (sample.role === 'input') {
    if (GENERIC_ALT.has(strippedLower) || GENERIC_INPUT_LABELS.has(strippedLower) || (name.split(' ').length <= 4 && TRAILING_INPUT_ROLE_RE.test(name)))
      return flag('generic-placeholder', 'gpu-a11y/generic-label', 'Form field label uses a generic placeholder or role echo')

    if (sample.context.urlHint) {
      const labelSlot = inferInputLabelSlot(name)
      const fieldSlot = inferFieldNameSlot(sample.context.urlHint)
      if (labelSlot && fieldSlot && labelSlot !== fieldSlot && !COMPATIBLE_INPUT_SLOTS.has(`${labelSlot}:${fieldSlot}`))
        return flag('generic-placeholder', 'gpu-a11y/input-slot-mismatch', `Form label (${labelSlot}) contradicts field name (${fieldSlot})`)
    }

    const inputWordCount = name.split(' ').length
    if (sample.context.duplicateCount >= 2 && inputWordCount <= 2 && !sample.context.fieldsetLegend && !sample.context.tableHeaders)
      return flag('ambiguous-in-context', 'gpu-a11y/duplicate-input-label', 'Short form field label repeats without an enclosing fieldset legend or table header')
  }

  if (sample.role === 'link' || sample.role === 'button') {
    if (sample.role === 'link' && sample.context.unlabeledCartCount)
      return flag('ambiguous-in-context', 'gpu-a11y/cart-count', 'Cart link gives only the item count')

    const hasLinkPurpose = hasLinkPurposeEvidence(sample)
    if (!hasLinkPurpose && (GENERIC_INTERACTIVE.has(lower) || (sample.role === 'link' && (GENERIC_LINK_ONLY.has(lower) || isContextualLinkLabel(name)))))
      return flag('ambiguous-in-context', 'gpu-a11y/generic-interactive', 'Interactive control uses generic wording')

    const wordCount = name.split(' ').length

    // Flag over-long pasted card/section copy inside <button> (protect abbreviations like "Ms." / "Dr.", keyboard help hints, and single-sentence lightbox/copy action labels).
    if (sample.role === 'button' && wordCount >= 14 && !KEYBOARD_HINT_RE.test(name)) {
      const deAbbrev = name.replace(ABBREV_DOT_RE, '')
      const sentenceBreaks = deAbbrev.match(SENTENCE_BREAK_GLOBAL_RE)?.length ?? 0
      const isActionPrefix = ACTION_PREFIX_COLON_RE.test(name) && sentenceBreaks === 0 && wordCount < 24
      if (!isActionPrefix && (name.includes(':') || sentenceBreaks >= 1))
        return flag('ambiguous-in-context', 'gpu-a11y/verbose-button', 'Button accessible name contains full section copy instead of a concise action label')
    }

    // Flag unambiguous destination contradictions on short links (e.g. href="/privacy-policy" labeled "Terms of Service").
    if (sample.role === 'link' && sample.context.urlHint && wordCount <= 5 && !HREF_REDIRECT_OR_SHARE_RE.test(sample.context.urlHint)) {
      const siteTextSlot = inferSiteTextSlot(lower)
      const siteHrefSlot = siteTextSlot ? inferSiteHrefSlot(sample.context.urlHint) : undefined
      if (siteTextSlot && siteHrefSlot && siteTextSlot !== siteHrefSlot)
        return flag('ambiguous-in-context', 'gpu-a11y/link-href-contradiction', `Link text (${siteTextSlot}) contradicts destination URL (${siteHrefSlot})`)

      const socialTextSlot = inferSocialTextSlot(name)
      const socialHrefSlot = socialTextSlot ? inferSocialHrefSlot(sample.context.urlHint) : undefined
      if (socialTextSlot && socialHrefSlot && socialTextSlot !== socialHrefSlot)
        return flag('ambiguous-in-context', 'gpu-a11y/link-href-contradiction', `Link text (${socialTextSlot}) contradicts destination host (${socialHrefSlot})`)
    }

    if (isRepeatedShortLink(sample) && !hasLinkPurpose && !hasRepeatedLinkTargetEvidence(sample)) {
      if (sample.context.linkContextInspected && !isGenericRepeatedLinkLabel(name)
        && !RELATIVE_PRODUCT_GROUP_RE.test(normalizeLinkLabel(name)) && !isUnqualifiedEnglishLocaleLink(sample)) {
        return flag('ambiguous-in-context', 'gpu-a11y/duplicate-interactive', 'Check whether the repeated link label identifies each destination', 0.55, 'review')
      }
      return flag('ambiguous-in-context', 'gpu-a11y/duplicate-interactive', 'Short link label repeats across distinct destinations')
    }

    if (sample.role === 'button' && sample.context.duplicateCount >= 3 && wordCount <= 2 && !sample.context.enclosingText && !sample.context.tableHeaders && !adj)
      return flag('ambiguous-in-context', 'gpu-a11y/duplicate-interactive', 'Repeated short button label lacks surrounding row or card context')
  }

  if (sample.role === 'img' && (AI_SLOP_OPENER_RE.test(name) || name.length > 180))
    return flag('ai-slop-verbose', 'gpu-a11y/ai-slop', 'Alt text matches a verbose AI-generated description pattern')

  return pass()
}
