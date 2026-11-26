import type { AccNameInput, AuditOutcome, DefectClass, NormalizedAccNameInput } from './types.ts'

const WS_RE = /\s+/g
const FILE_EXT_RE = /\.(?:jpe?g|png|gif|bmp|svg|webp|tiff?|ico|avif|heic|pdf)\b/i
const CAMERA_NAME_RE = /^(?:img|dsc|dscn|dcim|photo|image|pic|screen\s*shot|capture|pxl|mvimg)[_\-\s]?\d{2,}/i
const DATE_SEQ_RE = /^\d{6,8}[_-]\d{1,4}$/
const HEX_HASH_RE = /^(?:[0-9a-f]{16,}|[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})$/i
const RAW_URL_RE = /^(?:https?:\/\/|www\.)\S+$/i
const SYMBOLS_ONLY_RE = /^[\W_]+$/
const SNAKE_ID_RE = /^[a-z0-9]+(?:_[a-z0-9]+)+$/
const KEBAB_ID_RE = /^[a-z0-9]+(?:-[a-z0-9]+)+$/
const CAMEL_ICON_ID_RE = /^(?:[a-z]{2,}[A-Z][a-z][A-Za-z0-9]*|[A-Z][a-z]+[A-Z][A-Za-z0-9]*(?:Icon|Img|Image|Logo|Banner|Btn|Button))$/
const REDUNDANT_PREFIX_RE = /^(?:image of|picture of|photo(?:graph)? of|graphic of|icon of|illustration of|screenshot of)\b/i
const AI_SLOP_OPENER_RE = /^(?:a\s+(?:high[- ]resolution|photorealistic|minimalist|vibrant|detailed|stunning|close[- ]up|wide[- ]angle)\s+(?:photo(?:graph)?|image|illustration|render|depiction)|the\s+image\s+(?:shows|depicts|features|captures)|this\s+(?:image|photograph|picture)\s+(?:shows|depicts|features))/i
const HTML_ENTITY_RE = /&(?:gt|lt|amp|quot|nbsp|#x?[0-9a-f]+);/gi
const PAREN_HINT_RE = /\([^)]*\)/g
const NON_ALNUM_RE = /[^\p{L}\p{N}\s]+/gu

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
      enclosingText: ctx.enclosingText,
      lang: ctx.lang,
    },
  }
}

function normalizeForLabelInName(input: string): string {
  return input
    .replace(HTML_ENTITY_RE, ' ')
    .replace(PAREN_HINT_RE, ' ')
    .replace(NON_ALNUM_RE, ' ')
    .replace(WS_RE, ' ')
    .trim()
    .toLowerCase()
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

/** High-precision deterministic DOM accessible-name rules (Layer 1). */
export function auditRules(rawInput: AccNameInput): AuditOutcome {
  const sample = normalizeAccNameInput(rawInput)
  const name = normalizeText(sample.accName)
  const lower = name.toLowerCase()
  const adj = normalizeText(sample.context.adjacentVisibleTextNoSelf).toLowerCase()
  if (!name)
    return pass(0.5, 'Empty accessible name is outside semantic audit scope')

  // Respect download links where filenames can be valid accessible names (W3C ACT 9eb3f6).
  if (!sample.context.isDownload && (FILE_EXT_RE.test(name) || CAMERA_NAME_RE.test(name) || DATE_SEQ_RE.test(name) || HEX_HASH_RE.test(name) || RAW_URL_RE.test(name)))
    return flag('filename-or-code', 'gpu-a11y/filename', 'Accessible name is a filename, camera ID, or raw URL')

  // Hyphenated slugs like "web-bot-auth" are valid link/heading text; flag kebab-case IDs on images only.
  if (SNAKE_ID_RE.test(name) || CAMEL_ICON_ID_RE.test(name) || (sample.role === 'img' && KEBAB_ID_RE.test(name)))
    return flag('filename-or-code', 'gpu-a11y/code-id', 'Accessible name looks like a code identifier')

  if (SYMBOLS_ONLY_RE.test(name))
    return flag('generic-placeholder', 'gpu-a11y/symbols', 'Accessible name contains only symbols')

  // WCAG 2.5.3 Label in Name check with punctuation, entities, and parenthetical hints stripped.
  if (sample.context.visibleLabel) {
    const visibleClean = normalizeForLabelInName(sample.context.visibleLabel)
    const nameClean = normalizeForLabelInName(name)
    const visWords = visibleClean.split(' ').filter(w => w.length >= 2)
    const nameWords = new Set(nameClean.split(' ').filter(w => w.length >= 2))
    const shared = visWords.filter(w => nameWords.has(w)).length
    if (visibleClean.length >= 2 && !nameClean.includes(visibleClean) && shared === 0)
      return flag('ambiguous-in-context', 'gpu-a11y/label-in-name', 'Accessible name does not contain the visible label (WCAG 2.5.3)')
  }

  if (sample.role === 'img' && adj.length >= 4 && lower.length >= 4 && (lower === adj || adj.includes(lower)))
    return flag('redundant-with-context', 'gpu-a11y/exact-redundant', 'Image alt text duplicates adjacent visible text')

  if (sample.role === 'img' && (GENERIC_ALT.has(lower) || REDUNDANT_PREFIX_RE.test(name)))
    return flag('generic-placeholder', 'gpu-a11y/generic-alt', 'Alt text uses a generic word or redundant media prefix')

  if ((sample.role === 'heading' || sample.role === 'input') && (GENERIC_ALT.has(lower) || lower === 'heading' || lower === 'title' || lower === 'input' || lower === 'field' || lower === 'search here'))
    return flag('generic-placeholder', 'gpu-a11y/generic-label', 'Heading or form label uses a generic placeholder')

  if (sample.role === 'link' || sample.role === 'button') {
    if (GENERIC_INTERACTIVE.has(lower) || (sample.role === 'link' && GENERIC_LINK_ONLY.has(lower)))
      return flag('ambiguous-in-context', 'gpu-a11y/generic-interactive', 'Interactive control uses generic wording')

    // Flag repeated short labels only on links pointing to distinct URLs (avoids FP on per-row/per-dialog Close/Remove buttons).
    const wordCount = name.split(' ').length
    if (sample.role === 'link' && sample.context.urlHint && ((sample.context.duplicateCount >= 3 && wordCount <= 3) || (sample.context.duplicateCount >= 2 && wordCount === 1)))
      return flag('ambiguous-in-context', 'gpu-a11y/duplicate-interactive', 'Short link label repeats across distinct destinations')
  }

  if (sample.role === 'img' && (AI_SLOP_OPENER_RE.test(name) || name.length > 180))
    return flag('ai-slop-verbose', 'gpu-a11y/ai-slop', 'Alt text matches a verbose AI-generated description pattern')

  return pass()
}
