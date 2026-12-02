import type { LinkPurposeEntry } from './link-purpose.ts'
import type {
  AriaDescriptionInput,
  AriaLabelInput,
  AriaLiveInput,
  ElementRole,
  ExtractedAuditBatch,
  NormalizedAccNameInput,
} from './types.ts'
import { elementPassageKind } from './link-passage.ts'
import { attachLinkPurposeContext, linkPurposeScope } from './link-purpose.ts'
import { normalizeText } from './rules.ts'

interface HtmlNode {
  tag: string
  attrs: Record<string, string>
  children: Array<HtmlNode | string>
  parent?: HtmlNode
  line: number
}

const VOID_TAGS = new Set([
  'area',
  'base',
  'br',
  'col',
  'embed',
  'hr',
  'img',
  'input',
  'link',
  'meta',
  'param',
  'source',
  'track',
  'wbr',
])

const ATTR_RE = /([^\s=/>]+)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'=<>`]+)))?/g
const ENTITY_RE = /&(?:amp|lt|gt|quot|apos|nbsp|#(\d+)|#x([0-9a-f]+));/gi
const WS_SPLIT_RE = /\s+/
const HEADING_TAG_RE = /^h[1-6]$/
const TAG_OPEN_RE = /[a-z]/iy
const TAG_NAME_RE = /^([a-z][a-z0-9:-]*)/i
const TAG_SCAN_LIMIT = 16_384
const NON_CONTENT_TAGS = new Set(['script', 'style', 'noscript', 'template'])
const PROSE_SKIP_TAGS = new Set(['script', 'style', 'noscript', 'template', 'code', 'pre', 'svg', 'kbd', 'samp'])
const LIVE_INTERACTIVE_TAGS = new Set(['a', 'button', 'input', 'select', 'textarea'])
const BUTTON_DUP_SCOPE_TAGS = new Set(['dialog', 'form', 'header', 'footer', 'nav'])
const BUTTON_DUP_SCOPE_ROLES = new Set(['dialog', 'alertdialog', 'form', 'banner', 'contentinfo', 'navigation'])
const INLINE_ERROR_HINT_RE = /(?:^|[-_\s])(?:error|invalid|err[-_]?msg|field[-_]?error|form[-_]?error|validation[-_]?error|helper[-_]?error)(?:$|[-_\s])/i

const HTML_ENTITIES: Record<string, string> = {
  '&amp;': '&',
  '&lt;': '<',
  '&gt;': '>',
  '&quot;': '"',
  '&apos;': '\'',
  '&nbsp;': ' ',
}

function decodeEntities(text: string): string {
  return text.replace(ENTITY_RE, (m, dec?: string, hex?: string) => {
    if (dec) {
      const code = Number.parseInt(dec, 10)
      return code > 0 && code <= 0x10FFFF ? String.fromCodePoint(code) : m
    }
    if (hex) {
      const code = Number.parseInt(hex, 16)
      return code > 0 && code <= 0x10FFFF ? String.fromCodePoint(code) : m
    }
    return HTML_ENTITIES[m.toLowerCase()] ?? m
  })
}

function parseAttributes(raw: string): Record<string, string> {
  const attrs: Record<string, string> = {}
  ATTR_RE.lastIndex = 0
  for (let match = ATTR_RE.exec(raw); match !== null; match = ATTR_RE.exec(raw)) {
    const key = match[1].toLowerCase()
    const val = match[2] ?? match[3] ?? match[4] ?? ''
    attrs[key] = decodeEntities(val)
  }
  return attrs
}

function countNewlines(str: string, start: number, end: number): number {
  let n = 0
  for (let i = start; i < end; i++) {
    if (str.charCodeAt(i) === 10)
      n++
  }
  return n
}

function findTagEnd(html: string, start: number): number {
  const limit = Math.min(html.length, start + TAG_SCAN_LIMIT)
  let quote = 0
  for (let i = start; i < limit; i++) {
    const c = html.charCodeAt(i)
    if (quote !== 0) {
      if (c === quote)
        quote = 0
    }
    else if (c === 34 || c === 39) {
      quote = c
    }
    else if (c === 62) {
      return i
    }
  }
  return -1
}

function findLongTagEnd(html: string, start: number): number {
  let state: 'name' | 'before-value' | 'unquoted-value' | 34 | 39 = 'name'
  for (let i = start; i < html.length; i++) {
    const c = html.charCodeAt(i)
    if (typeof state === 'number') {
      if (c === state)
        state = 'name'
      continue
    }
    if (c === 62)
      return i
    if (c === 32 || (c >= 9 && c <= 13 && c !== 11)) {
      if (state === 'unquoted-value')
        state = 'name'
      continue
    }
    // An apostrophe in a malformed unquoted value cannot start a quoted value.
    if (state === 'before-value') {
      state = c === 34 || c === 39 ? c : 'unquoted-value'
    }
    else if (state === 'name' && c === 61) {
      state = 'before-value'
    }
  }
  return -1
}

function parseHtml(html: string): HtmlNode {
  const cleaned = html
  const lowerHtml = html.toLowerCase()
  const root: HtmlNode = { tag: '#root', attrs: {}, children: [], line: 1 }
  const stack: HtmlNode[] = [root]
  let line = 1
  let pos = 0
  let checkedTagThrough = 0
  const len = cleaned.length

  while (pos < len) {
    const lt = cleaned.indexOf('<', pos)
    if (lt === -1) {
      const text = cleaned.slice(pos)
      if (text)
        stack.at(-1)!.children.push(decodeEntities(text))
      break
    }

    if (lt > pos) {
      const text = cleaned.slice(pos, lt)
      line += countNewlines(cleaned, pos, lt)
      stack.at(-1)!.children.push(decodeEntities(text))
      pos = lt
    }

    if (cleaned.startsWith('<!--', pos)) {
      const end = cleaned.indexOf('-->', pos + 4)
      const next = end === -1 ? len : end + 3
      line += countNewlines(cleaned, pos, next)
      pos = next
      continue
    }

    let gt = findTagEnd(cleaned, pos + 1)
    if (gt === -1 && pos >= checkedTagThrough) {
      TAG_OPEN_RE.lastIndex = pos + 1
      if (TAG_OPEN_RE.test(cleaned)) {
        const end = findLongTagEnd(cleaned, pos + 1)
        // Inspect each span once. Recovery on malformed input must not rescan its suffix.
        checkedTagThrough = end < 0 ? len : end + 1
        if (end >= pos + 1 + TAG_SCAN_LIMIT)
          gt = end
      }
    }
    if (gt === -1) {
      stack.at(-1)!.children.push('<')
      pos++
      continue
    }

    const tokenLine = line
    line += countNewlines(cleaned, pos, gt + 1)
    const inner = cleaned.slice(pos + 1, gt)
    pos = gt + 1

    const isClosing = inner.startsWith('/')
    const body = isClosing ? inner.slice(1) : inner
    const nameMatch = TAG_NAME_RE.exec(body)
    if (!nameMatch)
      continue
    const tag = nameMatch[1].toLowerCase()

    if (isClosing) {
      for (let i = stack.length - 1; i > 0; i--) {
        if (stack[i].tag === tag) {
          stack.length = i
          break
        }
      }
      continue
    }

    if (NON_CONTENT_TAGS.has(tag)) {
      const closeNeedle = `</${tag}`
      const closeIdx = lowerHtml.indexOf(closeNeedle, pos)
      if (closeIdx === -1) {
        pos = len
        break
      }
      const closeEnd = cleaned.indexOf('>', closeIdx + closeNeedle.length)
      const next = closeEnd === -1 ? len : closeEnd + 1
      line += countNewlines(cleaned, pos, next)
      pos = next
      continue
    }

    let rawAttrs = body.slice(nameMatch[0].length)
    const trimmedEnd = rawAttrs.trimEnd()
    const selfClosing = trimmedEnd.endsWith('/') || VOID_TAGS.has(tag)
    if (trimmedEnd.endsWith('/'))
      rawAttrs = trimmedEnd.slice(0, -1)

    const attrs = parseAttributes(rawAttrs)
    const parent = stack.at(-1)!
    const node: HtmlNode = { tag, attrs, children: [], parent, line: tokenLine }
    parent.children.push(node)
    if (!selfClosing && stack.length < 256)
      stack.push(node)
  }

  return root
}

function isHiddenNode(node: HtmlNode): boolean {
  let cur: HtmlNode | undefined = node
  while (cur && cur.tag !== '#root') {
    if ('hidden' in cur.attrs || cur.attrs['aria-hidden'] === 'true')
      return true
    cur = cur.parent
  }
  return false
}

const SR_ONLY_CLASS_RE = /(?:^|\s)(?:sr-only|visually-hidden|screen-reader-text)(?:\s|$)/i
const TW_DESKTOP_SHOW_RE = /^(?:sm|md|lg|xl|2xl):(?:inline|inline-block|inline-flex|inline-grid|block|flex|grid|table|table-cell|contents|list-item|flow-root)$/
const TW_DESKTOP_HIDE_RE = /^(?:sm|md|lg|xl|2xl):hidden$/
const BS_DESKTOP_SHOW_RE = /^d-(?:sm|md|lg|xl|xxl)-(?:inline|inline-block|inline-flex|block|flex|grid|table|table-cell)$/
const BS_DESKTOP_HIDE_RE = /^d-(?:sm|md|lg|xl|xxl)-none$/
const ABS_HTTP_RE = /^https?:\/\//i
const TRAILING_SLASH_RE = /\/+$/

function isDesktopHiddenClass(cls: string): boolean {
  const tokens = cls.trim().split(WS_SPLIT_RE)
  let hasHidden = false
  let hasTwDesktopShow = false
  let hasDNone = false
  let hasBsDesktopShow = false
  for (const tok of tokens) {
    if (TW_DESKTOP_HIDE_RE.test(tok) || BS_DESKTOP_HIDE_RE.test(tok))
      return true
    if (tok === 'hidden')
      hasHidden = true
    else if (TW_DESKTOP_SHOW_RE.test(tok))
      hasTwDesktopShow = true
    else if (tok === 'd-none')
      hasDNone = true
    else if (BS_DESKTOP_SHOW_RE.test(tok))
      hasBsDesktopShow = true
  }
  return (hasHidden && !hasTwDesktopShow) || (hasDNone && !hasBsDesktopShow)
}

export function canonicalizeLinkTarget(href: string, pageUrl?: string): string {
  const raw = href.trim()
  if (!raw)
    return ''
  try {
    const base = pageUrl && ABS_HTTP_RE.test(pageUrl) ? pageUrl : 'http://gpu-a11y.invalid/'
    const u = new URL(raw, base)
    if (u.protocol === 'http:' || u.protocol === 'https:') {
      const path = u.pathname.replace(TRAILING_SLASH_RE, '') || '/'
      if ((pageUrl && ABS_HTTP_RE.test(pageUrl)) || ABS_HTTP_RE.test(raw))
        return `${u.origin.toLowerCase()}${path}${u.search}${u.hash}`
      return `${path}${u.search}${u.hash}`
    }
  }
  catch {
    // Non-URL href (for example malformed URI): fall through to trimmed string normalization.
  }
  return raw.replace(TRAILING_SLASH_RE, '') || '/'
}

function collectVisibleText(node: HtmlNode, exclude?: HtmlNode, maxChars = 600, skipNonSpoken = false, skipChildButtons = false): string {
  const parts: string[] = []
  let len = 0
  function visit(cur: HtmlNode): void {
    if (len >= maxChars || cur === exclude)
      return
    if ('hidden' in cur.attrs || cur.attrs['aria-hidden'] === 'true' || cur.tag === 'svg')
      return
    if (skipChildButtons && cur !== node && (cur.tag === 'button' || (cur.attrs.role ?? '').toLowerCase() === 'button'))
      return
    if (skipNonSpoken && (cur.tag === 'kbd' || (cur.attrs.class && (SR_ONLY_CLASS_RE.test(cur.attrs.class) || isDesktopHiddenClass(cur.attrs.class)))))
      return
    for (const child of cur.children) {
      if (len >= maxChars)
        break
      if (typeof child === 'string') {
        const t = normalizeText(child)
        if (t) {
          parts.push(t)
          len += t.length + 1
        }
      }
      else if (child !== exclude) {
        visit(child)
      }
    }
  }
  visit(node)
  return normalizeText(parts.join(' ')).slice(0, maxChars)
}

function hasInteractiveAncestor(node: HtmlNode): boolean {
  let cur = node.parent
  while (cur && cur.tag !== '#root') {
    if (cur.tag === 'a' || cur.tag === 'button' || cur.attrs.role === 'button' || cur.attrs.role === 'link')
      return true
    cur = cur.parent
  }
  return false
}

function findButtonDuplicateScope(node: HtmlNode): HtmlNode | undefined {
  let cur = node.parent
  while (cur && cur.tag !== '#root') {
    const role = (cur.attrs.role ?? '').toLowerCase()
    if (BUTTON_DUP_SCOPE_TAGS.has(cur.tag) || BUTTON_DUP_SCOPE_ROLES.has(role) || 'aria-modal' in cur.attrs)
      return cur
    cur = cur.parent
  }
  return undefined
}

function findContextContainer(node: HtmlNode): HtmlNode | undefined {
  let cur = node.parent
  while (cur && cur.tag !== '#root') {
    if (cur.tag === 'figure' || cur.tag === 'a' || cur.tag === 'button' || cur.tag === 'li' || cur.tag === 'article' || cur.tag === 'div' || cur.tag === 'p' || cur.tag === 'section' || cur.tag === 'dialog' || cur.tag === 'form')
      return cur
    cur = cur.parent
  }
  return node.parent
}

function findAdjacentTextWithWrapperClimb(node: HtmlNode, container: HtmlNode | undefined, role: ElementRole): { container: HtmlNode | undefined, adjacent: string } {
  if (!container)
    return { container: undefined, adjacent: '' }
  if (container.tag === 'figure') {
    const caption = container.children.find(
      (c): c is HtmlNode => typeof c !== 'string' && c.tag === 'figcaption',
    )
    return { container, adjacent: caption ? collectVisibleText(caption) : collectVisibleText(container, node) }
  }
  let cur: HtmlNode | undefined = container
  let adjacent = collectVisibleText(cur, node)
  // Climb past empty styling wrappers around buttons/links (e.g. `<div class="modal"><div class="btn-wrap"><button>Close</button></div></div>`).
  if (!adjacent && (role === 'button' || role === 'link')) {
    for (let depth = 0; depth < 3 && cur?.parent && cur.parent.tag !== '#root' && cur.parent.tag !== 'body' && cur.parent.tag !== 'html' && cur.parent.tag !== 'main'; depth++) {
      cur = cur.parent
      const text = collectVisibleText(cur, node, 601)
      if (text) {
        if (text.length <= 600)
          adjacent = text
        break
      }
    }
  }
  return { container: cur, adjacent }
}

function buildSelector(node: HtmlNode): string {
  if (node.attrs.id)
    return `${node.tag}#${node.attrs.id}`
  if (node.attrs.class) {
    const first = node.attrs.class.trim().split(WS_SPLIT_RE)[0]
    if (first)
      return `${node.tag}.${first}`
  }
  return node.tag
}

function collectChildImgAlts(node: HtmlNode): string[] {
  const alts: string[] = []
  for (const child of node.children) {
    if (typeof child === 'string')
      continue
    if (child.tag === 'img' && child.attrs.alt)
      alts.push(normalizeText(child.attrs.alt))
    else
      alts.push(...collectChildImgAlts(child))
  }
  return alts.filter(Boolean)
}

const ARIA_LABEL_ROLES = new Set([
  'nav',
  'navigation',
  'section',
  'region',
  'aside',
  'complementary',
  'dialog',
  'alertdialog',
  'table',
  'grid',
  'button',
  'link',
  'input',
  'textbox',
  'searchbox',
  'banner',
  'contentinfo',
  'main',
  'search',
])

function resolveAriaLabelRole(node: HtmlNode): string | undefined {
  const explicit = (node.attrs.role ?? '').toLowerCase()
  if (explicit && ARIA_LABEL_ROLES.has(explicit))
    return explicit
  if (node.tag === 'input' && node.attrs.type !== 'hidden')
    return 'input'
  if (node.tag === 'textarea' || node.tag === 'select')
    return 'input'
  if (node.tag === 'a')
    return 'link'
  if (ARIA_LABEL_ROLES.has(node.tag))
    return node.tag
  return undefined
}

function findFirstHeadingText(node: HtmlNode): string {
  for (const child of node.children) {
    if (typeof child === 'string')
      continue
    if (HEADING_TAG_RE.test(child.tag) || child.attrs.role === 'heading')
      return collectVisibleText(child)
    const nested = findFirstHeadingText(child)
    if (nested)
      return nested
  }
  return ''
}

function findNearestLang(node: HtmlNode): string | undefined {
  let cur: HtmlNode | undefined = node
  while (cur && cur.tag !== '#root') {
    if (cur.attrs.lang)
      return cur.attrs.lang.trim()
    cur = cur.parent
  }
  return undefined
}

function findTableHeaders(node: HtmlNode): string | undefined {
  let cell: HtmlNode | undefined
  let row: HtmlNode | undefined
  let table: HtmlNode | undefined
  let cur: HtmlNode | undefined = node
  while (cur && cur.tag !== '#root') {
    if (!cell && (cur.tag === 'td' || cur.tag === 'th'))
      cell = cur
    if (!row && cur.tag === 'tr')
      row = cur
    if (cur.tag === 'table') {
      table = cur
      break
    }
    cur = cur.parent
  }
  if (!cell || !row || !table)
    return undefined

  const rowCells = row.children.filter((c): c is HtmlNode => typeof c !== 'string' && (c.tag === 'td' || c.tag === 'th'))
  const colIdx = rowCells.indexOf(cell)
  const headers: string[] = []

  // Row header (`<th>` in same row)
  for (const c of rowCells) {
    if (c.tag === 'th' && c !== cell) {
      const txt = collectVisibleText(c)
      if (txt)
        headers.push(txt)
    }
  }

  // Column header (`<th>` at same column index in first header row)
  function findFirstHeaderRow(n: HtmlNode): HtmlNode | undefined {
    for (const ch of n.children) {
      if (typeof ch === 'string')
        continue
      if (ch.tag === 'tr') {
        const hasTh = ch.children.some(c => typeof c !== 'string' && c.tag === 'th')
        if (hasTh)
          return ch
      }
      if (ch.tag === 'thead' || ch.tag === 'tbody') {
        const found = findFirstHeaderRow(ch)
        if (found)
          return found
      }
    }
    return undefined
  }
  const headerRow = findFirstHeaderRow(table)
  if (headerRow && headerRow !== row && colIdx >= 0) {
    const headerCells = headerRow.children.filter((c): c is HtmlNode => typeof c !== 'string' && (c.tag === 'th' || c.tag === 'td'))
    const colTh = headerCells[colIdx]
    if (colTh && colTh.tag === 'th') {
      const txt = collectVisibleText(colTh)
      if (txt)
        headers.push(txt)
    }
  }

  return headers.length > 0 ? headers.join(' | ') : undefined
}

function findFieldsetLegend(node: HtmlNode): string | undefined {
  let cur = node.parent
  while (cur && cur.tag !== '#root') {
    if (cur.tag === 'fieldset') {
      const legend = cur.children.find((c): c is HtmlNode => typeof c !== 'string' && c.tag === 'legend')
      if (legend) {
        const txt = collectVisibleText(legend)
        if (txt)
          return txt
      }
    }
    cur = cur.parent
  }
  return undefined
}

function findHeadingSectionBody(node: HtmlNode): string {
  const parent = node.parent
  if (!parent)
    return ''
  const siblings = parent.children.filter((c): c is HtmlNode => typeof c !== 'string')
  const idx = siblings.indexOf(node)
  if (idx === -1)
    return ''
  const parts: string[] = []
  for (let i = idx + 1; i < siblings.length && parts.length < 3; i++) {
    const sib = siblings[i]
    if (HEADING_TAG_RE.test(sib.tag) || sib.attrs.role === 'heading')
      break
    const txt = collectVisibleText(sib)
    if (txt)
      parts.push(txt)
  }
  return normalizeText(parts.join(' ')).slice(0, 260)
}

function findPageTitle(root: HtmlNode): string | undefined {
  const stack: HtmlNode[] = [root]
  while (stack.length > 0) {
    const cur = stack.shift()!
    if (cur.tag === 'svg' || NON_CONTENT_TAGS.has(cur.tag))
      continue
    if (cur.tag === 'title')
      return normalizeText(collectVisibleText(cur))
    for (const child of cur.children) {
      if (typeof child !== 'string')
        stack.push(child)
    }
  }
  return undefined
}

function findPageLang(root: HtmlNode): string | undefined {
  const stack: HtmlNode[] = [root]
  while (stack.length > 0) {
    const cur = stack.shift()!
    if (cur.tag === 'html')
      return cur.attrs.lang ? cur.attrs.lang.trim() : undefined
    for (const child of cur.children) {
      if (typeof child !== 'string')
        stack.push(child)
    }
  }
  return undefined
}

function collectBodyProse(root: HtmlNode, maxChars = 3000): string | undefined {
  let body: HtmlNode | undefined
  const stack: HtmlNode[] = [root]
  while (stack.length > 0) {
    const cur = stack.shift()!
    if (cur.tag === 'body') {
      body = cur
      break
    }
    for (const child of cur.children) {
      if (typeof child !== 'string')
        stack.push(child)
    }
  }
  if (!body)
    return undefined

  const parts: string[] = []
  let len = 0
  function visit(n: HtmlNode): void {
    if (len >= maxChars)
      return
    if ('hidden' in n.attrs || n.attrs['aria-hidden'] === 'true' || PROSE_SKIP_TAGS.has(n.tag))
      return
    for (const child of n.children) {
      if (len >= maxChars)
        break
      if (typeof child === 'string') {
        const t = normalizeText(child)
        if (t) {
          parts.push(t)
          len += t.length + 1
        }
      }
      else {
        visit(child)
      }
    }
  }
  visit(body)
  const text = normalizeText(parts.join(' ')).slice(0, maxChars)
  return text || undefined
}

function findAdjacentInlineError(node: HtmlNode): string | undefined {
  const parent = node.parent
  if (!parent)
    return undefined
  const siblings = parent.children.filter((c): c is HtmlNode => typeof c !== 'string')
  const idx = siblings.indexOf(node)
  if (idx === -1)
    return undefined
  for (let i = idx + 1; i < Math.min(siblings.length, idx + 4); i++) {
    const sib = siblings[i]
    if (isHiddenNode(sib))
      continue
    if (sib.tag === 'input' || sib.tag === 'textarea' || sib.tag === 'select' || sib.tag === 'button')
      break
    const sibRole = (sib.attrs.role ?? '').toLowerCase()
    const hasLive = Boolean(sib.attrs['aria-live']) || sibRole === 'alert'
    const hintText = `${sib.attrs.class ?? ''} ${sib.attrs.id ?? ''}`
    if (hasLive || INLINE_ERROR_HINT_RE.test(hintText)) {
      const txt = collectVisibleText(sib)
      if (txt)
        return txt
    }
  }
  return undefined
}

/** Extract all 4 specialist check targets (`accname`, `aria-label`, `aria-description`, `aria-live`) from an HTML string. */
export function extractAllFromHtml(html: string, options?: { url?: string }): ExtractedAuditBatch {
  const root = parseHtml(html)
  const pageTitle = findPageTitle(root)
  const pageLang = findPageLang(root)
  const bodyProse = collectBodyProse(root)
  const labelsByFor = new Map<string, string>()
  const textById = new Map<string, string>()

  function indexNodes(node: HtmlNode): void {
    if (node.attrs.id) {
      const text = collectVisibleText(node, undefined, 400)
      if (text)
        textById.set(node.attrs.id, text)
    }
    if (node.tag === 'label' && node.attrs.for) {
      const text = collectVisibleText(node, undefined, 400)
      if (text)
        labelsByFor.set(node.attrs.for, text)
    }
    for (const child of node.children) {
      if (typeof child !== 'string')
        indexNodes(child)
    }
  }
  indexNodes(root)

  const accNames: NormalizedAccNameInput[] = []
  const linkPurposeEntries: LinkPurposeEntry<HtmlNode>[] = []
  const ariaLabels: AriaLabelInput[] = []
  const ariaDescriptions: AriaDescriptionInput[] = []
  const ariaLives: AriaLiveInput[] = []

  function walk(node: HtmlNode): void {
    if (node.tag !== '#root' && !isHiddenNode(node)) {
      const roleAttr = (node.attrs.role ?? '').toLowerCase()
      const isDecorative = roleAttr === 'presentation' || roleAttr === 'none'

      if (!isDecorative) {
        const selector = buildSelector(node)
        let role: ElementRole | undefined
        let accName = ''
        let visibleLabel: string | undefined
        let urlHint = ''
        let interactive = false
        let isDownload = false

        if (node.tag === 'img' || (node.tag === 'svg' && roleAttr === 'img')) {
          role = 'img'
          const rawAlt = node.attrs.alt
          const rawName = node.attrs['aria-label'] ?? rawAlt ?? node.attrs.title ?? ''
          accName = normalizeText(rawName)
          // Preserve whitespace-only alt=" " (WCAG 1.1.1 fail_blank_alt), unlike decorative alt="".
          if (!accName && rawAlt !== undefined && rawAlt.length > 0 && !node.attrs['aria-label'])
            accName = ' '
          urlHint = node.attrs.src ?? node.parent?.attrs.href ?? ''
          interactive = hasInteractiveAncestor(node)
          isDownload = Boolean(node.parent && 'download' in node.parent.attrs)
        }
        else if (node.tag === 'a' || node.tag === 'button' || roleAttr === 'link' || roleAttr === 'button') {
          role = (node.tag === 'button' || roleAttr === 'button') ? 'button' : 'link'
          interactive = true
          urlHint = node.attrs.href ?? ''
          isDownload = 'download' in node.attrs
          const visibleText = collectVisibleText(node)
          const visibleSpoken = collectVisibleText(node, undefined, 600, true)
          const ariaLabel = normalizeText(node.attrs['aria-label'] ?? '')
          const childImgAlts = collectChildImgAlts(node)
          // Avoid double-reporting when a button or link wraps only an image with alt text.
          if (ariaLabel) {
            accName = ariaLabel
            if (visibleSpoken)
              visibleLabel = visibleSpoken
          }
          else if (visibleText) {
            accName = visibleText
          }
          else if (childImgAlts.length === 0) {
            accName = normalizeText(node.attrs.title ?? '')
          }
        }
        else if (HEADING_TAG_RE.test(node.tag) || roleAttr === 'heading') {
          role = 'heading'
          accName = normalizeText(node.attrs['aria-label'] ?? collectVisibleText(node))
        }
        else if ((node.tag === 'input' && node.attrs.type !== 'hidden') || node.tag === 'textarea' || node.tag === 'select') {
          role = 'input'
          interactive = true
          urlHint = [node.attrs.name, node.attrs.id, node.attrs.autocomplete].filter(Boolean).join(' ')
          const labelFor = node.attrs.id ? labelsByFor.get(node.attrs.id) : undefined
          const wrappingLabel = node.parent?.tag === 'label' ? collectVisibleText(node.parent, node) : undefined
          const buttonVal = (node.attrs.type === 'submit' || node.attrs.type === 'button') ? node.attrs.value : undefined
          const visibleLbl = normalizeText(labelFor ?? wrappingLabel ?? buttonVal ?? '')
          const ariaLabel = normalizeText(node.attrs['aria-label'] ?? '')
          if (ariaLabel) {
            accName = ariaLabel
            if (visibleLbl)
              visibleLabel = visibleLbl
          }
          else {
            accName = normalizeText(visibleLbl || node.attrs.placeholder || node.attrs.title || '')
          }
        }

        if (role && accName) {
          let container = findContextContainer(node)
          let adjacent = ''
          if (role === 'heading') {
            adjacent = findHeadingSectionBody(node)
          }
          if (!adjacent && container) {
            const resolved = findAdjacentTextWithWrapperClimb(node, container, role)
            container = resolved.container
            adjacent = resolved.adjacent
          }

          const fieldsetLegend = role === 'input' ? findFieldsetLegend(node) : undefined
          const rawEnclosing = container && adjacent ? collectVisibleText(container) : undefined
          const enclosingText = fieldsetLegend
            ? (rawEnclosing ? `${fieldsetLegend} ${rawEnclosing}` : fieldsetLegend)
            : rawEnclosing

          const isDisclosure = role === 'button' && ('aria-expanded' in node.attrs || 'aria-haspopup' in node.attrs)
          const item: NormalizedAccNameInput = {
            role,
            accName,
            selector,
            line: node.line,
            context: {
              adjacentVisibleTextNoSelf: adjacent,
              urlHint,
              interactive,
              duplicateCount: 1,
              visibleLabel,
              isDownload,
              tableHeaders: findTableHeaders(node),
              fieldsetLegend,
              enclosingText,
              lang: findNearestLang(node),
              isDisclosure: isDisclosure || undefined,
            },
          }
          accNames.push(item)
          if (role === 'link' || role === 'heading' || role === 'button')
            linkPurposeEntries.push({ node, input: item })
        }

        // Head 1 (`aria-label`): explicit aria-label on landmarks, dialogs, tables, inputs, buttons, links.
        const rawAriaLabel = normalizeText(node.attrs['aria-label'] ?? '')
        if (rawAriaLabel) {
          const labelRole = resolveAriaLabelRole(node)
          if (labelRole) {
            const placeholderOrHeading = labelRole === 'input' || labelRole === 'textbox' || labelRole === 'searchbox'
              ? normalizeText(node.attrs.placeholder ?? '')
              : findFirstHeadingText(node)
            ariaLabels.push({
              role: labelRole,
              ariaLabel: rawAriaLabel,
              placeholderOrHeading: placeholderOrHeading || undefined,
              selector,
              line: node.line,
            })
          }
        }

        // Head 2 (`aria-description`): aria-describedby / aria-errormessage on form controls (or explicit error/invalid controls),
        // plus WCAG 3.3.1/3.3.3 adjacent inline error text on `[aria-invalid="true"]` form controls.
        const hasErrorAttr = Boolean(node.attrs['aria-errormessage']) || (node.attrs['aria-invalid'] ?? '').toLowerCase() === 'true'
        const isFormDescTarget = role === 'input' || hasErrorAttr
        const descIdsRaw = isFormDescTarget
          ? [node.attrs['aria-describedby'] ?? '', node.attrs['aria-errormessage'] ?? ''].join(' ').trim()
          : ''
        let emittedDescription = false
        if (descIdsRaw) {
          const resolvedDesc = normalizeText(
            descIdsRaw
              .split(WS_SPLIT_RE)
              .map(id => textById.get(id) ?? '')
              .filter(Boolean)
              .join(' '),
          )
          const fieldLabel = accName || normalizeText(node.attrs['aria-label'] ?? node.attrs.placeholder ?? '')
          if (resolvedDesc && fieldLabel) {
            ariaDescriptions.push({
              description: resolvedDesc,
              fieldLabel,
              selector,
              line: node.line,
            })
            emittedDescription = true
          }
        }
        if (!emittedDescription && role === 'input' && (node.attrs['aria-invalid'] ?? '').toLowerCase() === 'true') {
          const fieldLabel = accName || normalizeText(node.attrs['aria-label'] ?? node.attrs.placeholder ?? '')
          const inlineErr = findAdjacentInlineError(node)
          if (inlineErr && fieldLabel && inlineErr.toLowerCase() !== fieldLabel.toLowerCase()) {
            ariaDescriptions.push({
              description: inlineErr,
              fieldLabel,
              selector,
              line: node.line,
            })
          }
        }

        // Head 3 (`aria-live`): explicit aria-live, role="alert", or role="status" on live containers (skip static interactive controls and child dismiss buttons).
        const liveAttr = (node.attrs['aria-live'] ?? '').toLowerCase()
        const isLiveRole = roleAttr === 'alert' || roleAttr === 'status'
        if ((liveAttr === 'polite' || liveAttr === 'assertive' || isLiveRole) && !LIVE_INTERACTIVE_TAGS.has(node.tag)) {
          const text = collectVisibleText(node, undefined, 600, false, true)
          if (text) {
            const politeness: 'polite' | 'assertive' = liveAttr === 'assertive' || (liveAttr !== 'polite' && roleAttr === 'alert')
              ? 'assertive'
              : 'polite'
            ariaLives.push({
              text,
              politeness,
              role: roleAttr || (politeness === 'assertive' ? 'alert' : 'status'),
              selector,
              line: node.line,
            })
          }
        }
      }
    }

    for (const child of node.children) {
      if (typeof child !== 'string')
        walk(child)
    }
  }

  walk(root)

  // Compute duplicateCount across distinct targets for interactive links, scoped buttons, and ungrouped form inputs.
  const targetSets = new Map<string, Set<string>>()
  const buttonScopeIds = new Map<HtmlNode, number>()
  const buttonNodeByInput = new Map<NormalizedAccNameInput, HtmlNode>()
  let nextButtonScopeId = 1

  for (const { node, input } of linkPurposeEntries) {
    if (input.role === 'button')
      buttonNodeByInput.set(input, node)
  }

  const getButtonScopeKey = (item: NormalizedAccNameInput): string => {
    const node = buttonNodeByInput.get(item)
    const scope = node ? findButtonDuplicateScope(node) : undefined
    if (!scope)
      return 'root'
    let id = buttonScopeIds.get(scope)
    if (!id) {
      id = nextButtonScopeId++
      buttonScopeIds.set(scope, id)
    }
    return `scope:${id}`
  }

  for (const item of accNames) {
    if (item.role === 'link' || item.role === 'button' || (item.role === 'input' && !item.context.fieldsetLegend && !item.context.tableHeaders)) {
      const scopePart = item.role === 'button' ? `:${getButtonScopeKey(item)}` : ''
      const key = `${item.role}${scopePart}:${normalizeText(item.accName).toLowerCase()}`
      let targets = targetSets.get(key)
      if (!targets) {
        targets = new Set<string>()
        targetSets.set(key, targets)
      }
      const targetKey = item.role === 'link' && item.context.urlHint
        ? canonicalizeLinkTarget(item.context.urlHint, options?.url)
        : (item.context.urlHint || `${item.selector ?? 'el'}@${item.line ?? 0}`)
      targets.add(targetKey)
    }
  }

  for (const item of accNames) {
    if (item.role === 'link' || item.role === 'button' || (item.role === 'input' && !item.context.fieldsetLegend && !item.context.tableHeaders)) {
      const scopePart = item.role === 'button' ? `:${getButtonScopeKey(item)}` : ''
      const key = `${item.role}${scopePart}:${normalizeText(item.accName).toLowerCase()}`
      item.context.duplicateCount = targetSets.get(key)?.size ?? 1
    }
  }

  attachLinkPurposeContext(linkPurposeEntries, {
    parent: node => node.parent,
    scope: node => linkPurposeScope(node.attrs.role || node.tag, node.attrs.style, 'inert' in node.attrs),
    passage: {
      kind: node => elementPassageKind(node.tag, (node.attrs.role ?? '').toLowerCase(), node.attrs['aria-hidden'] === 'true'
      || 'hidden' in node.attrs || linkPurposeScope(node.tag, node.attrs.style, 'inert' in node.attrs) === 'root'),
      content: node => node.children,
    },
  })
  return { accNames, ariaLabels, ariaDescriptions, ariaLives, pageTitle, pageLang, bodyProse }
}

/** Extract accessible-name inputs and surrounding DOM context from an HTML string. */
export function extractFromHtml(html: string): NormalizedAccNameInput[] {
  return extractAllFromHtml(html).accNames
}
