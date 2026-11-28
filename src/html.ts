import type {
  AriaDescriptionInput,
  AriaLabelInput,
  AriaLiveInput,
  ElementRole,
  ExtractedAuditBatch,
  NormalizedAccNameInput,
} from './types.ts'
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
const TAG_OR_TEXT_RE = /<!--[\s\S]*?-->|<\/?([a-z][a-z0-9:-]*)((?:\s+[^\s=/>]+(?:\s*=\s*(?:"[^"]*"|'[^']*'|[^\s"'=<>`]+))?)*)\s*(\/?)>|([^<]+)/gi
const ENTITY_RE = /&(?:amp|lt|gt|quot|#39|apos|nbsp);/gi
const NON_CONTENT_BLOCK_RE = /<(script|style|noscript|template)\b[^>]*>[\s\S]*?<\/\1>/gi
const NON_NEWLINE_RE = /[^\n]/g
const WS_SPLIT_RE = /\s+/
const HEADING_TAG_RE = /^h[1-6]$/
const PROSE_SKIP_TAGS = new Set(['script', 'style', 'noscript', 'template', 'code', 'pre', 'svg', 'kbd', 'samp'])
const INLINE_ERROR_HINT_RE = /(?:^|[-_\s])(?:error|invalid|err[-_]?msg|field[-_]?error|form[-_]?error|validation[-_]?error|helper[-_]?error)(?:$|[-_\s])/i

const HTML_ENTITIES: Record<string, string> = {
  '&amp;': '&',
  '&lt;': '<',
  '&gt;': '>',
  '&quot;': '"',
  '&#39;': '\'',
  '&apos;': '\'',
  '&nbsp;': ' ',
}

function decodeEntities(text: string): string {
  return text.replace(ENTITY_RE, m => HTML_ENTITIES[m.toLowerCase()] ?? m)
}

function stripNonContentBlocks(html: string): string {
  return html.replace(NON_CONTENT_BLOCK_RE, match =>
    match.replace(NON_NEWLINE_RE, ' '))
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

function parseHtml(html: string): HtmlNode {
  const cleaned = stripNonContentBlocks(html)
  const root: HtmlNode = { tag: '#root', attrs: {}, children: [], line: 1 }
  const stack: HtmlNode[] = [root]
  let line = 1

  TAG_OR_TEXT_RE.lastIndex = 0
  for (let match = TAG_OR_TEXT_RE.exec(cleaned); match !== null; match = TAG_OR_TEXT_RE.exec(cleaned)) {
    const token = match[0]
    const tokenLine = line
    for (let i = 0; i < token.length; i++) {
      if (token.charCodeAt(i) === 10)
        line++
    }

    if (token.startsWith('<!--'))
      continue

    const text = match[4]
    if (text !== undefined) {
      stack.at(-1)!.children.push(decodeEntities(text))
      continue
    }

    const tag = (match[1] ?? '').toLowerCase()
    if (!tag)
      continue

    const isClosing = token.startsWith('</')
    if (isClosing) {
      for (let i = stack.length - 1; i > 0; i--) {
        if (stack[i].tag === tag) {
          stack.length = i
          break
        }
      }
      continue
    }

    const attrs = parseAttributes(match[2] ?? '')
    const selfClosing = match[3] === '/' || VOID_TAGS.has(tag)
    const parent = stack.at(-1)!
    const node: HtmlNode = { tag, attrs, children: [], parent, line: tokenLine }
    parent.children.push(node)
    if (!selfClosing)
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

function collectVisibleText(node: HtmlNode, exclude?: HtmlNode): string {
  if (node === exclude)
    return ''
  if ('hidden' in node.attrs || node.attrs['aria-hidden'] === 'true')
    return ''
  const parts: string[] = []
  for (const child of node.children) {
    if (typeof child === 'string') {
      const t = normalizeText(child)
      if (t)
        parts.push(t)
    }
    else if (child !== exclude) {
      const t = collectVisibleText(child, exclude)
      if (t)
        parts.push(t)
    }
  }
  return normalizeText(parts.join(' '))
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

function findContextContainer(node: HtmlNode): HtmlNode | undefined {
  let cur = node.parent
  while (cur && cur.tag !== '#root') {
    if (cur.tag === 'figure' || cur.tag === 'a' || cur.tag === 'button' || cur.tag === 'li' || cur.tag === 'article' || cur.tag === 'div' || cur.tag === 'p' || cur.tag === 'section')
      return cur
    cur = cur.parent
  }
  return node.parent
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
export function extractAllFromHtml(html: string): ExtractedAuditBatch {
  const root = parseHtml(html)
  const pageTitle = findPageTitle(root)
  const pageLang = findPageLang(root)
  const bodyProse = collectBodyProse(root)
  const labelsByFor = new Map<string, string>()
  const textById = new Map<string, string>()

  function indexNodes(node: HtmlNode): void {
    if (node.attrs.id) {
      const text = collectVisibleText(node)
      if (text)
        textById.set(node.attrs.id, text)
    }
    if (node.tag === 'label' && node.attrs.for) {
      const text = collectVisibleText(node)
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
          const ariaLabel = normalizeText(node.attrs['aria-label'] ?? '')
          const childImgAlts = collectChildImgAlts(node)
          // Avoid double-reporting when a button or link wraps only an image with alt text.
          if (ariaLabel) {
            accName = ariaLabel
            if (visibleText)
              visibleLabel = visibleText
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
          const container = findContextContainer(node)
          let adjacent = ''
          if (role === 'heading') {
            adjacent = findHeadingSectionBody(node)
          }
          if (!adjacent && container) {
            if (container.tag === 'figure') {
              const caption = container.children.find(
                (c): c is HtmlNode => typeof c !== 'string' && c.tag === 'figcaption',
              )
              adjacent = caption ? collectVisibleText(caption) : collectVisibleText(container, node)
            }
            else {
              adjacent = collectVisibleText(container, node)
            }
          }

          const fieldsetLegend = role === 'input' ? findFieldsetLegend(node) : undefined
          const rawEnclosing = container ? collectVisibleText(container) : undefined
          const enclosingText = fieldsetLegend
            ? (rawEnclosing ? `${fieldsetLegend} ${rawEnclosing}` : fieldsetLegend)
            : rawEnclosing

          accNames.push({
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
            },
          })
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

        // Head 2 (`aria-description`): aria-describedby / aria-errormessage resolved against id targets,
        // plus WCAG 3.3.1/3.3.3 adjacent inline error text on `[aria-invalid="true"]` form controls.
        const descIdsRaw = [node.attrs['aria-describedby'] ?? '', node.attrs['aria-errormessage'] ?? ''].join(' ').trim()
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

        // Head 3 (`aria-live`): explicit aria-live, role="alert", or role="status" with visible text.
        const liveAttr = (node.attrs['aria-live'] ?? '').toLowerCase()
        const isLiveRole = roleAttr === 'alert' || roleAttr === 'status'
        if (liveAttr === 'polite' || liveAttr === 'assertive' || isLiveRole) {
          const text = collectVisibleText(node)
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

  // Compute duplicateCount across distinct targets for interactive links, buttons, and ungrouped form inputs.
  const targetSets = new Map<string, Set<string>>()
  for (const item of accNames) {
    if (item.role === 'link' || item.role === 'button' || (item.role === 'input' && !item.context.fieldsetLegend && !item.context.tableHeaders)) {
      const key = `${item.role}:${normalizeText(item.accName).toLowerCase()}`
      let targets = targetSets.get(key)
      if (!targets) {
        targets = new Set<string>()
        targetSets.set(key, targets)
      }
      targets.add(item.context.urlHint || `${item.selector ?? 'el'}@${item.line ?? 0}`)
    }
  }

  for (const item of accNames) {
    if (item.role === 'link' || item.role === 'button' || (item.role === 'input' && !item.context.fieldsetLegend && !item.context.tableHeaders)) {
      const key = `${item.role}:${normalizeText(item.accName).toLowerCase()}`
      item.context.duplicateCount = targetSets.get(key)?.size ?? 1
    }
  }

  return { accNames, ariaLabels, ariaDescriptions, ariaLives, pageTitle, pageLang, bodyProse }
}

/** Extract accessible-name inputs and surrounding DOM context from an HTML string. */
export function extractFromHtml(html: string): NormalizedAccNameInput[] {
  return extractAllFromHtml(html).accNames
}
