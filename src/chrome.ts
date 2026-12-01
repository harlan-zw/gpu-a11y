import type { LinkPassageKind } from './link-passage.ts'
import type { LinkPurposeEntry } from './link-purpose.ts'
import type {
  AriaDescriptionInput,
  AriaLabelInput,
  AriaLiveInput,
  AuditOptions,
  ElementRole,
  ExtractedAuditBatch,
  NormalizedAccNameInput,
  PageAuditReport,
} from './types.ts'
import { auditExtractedBatch } from './auditor.ts'
import { attachLinkPurposeContext, linkPurposeScope } from './link-purpose.ts'
import { loadDefaultModelSync } from './node-loader.ts'
import { isLinkPurposeCandidate, normalizeText } from './rules.ts'

export interface CdpSessionLike {
  send: (method: string, params?: Record<string, unknown>) => Promise<any>
  detach?: () => Promise<void>
}

export interface PlaywrightPageLike {
  context: () => {
    newCDPSession: (page: any) => Promise<CdpSessionLike>
  }
  evaluate?: <T>(fn: (...args: any[]) => T, ...args: any[]) => Promise<T>
}

interface CdpAxValueSource {
  type?: string
  attribute?: string
  value?: { value?: unknown }
  attributeValue?: { value?: unknown }
  superseded?: boolean
}

interface CdpAxProperty {
  name: string
  value?: { value?: unknown }
}

export interface CdpAxNode {
  nodeId: string
  ignored?: boolean
  ignoredReasons?: CdpAxProperty[]
  role?: { value?: string }
  name?: { value?: string, sources?: CdpAxValueSource[] }
  description?: { value?: string, sources?: CdpAxValueSource[] }
  properties?: CdpAxProperty[]
  parentId?: string
  childIds?: string[]
  backendDOMNodeId?: number
}

interface DomAttrEnrichment {
  tag?: string
  href?: string
  src?: string
  name?: string
  id?: string
  autocomplete?: string
  placeholder?: string
  isDownload?: boolean
  hasAriaDescAttr?: boolean
  lang?: string
  selector?: string
}

const AX_ROLE_MAP: Record<string, ElementRole> = {
  image: 'img',
  img: 'img',
  graphicsdocument: 'img',
  link: 'link',
  button: 'button',
  heading: 'heading',
  textbox: 'input',
  searchbox: 'input',
  combobox: 'input',
  spinbutton: 'input',
  listbox: 'input',
}

const AX_ARIA_LABEL_ROLES: Record<string, string> = {
  navigation: 'nav',
  region: 'region',
  complementary: 'aside',
  dialog: 'dialog',
  alertdialog: 'alertdialog',
  table: 'table',
  grid: 'table',
  button: 'button',
  link: 'link',
  textbox: 'input',
  searchbox: 'input',
  combobox: 'input',
  banner: 'banner',
  contentinfo: 'contentinfo',
  main: 'main',
  search: 'search',
}

const AX_CONTAINER_ROLES = new Set([
  'paragraph',
  'listitem',
  'article',
  'region',
  'figure',
  'cell',
  'gridcell',
  'row',
  'group',
  'dialog',
  'alertdialog',
  'section',
  'generic',
])

function getAxProp(node: CdpAxNode, name: string): string | undefined {
  const prop = node.properties?.find(p => p.name === name)
  if (prop?.value?.value === undefined || prop.value.value === null)
    return undefined
  return String(prop.value.value)
}

function getAriaLabelSource(node: CdpAxNode): string | undefined {
  const sources = node.name?.sources
  if (!sources)
    return undefined
  for (const src of sources) {
    if (src.attribute === 'aria-label' && !src.superseded) {
      const val = src.attributeValue?.value ?? src.value?.value
      if (typeof val === 'string' && normalizeText(val))
        return normalizeText(val)
    }
  }
  return undefined
}

function getVisibleTextFromSources(node: CdpAxNode): string | undefined {
  const sources = node.name?.sources
  if (!sources)
    return undefined
  for (const src of sources) {
    if (src.type === 'contents') {
      const val = src.value?.value
      if (typeof val === 'string' && normalizeText(val))
        return normalizeText(val)
    }
  }
  return undefined
}

function collectAxText(nodeId: string, byId: Map<string, CdpAxNode>, excludeId?: string, depth = 0): string {
  if (depth > 8 || nodeId === excludeId)
    return ''
  const node = byId.get(nodeId)
  if (!node)
    return ''
  const role = (node.role?.value ?? '').toLowerCase()
  if (role === 'statictext' || role === 'inlinetextbox')
    return normalizeText(String(node.name?.value ?? ''))
  const parts: string[] = []
  for (const cid of node.childIds ?? []) {
    if (cid === excludeId)
      continue
    const t = collectAxText(cid, byId, excludeId, depth + 1)
    if (t)
      parts.push(t)
  }
  return normalizeText(parts.join(' '))
}

function findAxTableHeaders(node: CdpAxNode, byId: Map<string, CdpAxNode>): string | undefined {
  let cell: CdpAxNode | undefined
  let row: CdpAxNode | undefined
  let table: CdpAxNode | undefined
  let cur: CdpAxNode | undefined = node
  while (cur) {
    const role = (cur.role?.value ?? '').toLowerCase()
    if (!cell && (role === 'cell' || role === 'gridcell' || role === 'columnheader' || role === 'rowheader'))
      cell = cur
    if (!row && role === 'row')
      row = cur
    if (role === 'table' || role === 'grid' || role === 'treegrid') {
      table = cur
      break
    }
    cur = cur.parentId ? byId.get(cur.parentId) : undefined
  }
  if (!cell || !row || !table)
    return undefined

  const headers: string[] = []
  const rowChildren = (row.childIds ?? []).map(id => byId.get(id)).filter((n): n is CdpAxNode => Boolean(n))
  const colIdx = rowChildren.indexOf(cell)

  // Row headers in the same row
  for (const sibling of rowChildren) {
    const r = (sibling.role?.value ?? '').toLowerCase()
    if (r === 'rowheader' && sibling.nodeId !== cell.nodeId) {
      const txt = normalizeText(sibling.name?.value ?? collectAxText(sibling.nodeId, byId))
      if (txt)
        headers.push(txt)
    }
  }

  // Column header in the table's header row
  const stack = [...(table.childIds ?? [])]
  while (stack.length > 0) {
    const id = stack.shift()!
    const n = byId.get(id)
    if (!n)
      continue
    const r = (n.role?.value ?? '').toLowerCase()
    if (r === 'row' && n.nodeId !== row.nodeId) {
      const cells = (n.childIds ?? []).map(cid => byId.get(cid)).filter((c): c is CdpAxNode => Boolean(c))
      const colCell = colIdx >= 0 ? cells[colIdx] : undefined
      if (colCell && (colCell.role?.value ?? '').toLowerCase() === 'columnheader') {
        const txt = normalizeText(colCell.name?.value ?? collectAxText(colCell.nodeId, byId))
        if (txt)
          headers.push(txt)
        break
      }
    }
    else if (r === 'rowgroup' || r === 'generic') {
      stack.push(...(n.childIds ?? []))
    }
  }

  return headers.length > 0 ? headers.join(' | ') : undefined
}

function findAxGroupLegend(node: CdpAxNode, byId: Map<string, CdpAxNode>): string | undefined {
  let cur = node.parentId ? byId.get(node.parentId) : undefined
  while (cur) {
    const role = (cur.role?.value ?? '').toLowerCase()
    if (role === 'group' || role === 'radiogroup') {
      const name = normalizeText(String(cur.name?.value ?? ''))
      if (name)
        return name
    }
    cur = cur.parentId ? byId.get(cur.parentId) : undefined
  }
  return undefined
}

function findAxHeadingSectionBody(node: CdpAxNode, byId: Map<string, CdpAxNode>): string {
  const parent = node.parentId ? byId.get(node.parentId) : undefined
  if (!parent || !parent.childIds)
    return ''
  const idx = parent.childIds.indexOf(node.nodeId)
  if (idx === -1)
    return ''
  const parts: string[] = []
  for (let i = idx + 1; i < parent.childIds.length && parts.length < 3; i++) {
    const sib = byId.get(parent.childIds[i])
    if (!sib || sib.ignored)
      continue
    const r = (sib.role?.value ?? '').toLowerCase()
    if (r === 'heading')
      break
    const txt = collectAxText(sib.nodeId, byId)
    if (txt)
      parts.push(txt)
  }
  return normalizeText(parts.join(' ')).slice(0, 260)
}

function findAxContextContainer(node: CdpAxNode, byId: Map<string, CdpAxNode>): CdpAxNode | undefined {
  let cur = node.parentId ? byId.get(node.parentId) : undefined
  while (cur) {
    const role = (cur.role?.value ?? '').toLowerCase()
    if (AX_CONTAINER_ROLES.has(role))
      return cur
    cur = cur.parentId ? byId.get(cur.parentId) : undefined
  }
  return undefined
}

function hasAxInteractiveAncestor(node: CdpAxNode, byId: Map<string, CdpAxNode>): boolean {
  let cur = node.parentId ? byId.get(node.parentId) : undefined
  while (cur) {
    const role = (cur.role?.value ?? '').toLowerCase()
    if (role === 'link' || role === 'button')
      return true
    cur = cur.parentId ? byId.get(cur.parentId) : undefined
  }
  return false
}

function findFirstAxHeading(node: CdpAxNode, byId: Map<string, CdpAxNode>, depth = 0): string {
  if (depth > 5)
    return ''
  for (const cid of node.childIds ?? []) {
    const child = byId.get(cid)
    if (!child)
      continue
    if ((child.role?.value ?? '').toLowerCase() === 'heading') {
      const name = normalizeText(child.name?.value ?? collectAxText(child.nodeId, byId))
      if (name)
        return name
    }
    const nested = findFirstAxHeading(child, byId, depth + 1)
    if (nested)
      return nested
  }
  return ''
}

const WS_SPLIT_RE = /\s+/

async function fetchDomAttrsViaCdp(
  cdp: CdpSessionLike,
  backendNodeIds: readonly number[],
): Promise<Map<number, DomAttrEnrichment>> {
  const map = new Map<number, DomAttrEnrichment>()
  // Batch resolve DOM node attributes cleanly via CDP DOM.describeNode (no arbitrary page script required).
  const results = await Promise.all(
    backendNodeIds.map(async (backendNodeId) => {
      try {
        const res = await cdp.send('DOM.describeNode', { backendNodeId, depth: 0 })
        const node = res?.node
        if (!node)
          return undefined
        const rawAttrs: string[] = Array.isArray(node.attributes) ? node.attributes : []
        const attrs: Record<string, string> = {}
        for (let i = 0; i + 1 < rawAttrs.length; i += 2)
          attrs[rawAttrs[i].toLowerCase()] = rawAttrs[i + 1]
        const tag = String(node.localName || node.nodeName || '').toLowerCase()
        const selector = attrs.id
          ? `${tag}#${attrs.id}`
          : attrs.class
            ? `${tag}.${attrs.class.trim().split(WS_SPLIT_RE)[0]}`
            : tag
        return [
          backendNodeId,
          {
            tag,
            href: attrs.href,
            src: attrs.src,
            name: attrs.name,
            id: attrs.id,
            autocomplete: attrs.autocomplete,
            placeholder: attrs.placeholder,
            isDownload: 'download' in attrs,
            hasAriaDescAttr: Boolean(attrs['aria-describedby'] || attrs['aria-description'] || attrs['aria-errormessage']),
            lang: attrs.lang,
            selector,
          } satisfies DomAttrEnrichment,
        ] as const
      }
      catch {
        // Ignorable: detached or virtual AX nodes (such as pseudo-elements) have no live DOM node.
        return undefined
      }
    }),
  )
  for (const pair of results) {
    if (pair)
      map.set(pair[0], pair[1])
  }
  return map
}

function hasExplicitAriaDescriptionSource(node: CdpAxNode): boolean {
  const sources = node.description?.sources
  if (!sources || sources.length === 0)
    return false
  return sources.some(s =>
    !s.superseded
    && (s.attribute === 'aria-describedby'
      || s.attribute === 'aria-errormessage'
      || s.attribute === 'aria-description'
      || s.type === 'relatedElement'),
  )
}

function hasAriaDescriptionSource(node: CdpAxNode): boolean {
  const sources = node.description?.sources
  if (!sources || sources.length === 0)
    return true
  return hasExplicitAriaDescriptionSource(node)
}

const AX_LIVE_INTERACTIVE_ROLES = new Set(['button', 'link', 'textbox', 'searchbox', 'combobox', 'menuitem', 'tab'])
const AX_BUTTON_DUP_SCOPE_ROLES = new Set(['dialog', 'alertdialog', 'form', 'banner', 'contentinfo', 'navigation'])

function findAxButtonDuplicateScope(node: CdpAxNode, byId: ReadonlyMap<string, CdpAxNode>): string {
  let curId = node.parentId
  while (curId) {
    const cur = byId.get(curId)
    if (!cur)
      break
    const role = (cur.role?.value ?? '').toLowerCase()
    if (AX_BUTTON_DUP_SCOPE_ROLES.has(role))
      return cur.nodeId
    curId = cur.parentId
  }
  return 'root'
}

const AX_HIDDEN_REASONS = new Set(['ariaHiddenElement', 'ariaHiddenSubtree', 'inertElement', 'inertSubtree', 'notRendered', 'notVisible'])
const AX_PASSAGE_CONTROLS = new Set(['link', 'button', 'togglebutton', 'popupbutton', 'textbox', 'searchbox', 'checkbox', 'radio', 'combobox', 'spinbutton', 'switch', 'tab'])
// Chrome can expose a standalone block as generic, so only cross known inline roles.
const AX_PASSAGE_INLINE = new Set(['none', 'statictext', 'inlinetextbox', 'text', 'strong', 'emphasis', 'mark', 'code', 'superscript', 'subscript', 'time'])

function axPassageKind(node: CdpAxNode): LinkPassageKind {
  if (node.ignoredReasons?.some(reason => AX_HIDDEN_REASONS.has(reason.name)))
    return 'hidden'
  const role = (node.role?.value ?? '').toLowerCase()
  if (role === 'paragraph')
    return 'paragraph'
  if (role === 'listitem')
    return 'list-item'
  if (AX_PASSAGE_CONTROLS.has(role))
    return 'control'
  return AX_PASSAGE_INLINE.has(role) ? 'inline' : 'boundary'
}

function inAxTreeOrder(entries: readonly LinkPurposeEntry<CdpAxNode>[], byId: ReadonlyMap<string, CdpAxNode>): LinkPurposeEntry<CdpAxNode>[] {
  const byNode = new Map(entries.map(entry => [entry.node.nodeId, entry]))
  const ordered: LinkPurposeEntry<CdpAxNode>[] = []
  const visited = new Set<string>()
  for (const node of byId.values()) {
    if (node.parentId && byId.has(node.parentId))
      continue
    const pending = [node.nodeId]
    while (pending.length) {
      const id = pending.pop()!
      if (visited.has(id))
        continue
      visited.add(id)
      const entry = byNode.get(id)
      if (entry)
        ordered.push(entry)
      const children = byId.get(id)?.childIds ?? []
      for (let index = children.length - 1; index >= 0; index--)
        pending.push(children[index]!)
    }
  }
  // Partial CDP trees can omit childIds for nodes that still have a parentId.
  return ordered.concat(entries.filter(entry => !visited.has(entry.node.nodeId)))
}

const TRAILING_SLASH_RE = /\/+$/

function canonicalizeTargetUrl(rawUrl: string, pageUrl?: string): string {
  const trimmed = rawUrl.trim()
  if (!trimmed)
    return ''
  try {
    const u = pageUrl ? new URL(trimmed, pageUrl) : new URL(trimmed)
    return `${u.origin}${u.pathname.replace(TRAILING_SLASH_RE, '') || '/'}${u.search}`
  }
  catch {
    return trimmed.replace(TRAILING_SLASH_RE, '')
  }
}

/**
 * Pure parser: convert a raw Chrome CDP `Accessibility.getFullAXTree` node list (plus optional DOM attribute map)
 * into a structured `ExtractedAuditBatch` across all 4 specialist checks.
 */
export function extractFromAxTreeNodes(
  nodes: readonly CdpAxNode[],
  domAttrs: ReadonlyMap<number, DomAttrEnrichment> = new Map(),
  pageUrl?: string,
): ExtractedAuditBatch {
  const byId = new Map<string, CdpAxNode>()
  for (const n of nodes)
    byId.set(n.nodeId, n)

  const rootDoc = nodes.find(n => (n.role?.value ?? '').toLowerCase() === 'rootwebarea')
  const pageLang = rootDoc?.backendDOMNodeId ? domAttrs.get(rootDoc.backendDOMNodeId)?.lang : undefined
  const pageTitle = rootDoc?.name?.value ? normalizeText(String(rootDoc.name.value)) : undefined

  const proseParts: string[] = []
  let proseLen = 0
  for (const n of nodes) {
    if (proseLen >= 3000)
      break
    if (n.ignored)
      continue
    if ((n.role?.value ?? '').toLowerCase() === 'statictext') {
      const t = normalizeText(String(n.name?.value ?? ''))
      if (t) {
        proseParts.push(t)
        proseLen += t.length + 1
      }
    }
  }
  const bodyProse = proseParts.length > 0 ? normalizeText(proseParts.join(' ')).slice(0, 3000) : undefined

  const accNames: NormalizedAccNameInput[] = []
  const linkPurposeEntries: LinkPurposeEntry<CdpAxNode>[] = []
  const ariaLabels: AriaLabelInput[] = []
  const ariaDescriptions: AriaDescriptionInput[] = []
  const ariaLives: AriaLiveInput[] = []

  for (const node of nodes) {
    if (node.ignored)
      continue
    const rawRole = (node.role?.value ?? '').toLowerCase()
    if (!rawRole || rawRole === 'rootwebarea' || rawRole === 'statictext' || rawRole === 'inlinetextbox')
      continue

    const attrs = node.backendDOMNodeId !== undefined ? domAttrs.get(node.backendDOMNodeId) : undefined
    const selector = attrs?.selector ?? rawRole
    const accName = normalizeText(String(node.name?.value ?? ''))
    const mappedRole = AX_ROLE_MAP[rawRole]

    // 1. Head 0 (`accname`)
    if (mappedRole && accName) {
      const container = findAxContextContainer(node, byId)
      const headingBody = mappedRole === 'heading' ? findAxHeadingSectionBody(node, byId) : ''
      const adjacent = headingBody || (container ? collectAxText(container.nodeId, byId, node.nodeId) : '')
      const fieldsetLegend = mappedRole === 'input' ? findAxGroupLegend(node, byId) : undefined
      const rawEnclosing = container && adjacent ? collectAxText(container.nodeId, byId) : undefined
      const enclosingText = fieldsetLegend
        ? (rawEnclosing ? `${fieldsetLegend} ${rawEnclosing}` : fieldsetLegend)
        : rawEnclosing
      const interactive = mappedRole === 'link' || mappedRole === 'button' || mappedRole === 'input' || hasAxInteractiveAncestor(node, byId)
      const explicitAriaLabel = getAriaLabelSource(node)
      const hasResolvedChildren = Boolean(node.childIds?.some(cid => byId.has(cid)))
      const visibleLabel = explicitAriaLabel
        ? (hasResolvedChildren ? (collectAxText(node.nodeId, byId) || undefined) : getVisibleTextFromSources(node))
        : undefined

      const urlHint = mappedRole === 'input'
        ? [attrs?.name, attrs?.id, attrs?.autocomplete].filter(Boolean).join(' ')
        : (attrs?.href ?? attrs?.src ?? '')

      const item: NormalizedAccNameInput = {
        role: mappedRole,
        accName,
        selector,
        context: {
          adjacentVisibleTextNoSelf: adjacent,
          urlHint,
          interactive,
          duplicateCount: 1,
          visibleLabel,
          isDownload: Boolean(attrs?.isDownload),
          tableHeaders: findAxTableHeaders(node, byId),
          fieldsetLegend,
          enclosingText: enclosingText || undefined,
          lang: attrs?.lang ?? pageLang,
        },
      }
      accNames.push(item)
      if (mappedRole === 'link' || mappedRole === 'heading' || mappedRole === 'button')
        linkPurposeEntries.push({ node, input: item })
    }

    // 2. Head 1 (`aria-label`)
    const explicitAriaLabel = getAriaLabelSource(node)
    const mappedAriaLabelRole = AX_ARIA_LABEL_ROLES[rawRole]
    if (explicitAriaLabel && mappedAriaLabelRole) {
      const placeholderOrHeading = mappedAriaLabelRole === 'input'
        ? normalizeText(attrs?.placeholder ?? '')
        : findFirstAxHeading(node, byId)
      ariaLabels.push({
        role: mappedAriaLabelRole,
        ariaLabel: explicitAriaLabel,
        placeholderOrHeading: placeholderOrHeading || undefined,
        selector,
      })
    }

    // 3. Head 2 (`aria-description`): form controls or explicit error/invalid controls only (skip tooltips and non-form button context labels).
    const description = normalizeText(String(node.description?.value ?? ''))
    const isInvalidControl = (getAxProp(node, 'invalid') ?? '').toLowerCase() === 'true'
    const isAriaDescEligible = (mappedRole === 'input' || isInvalidControl) && (
      attrs
        ? Boolean(attrs.hasAriaDescAttr) || hasExplicitAriaDescriptionSource(node)
        : (mappedRole === 'input' || hasAriaDescriptionSource(node))
    )
    if (description && accName && isAriaDescEligible) {
      ariaDescriptions.push({
        description,
        fieldLabel: accName,
        selector,
      })
    }
    else if (!description && mappedRole === 'input' && accName && isInvalidControl) {
      const parent = node.parentId ? byId.get(node.parentId) : undefined
      const sibIds = parent?.childIds ?? []
      const idx = sibIds.indexOf(node.nodeId)
      if (idx !== -1) {
        for (let i = idx + 1; i < Math.min(sibIds.length, idx + 4); i++) {
          const sib = byId.get(sibIds[i])
          if (!sib || sib.ignored)
            continue
          const sibRole = (sib.role?.value ?? '').toLowerCase()
          const sibLive = (getAxProp(sib, 'live') ?? '').toLowerCase()
          if (sibRole === 'alert' || sibLive === 'polite' || sibLive === 'assertive') {
            const errText = normalizeText(String(sib.name?.value ?? '')) || collectAxText(sib.nodeId, byId)
            if (errText && errText.toLowerCase() !== accName.toLowerCase()) {
              ariaDescriptions.push({
                description: errText,
                fieldLabel: accName,
                selector,
              })
              break
            }
          }
        }
      }
    }

    // 4. Head 3 (`aria-live`): skip static interactive controls (e.g. submit buttons with aria-live).
    const liveProp = (getAxProp(node, 'live') ?? '').toLowerCase()
    const isLiveRole = rawRole === 'alert' || rawRole === 'status'
    if ((liveProp === 'polite' || liveProp === 'assertive' || isLiveRole) && !AX_LIVE_INTERACTIVE_ROLES.has(rawRole)) {
      const text = accName || collectAxText(node.nodeId, byId)
      if (text) {
        const politeness: 'polite' | 'assertive' = liveProp === 'assertive' || (liveProp !== 'polite' && rawRole === 'alert')
          ? 'assertive'
          : 'polite'
        ariaLives.push({
          text,
          politeness,
          role: isLiveRole ? rawRole : (politeness === 'assertive' ? 'alert' : 'status'),
          selector,
        })
      }
    }
  }

  // Compute duplicateCount across distinct destinations for interactive links, scoped buttons, and ungrouped inputs.
  const targetSets = new Map<string, Set<string>>()
  const axButtonScopes = new Map<NormalizedAccNameInput, string>()
  for (const { node, input } of linkPurposeEntries) {
    if (input.role === 'button')
      axButtonScopes.set(input, findAxButtonDuplicateScope(node, byId))
  }
  for (const item of accNames) {
    if (item.role === 'link' || item.role === 'button' || (item.role === 'input' && !item.context.fieldsetLegend && !item.context.tableHeaders)) {
      const scopePart = item.role === 'button' ? `:${axButtonScopes.get(item) ?? 'root'}` : ''
      const key = `${item.role}${scopePart}:${normalizeText(item.accName).toLowerCase()}`
      let set = targetSets.get(key)
      if (!set) {
        set = new Set<string>()
        targetSets.set(key, set)
      }
      const target = item.context.urlHint
        ? canonicalizeTargetUrl(item.context.urlHint, pageUrl)
        : `${item.selector ?? 'el'}#${set.size}`
      set.add(target)
    }
  }
  for (const item of accNames) {
    if (item.role === 'link' || item.role === 'button' || (item.role === 'input' && !item.context.fieldsetLegend && !item.context.tableHeaders)) {
      const scopePart = item.role === 'button' ? `:${axButtonScopes.get(item) ?? 'root'}` : ''
      const key = `${item.role}${scopePart}:${normalizeText(item.accName).toLowerCase()}`
      item.context.duplicateCount = targetSets.get(key)?.size ?? 1
    }
  }

  if (linkPurposeEntries.some(({ input }) => isLinkPurposeCandidate(input))) {
    attachLinkPurposeContext(inAxTreeOrder(linkPurposeEntries, byId), {
      parent: node => node.parentId ? byId.get(node.parentId) : undefined,
      scope: node => linkPurposeScope((node.role?.value ?? '').toLowerCase(), undefined, axPassageKind(node) === 'hidden'),
      pageUrl,
      passage: {
        kind: axPassageKind,
        content: (node) => {
          const role = (node.role?.value ?? '').toLowerCase()
          if (role === 'statictext' || role === 'inlinetextbox')
            return [node.name?.value ?? '']
          return (node.childIds ?? []).map(id => byId.get(id)).filter((child): child is CdpAxNode => Boolean(child))
        },
      },
    })
  }
  return { accNames, ariaLabels, ariaDescriptions, ariaLives, pageTitle, pageLang, bodyProse }
}

/** Extract all 4 specialist check targets directly from Chrome's live CDP `Accessibility.getFullAXTree`. */
export async function extractFromChromeCdp(cdp: CdpSessionLike): Promise<ExtractedAuditBatch> {
  const tree = await cdp.send('Accessibility.getFullAXTree')
  const nodes: CdpAxNode[] = Array.isArray(tree?.nodes) ? tree.nodes : []

  const relevantBackendIds: number[] = []
  for (const n of nodes) {
    if (n.ignored || n.backendDOMNodeId === undefined)
      continue
    const role = (n.role?.value ?? '').toLowerCase()
    if (role === 'rootwebarea' || AX_ROLE_MAP[role] || AX_ARIA_LABEL_ROLES[role] || role === 'alert' || role === 'status')
      relevantBackendIds.push(n.backendDOMNodeId)
  }

  const domAttrs = await fetchDomAttrsViaCdp(cdp, relevantBackendIds)
  let pageUrl: string | undefined
  try {
    const doc = await cdp.send('DOM.getDocument', { depth: 0 })
    if (typeof doc?.root?.documentURL === 'string')
      pageUrl = doc.root.documentURL
  }
  catch {
    // Ignorable: DOM.getDocument may be unavailable on synthetic CDP sessions.
  }
  return extractFromAxTreeNodes(nodes, domAttrs, pageUrl)
}

/** Audit a live Playwright/Chromium page across all 4 semantic ARIA checks via CDP `Accessibility.getFullAXTree`. */
export async function auditPage(
  page: PlaywrightPageLike,
  options?: AuditOptions,
): Promise<PageAuditReport> {
  const cdp = await page.context().newCDPSession(page)
  try {
    const batch = await extractFromChromeCdp(cdp)
    const model = options?.mode === 'rules'
      ? undefined
      : options?.model ?? (() => {
        const loaded = loadDefaultModelSync()
        if (loaded._tag === 'Err')
          throw new Error(`gpu-a11y: ${loaded.error.code}: ${loaded.error.message}`)
        return loaded.value
      })()
    return auditExtractedBatch(batch, model, options)
  }
  finally {
    if (cdp.detach) {
      await cdp.detach().catch(() => {
        // Ignorable: target page may already have closed.
      })
    }
  }
}
