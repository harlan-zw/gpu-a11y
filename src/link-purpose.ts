import type { LinkPassageTree } from './link-passage.ts'
import type { LinkPurposeEvidence, NormalizedAccNameInput } from './types.ts'
import { findLinkPassage } from './link-passage.ts'
import { isContextualLinkLabel, isLinkPurposeText, normalizeText } from './rules.ts'

export interface LinkPurposeEntry<Node> {
  node: Node
  input: NormalizedAccNameInput
}

interface LinkPurposeTree<Node> {
  parent: (node: Node) => Node | undefined
  scope: (node: Node) => 'wrapper' | 'boundary' | 'root'
  pageUrl?: string
  passage?: Omit<LinkPassageTree<Node>, 'parent'>
}

interface ScopedEntry<Node> {
  node: Node
  input: NormalizedAccNameInput
  target?: string
  depth: number
}

const MAX_DEPTH = 4
const MAX_SCOPE_ENTRIES = 12
const URL_SCHEME_RE = /^[a-z][a-z\d+.-]*:/i
const ORIGIN_PREFIX_RE = /^(?:[a-z][a-z\d+.-]*:)?\/\/[^/?#]+/i
const PATH_BOUNDARY_RE = /[?#]/
const TOPIC_WORD_RE = /\p{L}{4,}/gu
const HIDDEN_STYLE_RE = /(?:^|;)\s*(?:display\s*:\s*none|visibility\s*:\s*(?:hidden|collapse))\s*(?:!important\s*)?(?:;|$)/i
const SCOPE_BOUNDARIES = new Set([
  'article',
  'aside',
  'blockquote',
  'caption',
  'cell',
  'complementary',
  'contentinfo',
  'dd',
  'details',
  'dialog',
  'figure',
  'footer',
  'form',
  'li',
  'listitem',
  'main',
  'nav',
  'navigation',
  'region',
  'row',
  'section',
  'td',
  'th',
])

export function linkPurposeScope(tag: string, style?: string | null, inert?: boolean): 'wrapper' | 'boundary' | 'root' {
  if (inert || (style && HIDDEN_STYLE_RE.test(style)) || tag === 'body' || tag === 'html' || tag === '#root' || tag === 'rootwebarea')
    return 'root'
  return SCOPE_BOUNDARIES.has(tag) ? 'boundary' : 'wrapper'
}

function exactLinkTarget(raw: string, pageUrl?: string): string | undefined {
  const href = raw.trim()
  if (!href || href === '#')
    return undefined
  if (!pageUrl && !URL_SCHEME_RE.test(href))
    return href
  if (!URL.canParse(href, pageUrl))
    return undefined
  const url = new URL(href, pageUrl)
  return url.protocol === 'https:' || url.protocol === 'http:' ? url.href : undefined
}

function linkTarget(input: NormalizedAccNameInput, pageUrl?: string): string | undefined {
  // Downloads and navigation can behave differently even when their URLs match.
  const href = exactLinkTarget(input.context.urlHint, pageUrl)
  return href && (input.context.isDownload ? 'download:' : 'navigation:') + href
}

function targetSupportsNestedHeading(destination: string, heading: string): boolean {
  const path = destination.replace(ORIGIN_PREFIX_RE, '').split(PATH_BOUNDARY_RE, 1)[0]
  const pathWords = new Set(path.toLowerCase().match(TOPIC_WORD_RE))
  return Boolean(normalizeText(heading).toLowerCase().match(TOPIC_WORD_RE)?.some(word => pathWords.has(word)))
}

function findEvidence<Node>(entries: readonly ScopedEntry<Node>[], current: NormalizedAccNameInput, target: string, ancestors: readonly Node[]): LinkPurposeEvidence | undefined {
  const at = entries.findIndex(entry => entry.input === current)
  const heading = entries.slice(0, at).findLastIndex(entry => entry.input.role === 'heading')
  const nextHeading = entries.findIndex((entry, index) => index > at && entry.input.role === 'heading')
  const section = entries.slice(heading + 1, nextHeading === -1 ? undefined : nextHeading)
  const peer = section.find(entry => entry.input !== current && entry.target === target && isLinkPurposeText(entry.input.accName))
  if (peer)
    return { kind: 'same-destination', text: peer.input.accName }

  const preceding = entries[heading]
  if (
    preceding && preceding.depth <= 2 && !ancestors.includes(preceding.node)
    && isLinkPurposeText(preceding.input.accName)
    // Nested sibling wrappers may belong to different cards. Require a second clue there.
    && (preceding.depth === 1 || targetSupportsNestedHeading(current.context.urlHint, preceding.input.accName))
    && section.every(entry => entry.target === target)
  ) {
    return { kind: 'heading', text: preceding.input.accName }
  }

  return undefined
}

export function attachLinkPurposeContext<Node extends object>(
  entries: readonly LinkPurposeEntry<Node>[],
  tree: LinkPurposeTree<Node>,
): void {
  const candidates = new Map<NormalizedAccNameInput, { target: string, scopes: Node[] }>()
  const indexes = new Map<Node, ScopedEntry<Node>[]>()
  for (const { input, node } of entries) {
    if (input.role !== 'link' || !isContextualLinkLabel(input.accName))
      continue
    if (tree.scope(node) === 'root')
      continue
    const target = linkTarget(input, tree.pageUrl)
    if (!target)
      continue
    if (tree.passage) {
      const evidence = findLinkPassage(node, input.context.urlHint, { ...tree.passage, parent: tree.parent })
      if (evidence) {
        input.context.linkPurpose = evidence
        continue
      }
    }
    const scopes: Node[] = []
    for (let scope = tree.parent(node), depth = 1; scope && depth <= MAX_DEPTH; scope = tree.parent(scope), depth++) {
      const kind = tree.scope(scope)
      if (kind === 'root')
        break
      scopes.push(scope)
      if (!indexes.has(scope))
        indexes.set(scope, [])
      if (kind === 'boundary')
        break
    }
    if (scopes.length)
      candidates.set(input, { target, scopes })
  }

  if (!candidates.size)
    return

  for (const { input, node } of entries) {
    if (tree.scope(node) === 'root')
      continue
    const target = input.role === 'link' ? linkTarget(input, tree.pageUrl) : undefined
    for (let scope = tree.parent(node), depth = 1; scope && depth <= MAX_DEPTH; scope = tree.parent(scope), depth++) {
      const kind = tree.scope(scope)
      if (kind === 'root')
        break
      const items = indexes.get(scope)
      if (items && items.length <= MAX_SCOPE_ENTRIES)
        items.push({ node, input, target, depth })
      if (kind === 'boundary')
        break
    }
  }

  for (const [input, { target, scopes }] of candidates) {
    for (const scope of scopes) {
      const items = indexes.get(scope)!
      if (items.length > MAX_SCOPE_ENTRIES)
        break
      const evidence = findEvidence(items, input, target, scopes)
      if (evidence) {
        input.context.linkPurpose = evidence
        break
      }
      // A nearer heading owns its section, including when that heading gives no useful context.
      const at = items.findIndex(entry => entry.input === input)
      if (items.slice(0, at).some(entry => entry.input.role === 'heading'))
        break
    }
  }
}
