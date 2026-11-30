import type { LinkPassageTree } from './link-passage.ts'
import type { LinkPurposeEvidence, NormalizedAccNameInput } from './types.ts'
import { contradictsNamedTopic, findLinkPassage } from './link-passage.ts'
import { isContextualLinkLabel, isGenericRepeatedLinkLabel, isLinkPurposeCandidate, isLinkPurposeText } from './rules.ts'

export interface LinkPurposeEntry<Node> {
  node: Node
  input: NormalizedAccNameInput
}

interface LinkPurposeTree<Node> {
  parent: (node: Node) => Node | undefined
  scope: (node: Node) => LinkScope
  pageUrl?: string
  passage?: Omit<LinkPassageTree<Node>, 'parent'>
}

type LinkScope = 'wrapper' | 'card' | 'boundary' | 'root'

interface ScopedEntry<Node> {
  node: Node
  input: NormalizedAccNameInput
  target?: string
  depth: number
}

const MAX_DEPTH = 6
const MAX_SCOPE_ENTRIES = 12
const URL_SCHEME_RE = /^[a-z][a-z\d+.-]*:/i
const ORIGIN_PREFIX_RE = /^(?:[a-z][a-z\d+.-]*:)?\/\/[^/?#]+/i
const PATH_BOUNDARY_RE = /[?#]/
const TOPIC_WORD_RE = /\p{L}{4,}/gu
const SLUG_WORD_RE = /[\p{L}\p{N}]+/gu
const GENERIC_PATH_WORDS = new Set(['about', 'article', 'articles', 'blog', 'content', 'entry', 'entries', 'home', 'info', 'learn', 'main', 'more', 'news', 'page', 'pages', 'post', 'posts', 'product', 'products', 'read', 'service', 'services', 'story', 'stories', 'view'])
const NON_TOPIC_WORDS = new Set(['also', 'back', 'been', 'does', 'from', 'have', 'into', 'only', 'some', 'than', 'that', 'their', 'them', 'then', 'these', 'they', 'this', 'those', 'what', 'when', 'where', 'which', 'while', 'will', 'with', 'would', 'your'])
const NUMERIC_PATH_PART_RE = /(?:^|[/_-])\d+(?:[/_-]|$)/
const NUMERIC_CONTENT_QUERY_RE = /[?&](?:p|id|post|page_id)=\d+(?:&|#|$)/i
const VAGUE_HEADING_RE = /^(?:learn about us|learn more about us|how (?:we|can we) help(?: you)?|ready to (?:get started|learn more)|what we do|why choose us)[.!?]*$/i
const HIDDEN_STYLE_RE = /(?:^|;)\s*(?:display\s*:\s*none|visibility\s*:\s*(?:hidden|collapse))\s*(?:!important\s*)?(?:;|$)/i
const CARD_SCOPES = new Set(['article', 'li', 'listitem'])
const SCOPE_BOUNDARIES = new Set([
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
  'main',
  'nav',
  'navigation',
  'region',
  'row',
  'section',
  'td',
  'th',
])

export function linkPurposeScope(tag: string, style?: string | null, inert?: boolean): LinkScope {
  if (inert || (style && HIDDEN_STYLE_RE.test(style)) || tag === 'body' || tag === 'html' || tag === '#root' || tag === 'rootwebarea')
    return 'root'
  if (CARD_SCOPES.has(tag))
    return 'card'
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

function cardHeadingMatchesTarget(destination: string, heading: string): boolean {
  const path = destination.split(PATH_BOUNDARY_RE, 1)[0].toLowerCase()
  const title = heading.toLowerCase()
  const slug = path.split('/').findLast(Boolean)
  if (slug && title.match(SLUG_WORD_RE)?.join('-') === slug)
    return true
  const pathWords = new Set(path.match(TOPIC_WORD_RE)?.filter(word => !GENERIC_PATH_WORDS.has(word) && !NON_TOPIC_WORDS.has(word)))
  return Boolean(title.match(TOPIC_WORD_RE)?.some(word => pathWords.has(word)))
}

function isOpaqueCardTarget(destination: string): boolean {
  const path = destination.split(PATH_BOUNDARY_RE, 1)[0]
  if (path.toLowerCase().match(TOPIC_WORD_RE)?.some(word => !GENERIC_PATH_WORDS.has(word)))
    return false
  return NUMERIC_PATH_PART_RE.test(path) || NUMERIC_CONTENT_QUERY_RE.test(destination)
}

function isCardHeading(text: string): boolean {
  return isLinkPurposeText(text) && !VAGUE_HEADING_RE.test(text)
}

function singleHeadingCard<Node>(entries: readonly ScopedEntry<Node>[]): ScopedEntry<Node> | undefined {
  const [heading, firstLink] = entries
  if (!heading || heading.input.role !== 'heading' || !isCardHeading(heading.input.accName) || !firstLink?.target)
    return undefined
  return entries.slice(1).every(entry => entry.target === firstLink.target) ? heading : undefined
}

function hasCardPeer<Node extends object>(scope: Node, target: string, tree: LinkPurposeTree<Node>, indexes: ReadonlyMap<Node, readonly ScopedEntry<Node>[]>): boolean {
  const parent = tree.parent(scope)
  if (!parent || tree.scope(parent) === 'root')
    return false
  const siblings = tree.passage?.content(parent)
  if (!siblings || siblings.length > MAX_SCOPE_ENTRIES * 2)
    return false
  return siblings.some((peer) => {
    if (typeof peer === 'string' || peer === scope || tree.scope(peer) !== 'wrapper')
      return false
    const entries = indexes.get(peer)
    return Boolean(entries && entries.length <= MAX_SCOPE_ENTRIES && entries[1]?.target !== target && singleHeadingCard(entries))
  })
}

function findEvidence<Node>(
  entries: readonly ScopedEntry<Node>[],
  current: NormalizedAccNameInput,
  target: string,
  ancestors: readonly Node[],
  parent: LinkPurposeTree<Node>['parent'],
  canUsePeer: boolean,
  ownsCard: () => boolean,
): LinkPurposeEvidence | undefined {
  const at = entries.findIndex(entry => entry.input === current)
  const heading = entries.slice(0, at).findLastIndex(entry => entry.input.role === 'heading')
  const nextHeading = entries.findIndex((entry, index) => index > at && entry.input.role === 'heading')
  const section = entries.slice(heading + 1, nextHeading === -1 ? undefined : nextHeading)
  const peer = canUsePeer && section.find(entry => entry.input !== current && entry.target === target && isLinkPurposeText(entry.input.accName))
  if (peer)
    return { kind: 'same-destination', text: peer.input.accName }

  const preceding = entries[heading]
  if (!preceding || ancestors.includes(preceding.node))
    return undefined
  // A link around the heading appears before the heading in document order.
  for (let node = parent(preceding.node), depth = 1; node && depth < preceding.depth; node = parent(node), depth++) {
    const titleLink = entries.find(entry => entry.node === node && entry.target === target && isLinkPurposeText(entry.input.accName))
    if (canUsePeer && titleLink)
      return { kind: 'same-destination', text: titleLink.input.accName }
  }
  if (!isCardHeading(preceding.input.accName) || !section.every(entry => entry.target === target))
    return undefined

  const destination = current.context.urlHint.replace(ORIGIN_PREFIX_RE, '')
  const text = preceding.input.accName
  if (contradictsNamedTopic(text, destination))
    return undefined
  const card = singleHeadingCard(entries) === preceding
  if ((preceding.depth === 1 && isContextualLinkLabel(current.accName))
    || ((preceding.depth <= 2 || card) && cardHeadingMatchesTarget(destination, text))) {
    return { kind: 'heading', text }
  }
  if (card && isOpaqueCardTarget(destination) && ownsCard())
    return { kind: 'heading', text }
  return undefined
}

export function attachLinkPurposeContext<Node extends object>(
  entries: readonly LinkPurposeEntry<Node>[],
  tree: LinkPurposeTree<Node>,
): void {
  const candidates = new Map<NormalizedAccNameInput, { target: string, scopes: Node[] }>()
  const indexes = new Map<Node, ScopedEntry<Node>[]>()
  for (const { input, node } of entries) {
    if (!isLinkPurposeCandidate(input))
      continue
    if (tree.scope(node) === 'root')
      continue
    const target = linkTarget(input, tree.pageUrl)
    if (!target)
      continue
    input.context.linkContextInspected = true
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
      if (kind !== 'wrapper')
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
      if (kind !== 'wrapper')
        break
    }
  }

  for (const [input, { target, scopes }] of candidates) {
    const genericLabel = isGenericRepeatedLinkLabel(input.accName)
    for (const scope of scopes) {
      const items = indexes.get(scope)!
      if (items.length > MAX_SCOPE_ENTRIES)
        break
      const card = tree.scope(scope) === 'card'
      const evidence = findEvidence(items, input, target, scopes, tree.parent, !genericLabel || card, () => card || hasCardPeer(scope, target, tree, indexes))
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
