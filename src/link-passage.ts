import type { LinkPurposeEvidence } from './types.ts'
import { isLinkPurposeText, normalizeText } from './rules.ts'

export type LinkPassageKind = 'paragraph' | 'list-item' | 'inline' | 'boundary' | 'hidden' | 'control'

export interface LinkPassageTree<Node> {
  parent: (node: Node) => Node | undefined
  kind: (node: Node) => LinkPassageKind
  content: (node: Node) => readonly (Node | string)[]
}

const INLINE_TAGS = new Set('abbr b bdi bdo cite code data del em i ins kbd label mark q ruby rp rt s samp small span strong sub sup time u var wbr'.split(' '))
const NON_TEXT_TAGS = new Set(['img', 'svg', 'script', 'style', 'template', 'noscript'])
const CONTROL_TAGS = new Set(['a', 'button', 'input', 'select', 'textarea', 'summary'])
const CONTROL_ROLES = new Set(['link', 'button', 'checkbox', 'radio', 'combobox', 'menuitem', 'textbox', 'switch', 'tab', 'searchbox', 'spinbutton'])
const TOPIC_STOPWORDS = new Set('about above address another article away back below best browse case cases check click come contact-us content continue detail details download easier enter even everyone further full general give good guide guides here how information info inside just keep know latest learn learning like link links look main menu more next note offers online options other ours overview page pages please point press product products read release request resource resources right same select service services show site some start step steps story studies support take text than that them then there these they this those through today together under until update updates use used view visit want ways website welcome were what when where which while will with work would your'.split(' '))
const FUNCTION_WORDS = new Set('also and any are been can could did does for had has have her him his its may might not only our out she should the theirs too very was who why you'.split(' '))
const TARGET_MARK = '\uE000'
const CONTROL_MARK = '\uE001'
const BLOCK_MARK = '\uE002'
const MARKS_RE = /[\uE000-\uE002]/g
const SENTENCE_BREAK_RE = /(?<=[.!?])\s+/u
const EDGE_PUNCTUATION_RE = /^[,.:;!?]+|[,.:;!?]+$/g
const ACTION_CLAUSE_RE = /(?:^|[,;]\s*|\s+)(?:or|alternatively)[\s,]+(?=(?:please\s+)?(?:log\s+in|sign\s+in|click|read|view|open|download|visit|register|apply)\b)/i
const SIGN_IN_RE = /\b(?:log[\s_-]+in|sign[\s_-]+in|login|signin)\b/gi
const TOPIC_RE = /[a-z]{3,}/g
const ORIGIN_PREFIX_RE = /^(?:[a-z][a-z\d+.-]*:)?\/\/[^/?#]+/i
const QUERY_RE = /\?[^#]*/
const OPAQUE_TARGET_RE = /(?:^|[/#_-])\d+(?:[/#_-]|$)/
const DIRECT_BEFORE_RE = /^(?:for|to|(?:please\s+)?(?:read|view|see|review|check|download|visit|find|apply|register))\b/i
const DIRECT_AFTER_RE = /^(?:about|for|on|to)\b/i
const DOWNLOAD_FALLBACK_RE = /\bdownload\s+will\s+(?:begin|start)\b.+\bif\s+not\b/i
const DOCUMENT_TARGET_RE = /\.(?:pdf|zip|docx?|xlsx?|pptx?)$/i
const DISTINCT_TOPICS = [
  /\b(?:privacy|cookies?)[\s_-]+(?:policy|notice|statement)\b/i,
  /\b(?:terms(?:[\s_-]+(?:of[\s_-]+(?:use|service)|and[\s_-]+conditions))?|user[\s_-]+agreement)\b/i,
  /\b(?:careers?|job[\s_-]+openings)\b/i,
  /\b(?:mortgages?|home[\s_-]+loans?)\b/i,
]

export function elementPassageKind(tag: string, role: string, hidden: boolean): LinkPassageKind {
  if (hidden || NON_TEXT_TAGS.has(tag))
    return 'hidden'
  if (CONTROL_TAGS.has(tag) || CONTROL_ROLES.has(role))
    return 'control'
  if (role === 'paragraph' || (!role && tag === 'p'))
    return 'paragraph'
  if (role === 'listitem' || (!role && tag === 'li'))
    return 'list-item'
  return INLINE_TAGS.has(tag) ? 'inline' : 'boundary'
}

function topicTerms(text: string): Set<string> {
  const terms = (text.toLowerCase().replace(SIGN_IN_RE, 'login').match(TOPIC_RE) ?? [])
    .filter(word => !TOPIC_STOPWORDS.has(word) && !FUNCTION_WORDS.has(word))
  return new Set(terms.map((word) => {
    if (word === 'inquiries' || word === 'enquiries')
      return 'contact'
    if (word === 'registration')
      return 'register'
    if (word.length > 5 && word.endsWith('ies'))
      return `${word.slice(0, -3)}y`
    return word.length > 4 && word.endsWith('s') && !word.endsWith('ss') ? word.slice(0, -1) : word
  }))
}

export function contradictsNamedTopic(text: string, target: string): boolean {
  const named = DISTINCT_TOPICS.filter(topic => topic.test(text))
  const linked = DISTINCT_TOPICS.filter(topic => topic.test(target))
  return named.length === 1 && linked.length === 1 && named[0] !== linked[0]
}

function enclosedText<Node extends object>(
  scope: Node,
  link: Node,
  tree: LinkPassageTree<Node>,
): string | undefined {
  const parts: string[] = []
  let length = 0
  let visited = 0
  function visit(node: Node, depth: number): void {
    if (++visited > 192 || length > 2_048 || depth > 8)
      return
    if (node === link) {
      parts.push(TARGET_MARK)
      return
    }
    const kind = tree.kind(node)
    if (kind === 'hidden')
      return
    if (kind === 'control') {
      parts.push(CONTROL_MARK)
      return
    }
    if (node !== scope && kind !== 'inline') {
      parts.push(BLOCK_MARK)
      return
      return
    }
    for (const child of tree.content(node)) {
      if (typeof child === 'string') {
        length += child.length
        if (length <= 2_048)
          parts.push(child.replace(MARKS_RE, ''))
      }
      else {
        visit(child, depth + 1)
      }
      if (visited > 192 || length > 2_048)
        break
    }
  }
  visit(scope, 0)
  if (visited > 192 || length > 2_048)
    return undefined
  return normalizeText(parts.join(' '))
}

function topicInPassage(text: string, destination: string): string | undefined {
  const block = text.split(BLOCK_MARK).find(part => part.includes(TARGET_MARK))
  if (!block)
    return undefined
  const sentences = block.split(SENTENCE_BREAK_RE)
  const at = sentences.findIndex(part => part.includes(TARGET_MARK))
  const sentence = sentences[at]
  if (!sentence)
    return undefined
  let [before, after] = sentence.split(TARGET_MARK).map(part => part.trim())
  const competing = before.lastIndexOf(CONTROL_MARK)
  if (after?.includes(CONTROL_MARK))
    return undefined
  if (competing !== -1) {
    const clause = before.slice(competing + 1).split(ACTION_CLAUSE_RE).at(1)
    if (!clause)
      return undefined
    before = clause.trim()
  }
  const current = normalizeText(`${before} ${after ?? ''}`).replace(EDGE_PUNCTUATION_RE, '').trim()
  const currentTerms = topicTerms(current)
  const target = destination.replace(ORIGIN_PREFIX_RE, '').replace(QUERY_RE, '')
  const targetTerms = topicTerms(target)
  const overlaps = (terms: Set<string>): boolean => [...terms].some(word => targetTerms.has(word))
  if (currentTerms.size && overlaps(currentTerms) && isLinkPurposeText(current) && !contradictsNamedTopic(current, target))
    return current
  if (competing !== -1)
    return undefined

  // An explicit phrase can identify a numeric target. A differently named route needs corroboration.
  const directlyAssociated = DIRECT_BEFORE_RE.test(before) || DIRECT_AFTER_RE.test(after ?? '')
  if (directlyAssociated && currentTerms.size >= 2 && !targetTerms.size && OPAQUE_TARGET_RE.test(target) && isLinkPurposeText(current))
    return current
  if (DOWNLOAD_FALLBACK_RE.test(before) && DOCUMENT_TARGET_RE.test(target))
    return current

  // A bare continuation can refer to the immediately preceding sentence in a single-control passage.
  const previous = sentences[at - 1]?.trim()
  if (previous && !currentTerms.size && !block.includes(CONTROL_MARK) && isLinkPurposeText(previous)
    && overlaps(topicTerms(previous)) && !contradictsNamedTopic(previous, target)) {
    return previous
  }
  return undefined
}

export function findLinkPassage<Node extends object>(
  link: Node,
  destination: string,
  tree: LinkPassageTree<Node>,
): LinkPurposeEvidence | undefined {
  for (let scope = tree.parent(link), depth = 1; scope && depth <= 5; scope = tree.parent(scope), depth++) {
    const kind = tree.kind(scope)
    if (kind === 'inline')
      continue
    if (kind !== 'paragraph' && kind !== 'list-item')
      return undefined
    const content = enclosedText(scope, link, tree)
    const text = content ? topicInPassage(content, destination) : undefined
    return text ? { kind, text } : undefined
  }
  return undefined
}
