import type { DefaultTreeAdapterTypes } from 'parse5'
import type { ElementAuditEntry } from '../../src/types.ts'
import { parse } from 'parse5'

const WHITESPACE_RUN = /\s+/g
const WHITESPACE = /\s+/
const QUERY_OR_FRAGMENT = /[?#]/

type Node = DefaultTreeAdapterTypes.Node
type Element = DefaultTreeAdapterTypes.Element

const attributesOfInterest = new Set([
  'alt',
  'aria-label',
  'aria-labelledby',
  'aria-description',
  'aria-describedby',
  'aria-errormessage',
  'aria-live',
  'aria-atomic',
  'aria-relevant',
  'href',
  'lang',
  'placeholder',
  'role',
  'title',
  'type',
])

function tidy(text: string, limit: number): string {
  return text.replace(WHITESPACE_RUN, ' ').trim().slice(0, limit)
}

function attributes(node: Element): Record<string, string> {
  return Object.fromEntries(node.attrs.map(attr => [attr.name, attr.value]))
}

function elements(root: Node, visit: (element: Element) => void, text?: (value: string) => boolean): void {
  const nodes: Node[] = [root]
  while (nodes.length) {
    const node = nodes.pop()!
    if ('tagName' in node) {
      if (['script', 'style', 'noscript', 'template'].includes(node.tagName))
        continue
      visit(node)
    }
    if ('value' in node && node.nodeName === '#text' && text?.(node.value))
      return
    if ('childNodes' in node) {
      for (let i = node.childNodes.length - 1; i >= 0; i--)
        nodes.push(node.childNodes[i]!)
    }
  }
}

function textOf(root: Node | undefined, limit: number): string {
  let text = ''
  if (root) {
    elements(root, () => {}, (value) => {
      text += ` ${value.slice(0, limit * 3)}`
      return text.length >= limit * 3
    })
  }
  return tidy(text, limit)
}

function elementSelector(node: Element): string {
  const attrs = attributes(node)
  const className = attrs.class?.trim().split(WHITESPACE, 1)[0]
  return attrs.id ? `${node.tagName}#${attrs.id}` : className ? `${node.tagName}.${className}` : node.tagName
}

export interface Evidence {
  tag: string
  attributes: Record<string, string>
  text: string
  nearby_text: string
  referenced_text: Record<string, string>
  page_title: string
  document_language: string
  page_excerpt: string
}

function payload(node: Element | undefined, ids: Map<string, Element>, labels: Map<string, Element>, pageTitle: string, documentLanguage: string, excerpt: string): Evidence {
  const attrs = node ? attributes(node) : {}
  const observed: Record<string, string> = {}
  for (const [key, value] of Object.entries(attrs)) {
    if (attributesOfInterest.has(key)) {
      // Omit query strings and fragments, which can contain tracking tokens.
      observed[key] = tidy(key === 'href' ? value.split(QUERY_OR_FRAGMENT, 1)[0]! : value, 300)
    }
  }
  const references: Record<string, string> = {}
  for (const name of ['aria-labelledby', 'aria-describedby', 'aria-errormessage']) {
    if (attrs[name]) {
      references[name] = tidy(attrs[name].split(WHITESPACE).map(id => textOf(ids.get(id), 200)).filter(Boolean).join(' '), 400)
    }
  }
  if (attrs.id && labels.has(attrs.id))
    references.label = textOf(labels.get(attrs.id), 300)
  return {
    tag: node?.tagName ?? '',
    attributes: observed,
    text: textOf(node, 500),
    nearby_text: textOf(node?.parentNode ?? undefined, 600),
    referenced_text: references,
    page_title: pageTitle,
    document_language: documentLanguage,
    page_excerpt: excerpt,
  }
}

export function evidenceFrom(html: string): (entry: ElementAuditEntry) => { location: string, evidence: () => Evidence } {
  const root = parse(html, { sourceCodeLocationInfo: true })
  const selectors = new Map<string, Element[]>()
  const ids = new Map<string, Element>()
  const labels = new Map<string, Element>()
  const cursor = new Map<string, number>()
  const namesByLocation = new Map<string, Map<string, Element[]>>()
  let htmlElement: Element | undefined
  let title: Element | undefined
  let body: Element | undefined
  let lang = ''
  elements(root, (node) => {
    const attrs = attributes(node)
    if (attrs.id && !ids.has(attrs.id))
      ids.set(attrs.id, node)
    if (node.tagName === 'label' && attrs.for && !labels.has(attrs.for))
      labels.set(attrs.for, node)
    if (!title && node.tagName === 'title' && node.parentNode && 'tagName' in node.parentNode && node.parentNode.tagName === 'head')
      title = node
    if (node.tagName === 'html') {
      htmlElement = node
      lang = attrs.lang ?? ''
    }
    if (node.tagName === 'body')
      body = node
    if (node.sourceCodeLocation) {
      const selector = elementSelector(node)
      const key = `${node.sourceCodeLocation.startLine}:${selector}`
      const matches = selectors.get(key) ?? []
      matches.push(node)
      selectors.set(key, matches)
    }
  })
  const pageTitle = textOf(title, 300)
  const excerpt = textOf(body, 1800)

  return (entry: ElementAuditEntry) => {
    const { input, head } = entry
    const key = `${input.line ?? 0}:${input.selector ?? ''}`
    let node = input.selector === 'title' ? title : undefined
    if (input.selector === 'html')
      node = htmlElement
    if (!node) {
      const matches = selectors.get(key) ?? []
      node = input.column ? matches.find(item => item.sourceCodeLocation?.startCol === input.column) : undefined
      if (!node && matches.length) {
        const expected = tidy(input.accName, 300).toLowerCase()
        let names = namesByLocation.get(key)
        if (!names) {
          names = new Map<string, Element[]>()
          for (const item of matches) {
            const attrs = attributes(item)
            const description = ['aria-describedby', 'aria-errormessage'].flatMap(attr => attrs[attr]?.split(WHITESPACE) ?? []).map(id => textOf(ids.get(id), 300)).join(' ')
            const label = attrs['aria-labelledby']?.split(WHITESPACE).map(id => textOf(ids.get(id), 300)).join(' ')
            const observed = new Set([attrs['aria-label'], attrs.alt, attrs.title, label, description, textOf(item, 300)]
              .map(value => tidy(value ?? '', 300).toLowerCase()))
            for (const name of observed) {
              const candidates = names.get(name) ?? []
              candidates.push(item)
              names.set(name, candidates)
            }
          }
          namesByLocation.set(key, names)
        }
        const matching = names.get(expected)
        const candidates = matching ?? matches
        const occurrenceKey = `${head}:${key}:${matching ? expected : ''}`
        const index = cursor.get(occurrenceKey) ?? 0
        cursor.set(occurrenceKey, index + 1)
        node = candidates[index]
      }
    }
    const offset = node?.sourceCodeLocation?.startOffset
    return {
      location: offset === undefined ? `input:${key}:${input.column ?? 0}` : `offset:${offset}`,
      evidence: () => payload(node, ids, labels, pageTitle, lang, excerpt),
    }
  }
}
