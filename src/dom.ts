import type { LinkPurposeEntry } from './link-purpose.ts'
import type { ElementRole, NormalizedAccNameInput } from './types.ts'
import { confirmsUnlabeledCartCount, hasCartPopup, isCartCount, isCartDismissal } from './cart-count.ts'
import { elementPassageKind } from './link-passage.ts'
import { attachLinkPurposeContext, linkPurposeScope } from './link-purpose.ts'
import { normalizeText } from './rules.ts'

export interface DomElementLike {
  tagName: string
  textContent: string | null
  innerText?: string
  parentElement: DomElementLike | null
  childNodes?: ArrayLike<{ nodeType: number, textContent: string | null }>
  getAttribute: (name: string) => string | null
  hasAttribute: (name: string) => boolean
  checkVisibility?: () => boolean
  closest?: (selector: string) => DomElementLike | null
  querySelector?: (selector: string) => DomElementLike | null
  querySelectorAll: (selector: string) => Iterable<DomElementLike> | ArrayLike<DomElementLike>
}

export interface DomRootLike {
  querySelectorAll: (selector: string) => Iterable<DomElementLike> | ArrayLike<DomElementLike>
  baseURI?: string
}

function getAdjacentTextNoSelf(el: DomElementLike): string {
  const figure = el.closest?.('figure')
  if (figure) {
    const caption = figure.querySelector?.('figcaption')
    if (caption)
      return normalizeText(caption.textContent ?? '')
  }
  const container = el.closest?.('a, button, li, article, p, div, section') ?? el.parentElement
  if (!container)
    return ''
  const full = normalizeText(container.textContent ?? '')
  const selfText = normalizeText(el.textContent ?? '')
  if (!selfText)
    return full
  return normalizeText(full.replace(selfText, ''))
}

function isHiddenElement(el: DomElementLike, checkInlineStyle = false): boolean {
  let cur: DomElementLike | null = el
  while (cur) {
    if (cur.hasAttribute('hidden') || cur.getAttribute('aria-hidden') === 'true'
      || (checkInlineStyle && linkPurposeScope('div', cur.getAttribute('style'), cur.hasAttribute('inert')) === 'root')) {
      return true
    }
    cur = cur.parentElement
  }
  return false
}

function elementChildren(node: DomElementLike): (DomElementLike | string)[] {
  return Array.from(node.childNodes ?? []).flatMap((child): (DomElementLike | string)[] => {
    if (child.nodeType === 3)
      return [child.textContent ?? '']
    return child.nodeType === 1 && 'getAttribute' in child ? [child as unknown as DomElementLike] : []
  })
}

function exposedElementText(el: DomElementLike): string {
  // Rendered text excludes counts and captions hidden by CSS.
  // eslint-disable-next-line unicorn/prefer-dom-node-text-content
  return el.getAttribute('aria-label') || (el.innerText ?? el.textContent ?? '')
}

const WS_SPLIT_RE = /\s+/
const HEADING_TAG_RE = /^h[1-6]$/

function buildSelector(el: DomElementLike): string {
  const tag = el.tagName.toLowerCase()
  const id = el.getAttribute('id')
  if (id)
    return `${tag}#${id}`
  const cls = el.getAttribute('class')?.trim().split(WS_SPLIT_RE)[0]
  return cls ? `${tag}.${cls}` : tag
}

/** Extract accessible-name inputs from a live DOM Document or Element (browser / Playwright). */
export function extractFromDocument(root: DomRootLike): NormalizedAccNameInput[] {
  const selector = 'img, svg[role="img"], a, button, [role="link"], [role="button"], h1, h2, h3, h4, h5, h6, [role="heading"], input:not([type="hidden"]), textarea, select'
  const nodes = Array.from(root.querySelectorAll(selector))
  const labels = new Map<string, string>()

  for (const label of Array.from(root.querySelectorAll('label[for]'))) {
    const target = label.getAttribute('for')
    const text = normalizeText(label.textContent ?? '')
    if (target && text)
      labels.set(target, text)
  }

  const items: NormalizedAccNameInput[] = []
  const linkPurposeEntries: LinkPurposeEntry<DomElementLike>[] = []
  let idx = 0

  for (const el of nodes) {
    idx++
    if (isHiddenElement(el))
      continue
    const roleAttr = (el.getAttribute('role') ?? '').toLowerCase()
    if (roleAttr === 'presentation' || roleAttr === 'none')
      continue

    const tag = el.tagName.toLowerCase()
    let role: ElementRole | undefined
    let accName = ''
    let visibleLabel: string | undefined
    let urlHint = ''
    let interactive = false
    let isDownload = false

    if (tag === 'img' || (tag === 'svg' && roleAttr === 'img')) {
      role = 'img'
      accName = normalizeText(el.getAttribute('aria-label') ?? el.getAttribute('alt') ?? el.getAttribute('title') ?? '')
      urlHint = el.getAttribute('src') ?? el.closest?.('a')?.getAttribute('href') ?? ''
      interactive = Boolean(el.closest?.('a, button, [role="link"], [role="button"]'))
      isDownload = Boolean(el.closest?.('a[download]'))
    }
    else if (tag === 'a' || tag === 'button' || roleAttr === 'link' || roleAttr === 'button') {
      role = (tag === 'button' || roleAttr === 'button') ? 'button' : 'link'
      interactive = true
      urlHint = el.getAttribute('href') ?? ''
      isDownload = el.hasAttribute('download')
      const visibleText = normalizeText(el.textContent ?? '')
      const ariaLabel = normalizeText(el.getAttribute('aria-label') ?? '')
      const hasChildImgAlt = Boolean(el.querySelector?.('img[alt]:not([alt=""])'))

      if (ariaLabel) {
        accName = ariaLabel
        if (visibleText)
          visibleLabel = visibleText
      }
      else if (visibleText) {
        accName = visibleText
      }
      else if (!hasChildImgAlt) {
        accName = normalizeText(el.getAttribute('title') ?? '')
      }
    }
    else if (HEADING_TAG_RE.test(tag) || roleAttr === 'heading') {
      role = 'heading'
      accName = normalizeText(el.getAttribute('aria-label') ?? el.textContent ?? '')
    }
    else if (tag === 'input' || tag === 'textarea' || tag === 'select') {
      role = 'input'
      interactive = true
      const id = el.getAttribute('id')
      const labelFor = id ? labels.get(id) : undefined
      const type = (el.getAttribute('type') ?? '').toLowerCase()
      const buttonVal = (type === 'submit' || type === 'button') ? el.getAttribute('value') : null
      accName = normalizeText(el.getAttribute('aria-label') ?? labelFor ?? buttonVal ?? el.getAttribute('placeholder') ?? el.getAttribute('title') ?? '')
    }

    if (!role || !accName)
      continue

    const item: NormalizedAccNameInput = {
      role,
      accName,
      selector: buildSelector(el),
      context: {
        adjacentVisibleTextNoSelf: getAdjacentTextNoSelf(el),
        urlHint,
        interactive,
        duplicateCount: 1,
        visibleLabel,
        isDownload,
      },
    }
    if (tag === 'a' && role === 'link' && el.childNodes && isCartCount(accName, urlHint)
      && el.checkVisibility?.() !== false && !isHiddenElement(el, true)
      && confirmsUnlabeledCartCount(el, {
        parent: current => current.parentElement ?? undefined,
        children: current => elementChildren(current).filter(child => typeof child === 'string' || !isHiddenElement(child, true)),
        namingText: current => current.getAttribute('aria-label') || current.getAttribute('alt') || undefined,
        dismissesCart: current => (current.getAttribute('role') ?? current.tagName).toLowerCase() === 'button'
          && isCartDismissal(exposedElementText(current)),
        exposedLinkText: () => exposedElementText(el),
        description: el.getAttribute('aria-description') || el.getAttribute('title')
          || el.getAttribute('aria-describedby') || el.getAttribute('aria-labelledby') || undefined,
        controlsPopup: hasCartPopup(el.getAttribute('aria-controls'), el.getAttribute('aria-haspopup')),
      })) {
      item.context.unlabeledCartCount = true
    }
    items.push(item)
    if (role === 'link' || role === 'heading' || role === 'button')
      linkPurposeEntries.push({ node: el, input: item })
  }

  const targetSets = new Map<string, Set<string>>()
  for (let i = 0; i < items.length; i++) {
    const item = items[i]
    if (item.role === 'link' || item.role === 'button') {
      const key = `${item.role}:${normalizeText(item.accName).toLowerCase()}`
      let targets = targetSets.get(key)
      if (!targets) {
        targets = new Set<string>()
        targetSets.set(key, targets)
      }
      targets.add(item.context.urlHint || `${item.selector ?? 'el'}@${i}:${idx}`)
    }
  }

  for (const item of items) {
    if (item.role === 'link' || item.role === 'button') {
      const key = `${item.role}:${normalizeText(item.accName).toLowerCase()}`
      item.context.duplicateCount = targetSets.get(key)?.size ?? 1
    }
  }

  attachLinkPurposeContext(linkPurposeEntries, {
    parent: node => node.parentElement ?? undefined,
    scope: node => linkPurposeScope((node.getAttribute('role') || node.tagName).toLowerCase(), node.getAttribute('style'), node.hasAttribute('inert')),
    pageUrl: root.baseURI,
    passage: {
      kind: node => elementPassageKind(node.tagName.toLowerCase(), (node.getAttribute('role') ?? '').toLowerCase(), node.getAttribute('aria-hidden') === 'true'
      || node.hasAttribute('hidden') || linkPurposeScope(node.tagName.toLowerCase(), node.getAttribute('style'), node.hasAttribute('inert')) === 'root'),
      content: elementChildren,
    },
  })
  return items
}
