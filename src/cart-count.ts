const COUNT_ONLY_RE = /^\d{1,3}$/
const CART_PATH_RE = /\/(?:cart|basket|shopping-cart|shopping-basket|shopping-bag)(?:\.php)?\/?$/i
const LOCALE_PREFIX_RE = /^\/([a-z]{2})(?:-[a-z]{2})?(?=\/)/i
const CART_WORD_RE = /\b(?:cart|basket)\b|\b(?:shopping|my|your|view|open|edit) bag\b/i
const BAG_LABEL_RE = /^bag(?:\s*\(\d+\))?$/i
const SPACE_RE = /\s+/g

const ACTIVE_POPUPS = new Set(['true', 'menu', 'listbox', 'tree', 'grid', 'dialog'])

export function isCartCount(name: string, href: string): boolean {
  if (!COUNT_ONLY_RE.test(name.normalize('NFKC').trim()) || !URL.canParse(href, 'https://relative.invalid'))
    return false
  const url = new URL(href, 'https://relative.invalid')
  const locale = LOCALE_PREFIX_RE.exec(url.pathname)?.[1]
  return (url.protocol === 'http:' || url.protocol === 'https:') && !url.hash && !url.search
    && CART_PATH_RE.test(url.pathname) && (!locale || locale.toLowerCase() === 'en')
}

export function hasCartPopup(controls: string | null | undefined, popup: string | null | undefined): boolean {
  return Boolean(controls?.trim() || ACTIVE_POPUPS.has(popup?.trim().toLowerCase() ?? ''))
}

function identifiesCart(text: string): boolean {
  const label = text.normalize('NFKC').replace(SPACE_RE, ' ').trim()
  return CART_WORD_RE.test(label) || BAG_LABEL_RE.test(label)
}

export interface CartCountEvidence<Node extends object> {
  parent: (node: Node) => Node | undefined
  children: (node: Node) => readonly (Node | string)[]
  namingText: (node: Node) => string | undefined
  description?: string
  controlsPopup: boolean
}

function cartTextInScope<Node extends object>(
  scope: Node | string,
  tree: CartCountEvidence<Node>,
): 'named' | 'absent' | 'incomplete' {
  const pending: { node: Node | string, depth: number }[] = [{ node: scope, depth: 0 }]
  let incomplete = false
  for (let visited = 0; pending.length && visited < 96; visited++) {
    const { node, depth } = pending.pop()!
    if (typeof node === 'string') {
      if (identifiesCart(node))
        return 'named'
      continue
    }

    const caption = tree.namingText(node)
    if (caption && identifiesCart(caption))
      return 'named'
    const children = tree.children(node)
    if (depth >= 7) {
      incomplete ||= children.length > 0
      continue
    }
    for (let index = children.length - 1; index >= 0; index--)
      pending.push({ node: children[index]!, depth: depth + 1 })
  }
  return incomplete || pending.length > 0 ? 'incomplete' : 'absent'
}

export function confirmsUnlabeledCartCount<Node extends object>(node: Node, tree: CartCountEvidence<Node>): boolean {
  if (tree.description?.trim() || tree.controlsPopup)
    return false

  const direct = tree.parent(node)
  if (!direct)
    return false
  const scope = tree.parent(direct) ?? direct
  if (cartTextInScope(scope, tree) !== 'absent')
    return false

  // A caption or compact cart panel may sit beside the wrapper that holds the icon.
  // A broad sibling menu does not make the link's own scope incomplete.
  const outer = tree.parent(scope)
  const siblings = outer ? tree.children(outer).filter(child => typeof child !== 'string' || child.trim()) : []
  const position = siblings.indexOf(scope)
  if (position === -1)
    return true
  const before = siblings[position - 1]
  const after = siblings[position + 1]
  return [before, after].every(sibling => sibling === undefined || cartTextInScope(sibling, tree) !== 'named')
}
