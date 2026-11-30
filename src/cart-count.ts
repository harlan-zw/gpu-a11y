const COUNT_ONLY_RE = /^\d{1,3}$/
const CART_PATH_RE = /\/(?:cart|basket|shopping-cart|shopping-basket|shopping-bag)(?:\.php)?\/?$/i
const LOCALE_PREFIX_RE = /^\/([a-z]{2})(?:-[a-z]{2})?(?=\/)/i
const CART_WORD_RE = /\b(?:cart|basket)\b|\b(?:shopping|my|your|view|open|edit) bag\b/i
const BAG_LABEL_RE = /^bag(?:\s*\(\d+\))?$/i
const CLOSE_CART_RE = /^close (?:your |shopping )?(?:cart|basket|bag)$/i
const SPACE_RE = /\s+/g

const ACTIVE_POPUPS = new Set(['true', 'menu', 'listbox', 'tree', 'grid', 'dialog'])

function isCountText(text: string): boolean {
  return COUNT_ONLY_RE.test(text.normalize('NFKC').trim())
}

export function isCartCount(name: string, href: string): boolean {
  if (!isCountText(name) || !URL.canParse(href, 'https://relative.invalid'))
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

export function isCartDismissal(name: string | null | undefined): boolean {
  return CLOSE_CART_RE.test(name?.replace(SPACE_RE, ' ').trim() ?? '')
}

export interface CartCountEvidence<Node extends object> {
  parent: (node: Node) => Node | undefined
  children: (node: Node) => readonly (Node | string)[]
  namingText: (node: Node) => string | undefined
  dismissesCart: (node: Node) => boolean
  exposedLinkText?: () => string
  description?: string
  controlsPopup: boolean
}

function cartTextInScope<Node extends object>(
  scope: Node | string,
  tree: CartCountEvidence<Node>,
  skipSeparatePanel = false,
): 'named' | 'absent' | 'incomplete' {
  const pending: { node: Node | string, depth: number }[] = [{ node: scope, depth: 0 }]
  let incomplete = false
  let named = false
  let hasDismissal = false
  for (let visited = 0; pending.length && visited < 96; visited++) {
    const { node, depth } = pending.pop()!
    const caption = typeof node === 'string' ? node : tree.namingText(node)
    if (caption && identifiesCart(caption)) {
      if (!skipSeparatePanel || depth <= 2)
        return 'named'
      named = true
    }
    if (typeof node === 'string')
      continue
    // Keep close captions. A deeper branch with its own Close Cart button is a separate panel.
    if (skipSeparatePanel && depth > 2)
      hasDismissal ||= tree.dismissesCart(node)
    const children = tree.children(node)
    if (depth >= 7) {
      incomplete ||= children.length > 0
      continue
    }
    for (let index = children.length - 1; index >= 0; index--)
      pending.push({ node: children[index]!, depth: depth + 1 })
  }
  if (named && !hasDismissal)
    return 'named'
  return incomplete || pending.length > 0 ? 'incomplete' : 'absent'
}

function adjacentBranches<Node extends object>(
  node: Node,
  parent: Node,
  tree: CartCountEvidence<Node>,
): (Node | string)[] | undefined {
  const siblings = tree.children(parent).filter(child => typeof child !== 'string' || child.trim())
  const position = siblings.indexOf(node)
  return position < 0 ? undefined : siblings.slice(Math.max(position - 1, 0), position + 2).filter(sibling => sibling !== node)
}

export function confirmsUnlabeledCartCount<Node extends object>(node: Node, tree: CartCountEvidence<Node>): boolean {
  if (tree.description?.trim() || tree.controlsPopup)
    return false

  const direct = tree.parent(node)
  if (!direct)
    return false
  const scope = tree.parent(direct) ?? direct
  const evidence = cartTextInScope(scope, tree)
  if (evidence === 'named')
    return false
  if (evidence === 'incomplete') {
    // A large menu can exhaust the search before it reaches the cart link.
    // Require a complete scan of the link's own wrapper and check its adjacent captions.
    const exposedText = tree.exposedLinkText?.()
    const branches = adjacentBranches(direct, scope, tree)
    if ((exposedText !== undefined && !isCountText(exposedText))
      || !branches || cartTextInScope(direct, tree) !== 'absent'
      || branches.some(branch => cartTextInScope(branch, tree, true) === 'named')) {
      return false
    }
  }

  // A caption or compact cart panel may sit beside the wrapper that holds the icon.
  // A broad sibling menu does not make the link's own scope incomplete.
  const outer = tree.parent(scope)
  return !outer || !adjacentBranches(scope, outer, tree)?.some(branch => cartTextInScope(branch, tree) === 'named')
}
