import type { AccNameInput, AuditOutcome, ElementRole, WcagReference } from './types.ts'
import { auditWithModel } from './auditor.ts'
import { auditAriaDescriptionWithModel } from './checks/aria-description.ts'
import { auditAriaLabelWithModel } from './checks/aria-label.ts'
import { auditAriaLiveWithModel } from './checks/aria-live.ts'
import { loadDefaultModelSync } from './node-loader.ts'
import { normalizeText } from './rules.ts'
import { attachWcag } from './wcag.ts'

export interface SemanticAccNameRuleOptions {
  /** Override ML fail threshold (default 0.85). */
  failThreshold?: number
  /** Override ML review threshold (default 0.60). */
  reviewThreshold?: number
  /** Report low-confidence `review` items in addition to `fail` defects (default false). */
  includeReview?: boolean
  /** Audit mode: hybrid (default), rules, or model. */
  mode?: 'hybrid' | 'rules' | 'model'
  /** Conformance filter: 'a' (Level A), 'aa' (Level A + AA), or 'all' (default, includes best-practice). */
  level?: 'a' | 'aa' | 'all'
}

export interface AstNode {
  type: string
  parent?: AstNode
  [key: string]: any
}

export interface RuleContextLike {
  options?: unknown[]
  sourceCode?: {
    parserServices?: {
      defineTemplateBodyVisitor?: (
        templateVisitor: Record<string, (node: AstNode) => void>,
        scriptVisitor?: Record<string, (node: AstNode) => void>,
      ) => Record<string, (node: AstNode) => void>
    }
  }
  report: (descriptor: {
    node: AstNode
    messageId: string
    data?: Record<string, string>
  }) => void
}

const IMG_COMPONENTS = new Set(['img', 'nuxtimg', 'nuxtpicture', 'image'])
const LINK_COMPONENTS = new Set(['a', 'nuxtlink', 'routerlink', 'link', 'ulink'])
const BUTTON_COMPONENTS = new Set(['button', 'ubutton'])
const HEADING_TAGS = new Set(['h1', 'h2', 'h3', 'h4', 'h5', 'h6'])
const INPUT_TAGS = new Set(['input', 'textarea', 'select'])

function resolveRole(rawTag: string, roleAttr?: string): ElementRole | undefined {
  const role = roleAttr?.toLowerCase()
  if (role === 'presentation' || role === 'none')
    return undefined
  const tag = rawTag.toLowerCase()
  if (IMG_COMPONENTS.has(tag) || (tag === 'svg' && role === 'img'))
    return 'img'
  if (BUTTON_COMPONENTS.has(tag) || role === 'button')
    return 'button'
  if (LINK_COMPONENTS.has(tag) || role === 'link')
    return 'link'
  if (HEADING_TAGS.has(tag) || role === 'heading')
    return 'heading'
  if (INPUT_TAGS.has(tag))
    return 'input'
  return undefined
}

function getJsxTagName(opening: AstNode): string {
  const name = opening.name
  if (!name)
    return ''
  if (name.type === 'JSXIdentifier')
    return String(name.name)
  if (name.type === 'JSXMemberExpression')
    return `${name.object?.name ?? ''}.${name.property?.name ?? ''}`
  return ''
}

function getStaticJsxExpression(expr: AstNode | undefined): string | undefined {
  if (!expr)
    return undefined
  if (expr.type === 'Literal' && typeof expr.value === 'string')
    return expr.value
  if (expr.type === 'TemplateLiteral' && Array.isArray(expr.expressions) && expr.expressions.length === 0)
    return expr.quasis?.[0]?.value?.cooked ?? ''
  return undefined
}

function getJsxAttr(opening: AstNode, attrName: string): { present: boolean, value?: string } {
  const attrs: AstNode[] = opening.attributes ?? []
  for (const attr of attrs) {
    if (attr.type !== 'JSXAttribute' || attr.name?.type !== 'JSXIdentifier')
      continue
    if (attr.name.name.toLowerCase() !== attrName.toLowerCase())
      continue
    if (!attr.value)
      return { present: true, value: '' }
    if (attr.value.type === 'Literal' && typeof attr.value.value === 'string')
      return { present: true, value: attr.value.value }
    if (attr.value.type === 'JSXExpressionContainer')
      return { present: true, value: getStaticJsxExpression(attr.value.expression) }
    return { present: true, value: undefined }
  }
  return { present: false }
}

interface CollectedText {
  text: string
  hasDynamic: boolean
}

const RESPONSIVE_OR_HIDDEN_CLASS_RE = /(?:^|\s)(?:hidden|sr-only|visually-hidden|(?:sm|md|lg|xl|2xl):hidden)(?:\s|$)/

function hasVueConditionalDirective(node: AstNode): boolean {
  const attrs: AstNode[] = node.startTag?.attributes ?? []
  return attrs.some(a => a.directive && (a.key?.name?.name === 'if' || a.key?.name?.name === 'else-if' || a.key?.name?.name === 'else' || a.key?.name?.name === 'show'))
}

function collectJsxText(node: AstNode | undefined, exclude?: AstNode): CollectedText {
  if (!node || node === exclude)
    return { text: '', hasDynamic: false }
  if (node.type === 'JSXText')
    return { text: normalizeText(String(node.value ?? '')), hasDynamic: false }
  if (node.type === 'JSXExpressionContainer') {
    const staticVal = getStaticJsxExpression(node.expression)
    if (staticVal !== undefined)
      return { text: normalizeText(staticVal), hasDynamic: false }
    if (node.expression?.type === 'JSXEmptyExpression')
      return { text: '', hasDynamic: false }
    return { text: '', hasDynamic: true }
  }
  if (node.type === 'JSXElement') {
    const opening = node.openingElement
    if (opening && (getJsxAttr(opening, 'aria-hidden').value === 'true' || getJsxAttr(opening, 'hidden').present))
      return { text: '', hasDynamic: false }
    const cls = opening ? (getJsxAttr(opening, 'className').value ?? getJsxAttr(opening, 'class').value ?? '') : ''
    if (cls && RESPONSIVE_OR_HIDDEN_CLASS_RE.test(cls))
      return { text: '', hasDynamic: true }
  }
  if (node.type === 'JSXElement' || node.type === 'JSXFragment') {
    const parts: string[] = []
    let hasDynamic = false
    for (const child of (node.children ?? []) as AstNode[]) {
      if (child === exclude)
        continue
      const res = collectJsxText(child, exclude)
      if (res.hasDynamic)
        hasDynamic = true
      if (res.text)
        parts.push(res.text)
    }
    return { text: normalizeText(parts.join(' ')), hasDynamic }
  }
  return { text: '', hasDynamic: false }
}

function hasInteractiveJsxAncestor(jsxElement: AstNode): boolean {
  let cur = jsxElement.parent
  while (cur) {
    if (cur.type === 'JSXElement') {
      const tag = getJsxTagName(cur.openingElement).toLowerCase()
      const role = getJsxAttr(cur.openingElement, 'role').value?.toLowerCase()
      if (LINK_COMPONENTS.has(tag) || BUTTON_COMPONENTS.has(tag) || role === 'link' || role === 'button')
        return true
    }
    cur = cur.parent
  }
  return false
}

function getVueAttr(node: AstNode, attrName: string): { present: boolean, value?: string } {
  const attrs: AstNode[] = node.startTag?.attributes ?? []
  for (const attr of attrs) {
    if (!attr.directive && attr.key?.name?.toLowerCase() === attrName.toLowerCase()) {
      return { present: true, value: attr.value?.value ?? '' }
    }
    if (attr.directive && attr.key?.name?.name === 'bind' && attr.key?.argument?.name?.toLowerCase() === attrName.toLowerCase()) {
      return { present: true, value: getStaticJsxExpression(attr.value?.expression) }
    }
  }
  return { present: false }
}

function collectVueText(node: AstNode | undefined, exclude?: AstNode): CollectedText {
  if (!node || node === exclude)
    return { text: '', hasDynamic: false }
  if (node.type === 'VText')
    return { text: normalizeText(String(node.value ?? '')), hasDynamic: false }
  if (node.type === 'VExpressionContainer') {
    const staticVal = getStaticJsxExpression(node.expression)
    if (staticVal !== undefined)
      return { text: normalizeText(staticVal), hasDynamic: false }
    return { text: '', hasDynamic: true }
  }
  if (node.type === 'VElement') {
    if (getVueAttr(node, 'aria-hidden').value === 'true' || getVueAttr(node, 'hidden').present)
      return { text: '', hasDynamic: false }
    const cls = getVueAttr(node, 'class').value ?? ''
    if ((cls && RESPONSIVE_OR_HIDDEN_CLASS_RE.test(cls)) || hasVueConditionalDirective(node))
      return { text: '', hasDynamic: true }
    const parts: string[] = []
    let hasDynamic = false
    for (const child of (node.children ?? []) as AstNode[]) {
      if (child === exclude)
        continue
      const res = collectVueText(child, exclude)
      if (res.hasDynamic)
        hasDynamic = true
      if (res.text)
        parts.push(res.text)
    }
    return { text: normalizeText(parts.join(' ')), hasDynamic }
  }
  return { text: '', hasDynamic: false }
}

function hasInteractiveVueAncestor(vElement: AstNode): boolean {
  let cur = vElement.parent
  while (cur) {
    if (cur.type === 'VElement') {
      const tag = String(cur.rawName ?? cur.name ?? '').toLowerCase()
      const role = getVueAttr(cur, 'role').value?.toLowerCase()
      if (LINK_COMPONENTS.has(tag) || BUTTON_COMPONENTS.has(tag) || role === 'link' || role === 'button')
        return true
    }
    cur = cur.parent
  }
  return false
}

export const semanticAccNameRule = {
  meta: {
    type: 'problem' as const,
    docs: {
      description: 'Detect low-quality, redundant, or visual-not-functional accessible names with rules + 441 KB int8 model',
    },
    schema: [
      {
        type: 'object',
        properties: {
          failThreshold: { type: 'number', minimum: 0, maximum: 1 },
          reviewThreshold: { type: 'number', minimum: 0, maximum: 1 },
          includeReview: { type: 'boolean' },
          mode: { type: 'string', enum: ['hybrid', 'rules', 'model'] },
          level: { type: 'string', enum: ['a', 'aa', 'all'] },
        },
        additionalProperties: false,
      },
    ],
    messages: {
      semanticDefect: 'Semantic a11y ({{defect}}, {{confidence}}%, {{wcag}}): "{{accName}}": {{reason}}',
    },
  },

  create(context: RuleContextLike): Record<string, (node: AstNode) => void> {
    const opts = (context.options?.[0] ?? {}) as SemanticAccNameRuleOptions
    const loaded = opts.mode === 'rules' ? undefined : loadDefaultModelSync()
    const model = loaded && loaded._tag === 'Ok' ? loaded.value : undefined

    function reportIfDefect(node: AstNode, input: AccNameInput): void {
      if (!normalizeText(input.accName))
        return
      const outcome = auditWithModel(input, model, {
        mode: opts.mode ?? 'hybrid',
        failThreshold: opts.failThreshold,
        reviewThreshold: opts.reviewThreshold,
      })
      reportOutcome(context, node, input.accName, outcome, Boolean(opts.includeReview), opts.level ?? 'all')
    }

    const jsxVisitor: Record<string, (node: AstNode) => void> = {
      JSXOpeningElement(opening: AstNode) {
        if (getJsxAttr(opening, 'aria-hidden').value === 'true')
          return

        const rawTag = getJsxTagName(opening)
        const role = resolveRole(rawTag, getJsxAttr(opening, 'role').value)
        if (!role)
          return

        const element = opening.parent?.type === 'JSXElement' ? opening.parent : undefined
        const ariaLabel = getJsxAttr(opening, 'aria-label').value
        const alt = getJsxAttr(opening, 'alt').value
        const title = getJsxAttr(opening, 'title').value
        const collected = element ? collectJsxText(element) : { text: '', hasDynamic: false }
        const visibleText = collected.hasDynamic ? '' : collected.text

        let accName = ''
        let visibleLabel: string | undefined
        if (role === 'img') {
          accName = ariaLabel ?? alt ?? title ?? ''
        }
        else if (role === 'link' || role === 'button') {
          if (ariaLabel) {
            accName = ariaLabel
            if (visibleText)
              visibleLabel = visibleText
          }
          else if (collected.hasDynamic) {
            return
          }
          else if (visibleText) {
            accName = visibleText
          }
          else {
            accName = title ?? ''
          }
        }
        else if (role === 'heading') {
          if (!ariaLabel && collected.hasDynamic)
            return
          accName = ariaLabel ?? visibleText
        }
        else if (role === 'input') {
          if (getJsxAttr(opening, 'type').value === 'hidden')
            return
          accName = ariaLabel ?? getJsxAttr(opening, 'placeholder').value ?? title ?? ''
        }

        if (!accName)
          return

        const parentEl = element?.parent?.type === 'JSXElement' ? element.parent : undefined
        const adjacent = parentEl ? collectJsxText(parentEl, element).text : ''
        const interactive = role === 'link' || role === 'button' || (element ? hasInteractiveJsxAncestor(element) : false)
        const urlHint = getJsxAttr(opening, 'src').value ?? getJsxAttr(opening, 'href').value ?? getJsxAttr(opening, 'to').value ?? ''
        const isDownload = getJsxAttr(opening, 'download').present
        const isDisclosure = role === 'button' && (getJsxAttr(opening, 'aria-expanded').present || getJsxAttr(opening, 'aria-haspopup').present)

        reportIfDefect(opening, {
          role,
          accName,
          context: {
            adjacentVisibleTextNoSelf: adjacent,
            urlHint,
            interactive,
            duplicateCount: 1,
            visibleLabel,
            isDownload,
            isDisclosure: isDisclosure || undefined,
          },
        })
      },
    }

    const defineTemplateBodyVisitor = context.sourceCode?.parserServices?.defineTemplateBodyVisitor
    // Guard for Oxlint: Oxlint passes an empty parserServices object on non-Vue and Vue files.
    if (typeof defineTemplateBodyVisitor !== 'function')
      return jsxVisitor

    const vueVisitor: Record<string, (node: AstNode) => void> = {
      VElement(node: AstNode) {
        if (getVueAttr(node, 'aria-hidden').value === 'true')
          return

        const rawTag = String(node.rawName ?? node.name ?? '')
        const role = resolveRole(rawTag, getVueAttr(node, 'role').value)
        if (!role)
          return

        const ariaLabel = getVueAttr(node, 'aria-label').value
        const alt = getVueAttr(node, 'alt').value
        const title = getVueAttr(node, 'title').value
        const collected = collectVueText(node)
        const visibleText = collected.hasDynamic ? '' : collected.text

        let accName = ''
        let visibleLabel: string | undefined
        if (role === 'img') {
          accName = ariaLabel ?? alt ?? title ?? ''
        }
        else if (role === 'link' || role === 'button') {
          if (ariaLabel) {
            accName = ariaLabel
            if (visibleText)
              visibleLabel = visibleText
          }
          else if (collected.hasDynamic) {
            return
          }
          else if (visibleText) {
            accName = visibleText
          }
          else {
            accName = title ?? ''
          }
        }
        else if (role === 'heading') {
          if (!ariaLabel && collected.hasDynamic)
            return
          accName = ariaLabel ?? visibleText
        }
        else if (role === 'input') {
          if (getVueAttr(node, 'type').value === 'hidden')
            return
          accName = ariaLabel ?? getVueAttr(node, 'placeholder').value ?? title ?? ''
        }

        if (!accName)
          return

        const parentEl = node.parent?.type === 'VElement' ? node.parent : undefined
        const adjacent = parentEl ? collectVueText(parentEl, node).text : ''
        const interactive = role === 'link' || role === 'button' || hasInteractiveVueAncestor(node)
        const urlHint = getVueAttr(node, 'src').value ?? getVueAttr(node, 'href').value ?? getVueAttr(node, 'to').value ?? ''
        const isDownload = getVueAttr(node, 'download').present
        const isDisclosure = role === 'button' && (getVueAttr(node, 'aria-expanded').present || getVueAttr(node, 'aria-haspopup').present)

        reportIfDefect(node.startTag ?? node, {
          role,
          accName,
          context: {
            adjacentVisibleTextNoSelf: adjacent,
            urlHint,
            interactive,
            duplicateCount: 1,
            visibleLabel,
            isDownload,
            isDisclosure: isDisclosure || undefined,
          },
        })
      },
    }

    return defineTemplateBodyVisitor(vueVisitor, jsxVisitor)
  },
}

const ARIA_LABEL_ESLINT_ROLES = new Set([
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

const SHARED_RULE_SCHEMA = [
  {
    type: 'object',
    properties: {
      failThreshold: { type: 'number', minimum: 0, maximum: 1 },
      reviewThreshold: { type: 'number', minimum: 0, maximum: 1 },
      includeReview: { type: 'boolean' },
      mode: { type: 'string', enum: ['hybrid', 'rules', 'model'] },
      level: { type: 'string', enum: ['a', 'aa', 'all'] },
    },
    additionalProperties: false,
  },
]

function matchesWcagLevel(wcag: WcagReference | undefined, level: 'a' | 'aa' | 'all'): boolean {
  if (level === 'all')
    return true
  if (level === 'a')
    return wcag?.level === 'A'
  return wcag?.level === 'A' || wcag?.level === 'AA'
}

function formatWcagShort(wcag: WcagReference | undefined): string {
  if (!wcag)
    return 'WAI best-practice'
  return wcag.sc ? `WCAG ${wcag.sc} Level ${wcag.level} ${wcag.url}` : `${wcag.title} ${wcag.url}`
}

function resolveAriaLabelEslintRole(rawTag: string, roleAttr?: string): string | undefined {
  const role = roleAttr?.toLowerCase()
  if (role === 'presentation' || role === 'none')
    return undefined
  if (role && ARIA_LABEL_ESLINT_ROLES.has(role))
    return role
  const tag = rawTag.toLowerCase()
  if (INPUT_TAGS.has(tag))
    return 'input'
  if (LINK_COMPONENTS.has(tag))
    return 'link'
  if (BUTTON_COMPONENTS.has(tag))
    return 'button'
  if (ARIA_LABEL_ESLINT_ROLES.has(tag))
    return tag
  return undefined
}

function reportOutcome(
  context: RuleContextLike,
  node: AstNode,
  label: string,
  rawOutcome: AuditOutcome,
  includeReview: boolean,
  level: 'a' | 'aa' | 'all' = 'all',
): void {
  const outcome = attachWcag(rawOutcome)
  if (outcome._tag !== 'Flag')
    return
  if (outcome.status === 'review' && !includeReview)
    return
  if (!matchesWcagLevel(outcome.wcag, level))
    return
  context.report({
    node,
    messageId: 'semanticDefect',
    data: {
      defect: outcome.defect,
      confidence: String(Math.round(outcome.confidence * 100)),
      wcag: formatWcagShort(outcome.wcag),
      accName: normalizeText(label).slice(0, 80),
      reason: outcome.reason,
    },
  })
}

export const ariaLabelRule = {
  meta: {
    type: 'problem' as const,
    docs: {
      description: 'Detect role-echo, generic landmark/dialog names, and placeholder contradictions in aria-label',
    },
    schema: SHARED_RULE_SCHEMA,
    messages: {
      semanticDefect: 'Semantic aria-label ({{defect}}, {{confidence}}%, {{wcag}}): "{{accName}}": {{reason}}',
    },
  },

  create(context: RuleContextLike): Record<string, (node: AstNode) => void> {
    const opts = (context.options?.[0] ?? {}) as SemanticAccNameRuleOptions
    const loaded = opts.mode === 'rules' ? undefined : loadDefaultModelSync()
    const model = loaded && loaded._tag === 'Ok' ? loaded.value : undefined

    const jsxVisitor: Record<string, (node: AstNode) => void> = {
      JSXOpeningElement(opening: AstNode) {
        if (getJsxAttr(opening, 'aria-hidden').value === 'true')
          return
        const ariaLabel = getJsxAttr(opening, 'aria-label').value
        if (!ariaLabel || !normalizeText(ariaLabel))
          return
        const role = resolveAriaLabelEslintRole(getJsxTagName(opening), getJsxAttr(opening, 'role').value)
        if (!role)
          return
        const placeholder = getJsxAttr(opening, 'placeholder').value
        const outcome = auditAriaLabelWithModel(
          { role, ariaLabel, placeholderOrHeading: placeholder },
          model,
          { mode: opts.mode ?? 'hybrid', failThreshold: opts.failThreshold, reviewThreshold: opts.reviewThreshold },
        )
        reportOutcome(context, opening, ariaLabel, outcome, Boolean(opts.includeReview), opts.level ?? 'all')
      },
    }

    const defineTemplateBodyVisitor = context.sourceCode?.parserServices?.defineTemplateBodyVisitor
    if (typeof defineTemplateBodyVisitor !== 'function')
      return jsxVisitor

    const vueVisitor: Record<string, (node: AstNode) => void> = {
      VElement(node: AstNode) {
        if (getVueAttr(node, 'aria-hidden').value === 'true')
          return
        const ariaLabel = getVueAttr(node, 'aria-label').value
        if (!ariaLabel || !normalizeText(ariaLabel))
          return
        const role = resolveAriaLabelEslintRole(String(node.rawName ?? node.name ?? ''), getVueAttr(node, 'role').value)
        if (!role)
          return
        const placeholder = getVueAttr(node, 'placeholder').value
        const outcome = auditAriaLabelWithModel(
          { role, ariaLabel, placeholderOrHeading: placeholder },
          model,
          { mode: opts.mode ?? 'hybrid', failThreshold: opts.failThreshold, reviewThreshold: opts.reviewThreshold },
        )
        reportOutcome(context, node.startTag ?? node, ariaLabel, outcome, Boolean(opts.includeReview), opts.level ?? 'all')
      },
    }

    return defineTemplateBodyVisitor(vueVisitor, jsxVisitor)
  },
}

export const ariaDescriptionRule = {
  meta: {
    type: 'problem' as const,
    docs: {
      description: 'Detect paraphrased label echoes and vague errors in aria-description',
    },
    schema: SHARED_RULE_SCHEMA,
    messages: {
      semanticDefect: 'Semantic aria-description ({{defect}}, {{confidence}}%, {{wcag}}): "{{accName}}": {{reason}}',
    },
  },

  create(context: RuleContextLike): Record<string, (node: AstNode) => void> {
    const opts = (context.options?.[0] ?? {}) as SemanticAccNameRuleOptions
    const loaded = opts.mode === 'rules' ? undefined : loadDefaultModelSync()
    const model = loaded && loaded._tag === 'Ok' ? loaded.value : undefined

    const jsxVisitor: Record<string, (node: AstNode) => void> = {
      JSXOpeningElement(opening: AstNode) {
        const desc = getJsxAttr(opening, 'aria-description').value
        if (!desc || !normalizeText(desc))
          return
        const fieldLabel = getJsxAttr(opening, 'aria-label').value ?? getJsxAttr(opening, 'placeholder').value ?? ''
        const outcome = auditAriaDescriptionWithModel(
          { description: desc, fieldLabel },
          model,
          { mode: opts.mode ?? 'hybrid', failThreshold: opts.failThreshold, reviewThreshold: opts.reviewThreshold },
        )
        reportOutcome(context, opening, desc, outcome, Boolean(opts.includeReview), opts.level ?? 'all')
      },
    }

    const defineTemplateBodyVisitor = context.sourceCode?.parserServices?.defineTemplateBodyVisitor
    if (typeof defineTemplateBodyVisitor !== 'function')
      return jsxVisitor

    const vueVisitor: Record<string, (node: AstNode) => void> = {
      VElement(node: AstNode) {
        const desc = getVueAttr(node, 'aria-description').value
        if (!desc || !normalizeText(desc))
          return
        const fieldLabel = getVueAttr(node, 'aria-label').value ?? getVueAttr(node, 'placeholder').value ?? ''
        const outcome = auditAriaDescriptionWithModel(
          { description: desc, fieldLabel },
          model,
          { mode: opts.mode ?? 'hybrid', failThreshold: opts.failThreshold, reviewThreshold: opts.reviewThreshold },
        )
        reportOutcome(context, node.startTag ?? node, desc, outcome, Boolean(opts.includeReview), opts.level ?? 'all')
      },
    }

    return defineTemplateBodyVisitor(vueVisitor, jsxVisitor)
  },
}

export const ariaLiveRule = {
  meta: {
    type: 'problem' as const,
    docs: {
      description: 'Detect assertive live-region abuse and context-free status announcements',
    },
    schema: SHARED_RULE_SCHEMA,
    messages: {
      semanticDefect: 'Semantic aria-live ({{defect}}, {{confidence}}%, {{wcag}}): "{{accName}}": {{reason}}',
    },
  },

  create(context: RuleContextLike): Record<string, (node: AstNode) => void> {
    const opts = (context.options?.[0] ?? {}) as SemanticAccNameRuleOptions
    const loaded = opts.mode === 'rules' ? undefined : loadDefaultModelSync()
    const model = loaded && loaded._tag === 'Ok' ? loaded.value : undefined

    const jsxVisitor: Record<string, (node: AstNode) => void> = {
      JSXOpeningElement(opening: AstNode) {
        if (getJsxAttr(opening, 'aria-hidden').value === 'true')
          return
        const liveAttr = (getJsxAttr(opening, 'aria-live').value ?? '').toLowerCase()
        const roleAttr = (getJsxAttr(opening, 'role').value ?? '').toLowerCase()
        if (liveAttr !== 'polite' && liveAttr !== 'assertive' && roleAttr !== 'alert' && roleAttr !== 'status')
          return
        const titleProp = getJsxAttr(opening, 'title')
        const descProp = getJsxAttr(opening, 'description')
        if ((titleProp.present && titleProp.value === undefined) || (descProp.present && descProp.value === undefined))
          return
        const element = opening.parent?.type === 'JSXElement' ? opening.parent : undefined
        const collected = element ? collectJsxText(element) : { text: '', hasDynamic: false }
        if (collected.hasDynamic)
          return
        const combinedText = normalizeText([titleProp.value ?? '', descProp.value ?? '', collected.text].filter(Boolean).join(' '))
        if (!combinedText)
          return
        const politeness: 'polite' | 'assertive' = liveAttr === 'assertive' || (liveAttr !== 'polite' && roleAttr === 'alert')
          ? 'assertive'
          : 'polite'
        const outcome = auditAriaLiveWithModel(
          { text: combinedText, politeness, role: roleAttr || undefined },
          model,
          { mode: opts.mode ?? 'hybrid', failThreshold: opts.failThreshold, reviewThreshold: opts.reviewThreshold },
        )
        reportOutcome(context, opening, combinedText, outcome, Boolean(opts.includeReview), opts.level ?? 'all')
      },
    }

    const defineTemplateBodyVisitor = context.sourceCode?.parserServices?.defineTemplateBodyVisitor
    if (typeof defineTemplateBodyVisitor !== 'function')
      return jsxVisitor

    const vueVisitor: Record<string, (node: AstNode) => void> = {
      VElement(node: AstNode) {
        if (getVueAttr(node, 'aria-hidden').value === 'true')
          return
        const liveAttr = (getVueAttr(node, 'aria-live').value ?? '').toLowerCase()
        const roleAttr = (getVueAttr(node, 'role').value ?? '').toLowerCase()
        if (liveAttr !== 'polite' && liveAttr !== 'assertive' && roleAttr !== 'alert' && roleAttr !== 'status')
          return
        const titleProp = getVueAttr(node, 'title')
        const descProp = getVueAttr(node, 'description')
        if ((titleProp.present && titleProp.value === undefined) || (descProp.present && descProp.value === undefined))
          return
        const collected = collectVueText(node)
        if (collected.hasDynamic)
          return
        const combinedText = normalizeText([titleProp.value ?? '', descProp.value ?? '', collected.text].filter(Boolean).join(' '))
        if (!combinedText)
          return
        const politeness: 'polite' | 'assertive' = liveAttr === 'assertive' || (liveAttr !== 'polite' && roleAttr === 'alert')
          ? 'assertive'
          : 'polite'
        const outcome = auditAriaLiveWithModel(
          { text: combinedText, politeness, role: roleAttr || undefined },
          model,
          { mode: opts.mode ?? 'hybrid', failThreshold: opts.failThreshold, reviewThreshold: opts.reviewThreshold },
        )
        reportOutcome(context, node.startTag ?? node, combinedText, outcome, Boolean(opts.includeReview), opts.level ?? 'all')
      },
    }

    return defineTemplateBodyVisitor(vueVisitor, jsxVisitor)
  },
}
