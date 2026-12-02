import type { AriaLabelInput, AuditOptions, AuditOutcome, SemanticModel } from '../types.ts'
import { normalizeText } from '../rules.ts'

/** Default calibrated thresholds for the `aria-label` lite specialist (100% R @ 0% FPR on holdout, tightened against real-web FPs). */
export const ARIA_LABEL_LITE_THRESHOLDS = {
  failThreshold: 0.90,
  reviewThreshold: 0.65,
} as const

type FieldSlotType
  = | 'email'
    | 'phone'
    | 'date'
    | 'url'
    | 'search'
    | 'address'
    | 'postal'
    | 'person_name'
    | 'password'
    | 'token'
    | 'card'
    | 'currency'
    | 'quantity'
    | 'coupon'
    | 'tax_id'
    | 'notes'

const MEANINGLESS_BY_ROLE: Record<string, Set<string>> = {
  dialog: new Set(['modal', 'dialog', 'popup', 'popover', 'window', 'overlay', 'drawer', 'lightbox']),
  alertdialog: new Set(['modal', 'dialog', 'popup', 'alert', 'alert modal', 'alert dialog', 'overlay']),
  section: new Set(['section', 'region', 'content', 'content area', 'container', 'panel', 'wrapper', 'area', 'main region']),
  region: new Set(['section', 'region', 'content', 'content area', 'container', 'panel', 'wrapper', 'area', 'main region']),
  aside: new Set(['aside', 'sidebar', 'left sidebar', 'right sidebar', 'complementary', 'side panel']),
  complementary: new Set(['aside', 'sidebar', 'left sidebar', 'right sidebar', 'complementary', 'side panel']),
  nav: new Set(['nav', 'navigation', 'links', 'menu', 'navbar', 'navigation bar', 'navigation menu']),
  navigation: new Set(['nav', 'navigation', 'links', 'menu', 'navbar', 'navigation bar', 'navigation menu']),
}

const NUMBERED_GENERIC_CONTAINER_RE = /^(?:section|region|panel|container|dialog|modal|sidebar|area)\s+\d+$/

/** Role-echo suffixes: screen readers already append the ARIA role after the label. */
const ROLE_ECHO_SUFFIX_RE: Record<string, RegExp> = {
  nav: /\b(?:navigation(?:\s+menu|\s+bar)?|navbar|nav)$/,
  navigation: /\b(?:navigation(?:\s+menu|\s+bar)?|navbar|nav)$/,
  button: /\b(?:button|btn)$/,
  link: /\b(?:hyperlink|link)$/,
  table: /\b(?:table|grid)$/,
  dialog: /\b(?:dialog|modal|popup)$/,
  alertdialog: /\b(?:dialog|modal|popup)$/,
}
const EMBEDDED_URL_RE = /\bhttps?:\/\/\S+|(?:%[0-9a-f]{2}){2,}/i
const LEADING_URL_RE = /^https?:\/\//i
const EMBEDDED_CODE_ID_RE = /\b[a-z]{2,}_\w+\b/i

const SEARCH_LEAD_RE = /^(?:search|filter|find)\b/
const EMAIL_VALUE_RE = /@|\bemail(?:\s+address)?\b/
const PHONE_VALUE_RE = /\b(?:phone|telephone|mobile|tel)\b|\+?\d[\d\s()-]{6,}\d/
const DATE_VALUE_RE = /\b(?:yyyy[-/]mm[-/]dd|mm[-/]dd[-/]yyyy|dd[-/]mm[-/]yyyy|mm\/yy|date\s+of\s+birth|birth\s*date|start\s+date|end\s+date|due\s+date|expiry\s+date)\b/
const URL_VALUE_RE = /^https?:\/\/|\b(?:website|url|endpoint|webhook|homepage|domain)\b/
const ADDRESS_VALUE_RE = /\b(?:\d+\s+[a-z]+\s+(?:street|st|avenue|ave|road|rd|blvd|lane|ln|drive|dr)|billing\s+address|shipping\s+address|street\s+address|mailing\s+address)\b/
const POSTAL_VALUE_RE = /\b(?:postal\s+code|zip\s+code|postcode|city\s+or\s+postal)\b/
const PERSON_NAME_RE = /\b(?:first\s+name|last\s+name|full\s+name|given\s+name|family\s+name|your\s+name|project\s+name|repo(?:sitory)?\s+name|app\s+name|workspace\s+name|team\s+name)\b/
const PASSWORD_RE = /\b(?:password|passphrase|passcode)\b/
const TOKEN_RE = /\b(?:api\s+(?:key|token|secret)|access\s+token|secret\s+key|bearer\s+token)\b/
const CARD_RE = /\b(?:credit\s+card|card\s+number|debit\s+card|cvv|cvc)\b/
const CURRENCY_RE = /\b(?:dollar\s+amount|usd|eur|price|amount\s+in)\b/
const QUANTITY_RE = /\b(?:quantity|qty|item\s+count)\b/
const COUPON_RE = /\b(?:coupon|promo\s+code|voucher|discount\s+code)\b/
const TAX_ID_RE = /\b(?:tax\s+id|vat\s+(?:id|number)|ein|ssn|abn)\b/
const NOTES_RE = /\b(?:shipping\s+notes|delivery\s+notes|order\s+notes|comments)\b/
const USERNAME_RE = /\b(?:username|github\s+username|handle)\b/

function inferSlotType(text: string): FieldSlotType | undefined {
  const lower = text.toLowerCase()
  if (SEARCH_LEAD_RE.test(lower))
    return 'search'
  if (TOKEN_RE.test(lower))
    return 'token'
  if (CARD_RE.test(lower))
    return 'card'
  if (TAX_ID_RE.test(lower))
    return 'tax_id'
  if (COUPON_RE.test(lower))
    return 'coupon'
  if (PASSWORD_RE.test(lower))
    return 'password'
  if (DATE_VALUE_RE.test(lower))
    return 'date'
  if (EMAIL_VALUE_RE.test(lower))
    return 'email'
  if (PHONE_VALUE_RE.test(lower))
    return 'phone'
  if (URL_VALUE_RE.test(lower))
    return 'url'
  if (POSTAL_VALUE_RE.test(lower))
    return 'postal'
  if (ADDRESS_VALUE_RE.test(lower))
    return 'address'
  if (PERSON_NAME_RE.test(lower))
    return 'person_name'
  if (CURRENCY_RE.test(lower))
    return 'currency'
  if (QUANTITY_RE.test(lower))
    return 'quantity'
  if (NOTES_RE.test(lower))
    return 'notes'
  if (USERNAME_RE.test(lower))
    return 'person_name'
  return undefined
}

const COMPATIBLE_SLOT_PAIRS = new Set([
  'address:postal',
  'postal:address',
  'password:token',
  'token:password',
  'search:url',
  'search:email',
  'search:person_name',
  'search:address',
  'search:postal',
  'search:date',
  'search:notes',
])

const PERSONAL_INPUT_PLACEHOLDER_RE = /^(?:enter|type|input|provide)\s+your\b/i

/** High-precision deterministic rules for `aria-label` defects (Layer 1). */
export function auditAriaLabelRules(input: AriaLabelInput): AuditOutcome {
  const label = normalizeText(input.ariaLabel)
  if (!label) {
    return {
      _tag: 'Pass',
      status: 'pass',
      defect: 'ok',
      confidence: 0.85,
      reason: 'Empty aria-label is outside semantic audit scope',
    }
  }

  const role = (input.role || '').toLowerCase()
  const lower = label.toLowerCase()

  // 1. Meaningless generic container/dialog landmark names.
  const genericSet = MEANINGLESS_BY_ROLE[role]
  if (genericSet && (genericSet.has(lower) || NUMBERED_GENERIC_CONTAINER_RE.test(lower))) {
    return {
      _tag: 'Flag',
      status: 'fail',
      defect: 'meaningless-landmark-or-dialog',
      confidence: 0.96,
      reason: 'Landmark or dialog aria-label uses a generic container name',
      ruleId: 'gpu-a11y/aria-label-meaningless',
      source: 'rule',
    }
  }

  // 2. Role-echo suffix (e.g. role="nav" with "Main navigation", role="button" with "Submit button").
  const echoRe = ROLE_ECHO_SUFFIX_RE[role]
  if (echoRe && echoRe.test(lower)) {
    return {
      _tag: 'Flag',
      status: 'fail',
      defect: 'role-echo-in-label',
      confidence: 0.95,
      reason: 'aria-label redundantly repeats the element ARIA role',
      ruleId: 'gpu-a11y/aria-label-role-echo',
      source: 'rule',
    }
  }

  // 2b. Leaked raw URL or internal code identifier inside aria-label (allow URLs inside long descriptive sentences such as screenshot alt text).
  const wordCount = label.split(' ').length
  const hasLeakedUrl = EMBEDDED_URL_RE.test(label) && (wordCount <= 8 || LEADING_URL_RE.test(label))
  if (hasLeakedUrl || EMBEDDED_CODE_ID_RE.test(label)) {
    return {
      _tag: 'Flag',
      status: 'fail',
      defect: 'meaningless-landmark-or-dialog',
      confidence: 0.95,
      reason: 'aria-label leaks a raw URL or internal code identifier',
      ruleId: 'gpu-a11y/aria-label-code-leak',
      source: 'rule',
    }
  }

  // 3. Semantic slot-type contradiction between input aria-label and placeholder.
  const placeholder = normalizeText(input.placeholderOrHeading ?? '')
  if ((role === 'input' || role === 'textbox' || role === 'searchbox') && placeholder) {
    const labelSlot = inferSlotType(label)
    const placeholderSlot = inferSlotType(placeholder)
    if (labelSlot && placeholderSlot && labelSlot !== placeholderSlot) {
      const pairKey = `${labelSlot}:${placeholderSlot}`
      const isPersonalSearchMismatch = labelSlot === 'search' && PERSONAL_INPUT_PLACEHOLDER_RE.test(placeholder)
      if (!COMPATIBLE_SLOT_PAIRS.has(pairKey) || isPersonalSearchMismatch) {
        return {
          _tag: 'Flag',
          status: 'fail',
          defect: 'label-placeholder-contradiction',
          confidence: 0.95,
          reason: `Input aria-label (${labelSlot}) contradicts its placeholder (${placeholderSlot})`,
          ruleId: 'gpu-a11y/aria-label-contradiction',
          source: 'rule',
        }
      }
    }
  }

  return {
    _tag: 'Pass',
    status: 'pass',
    defect: 'ok',
    confidence: 0.85,
    reason: 'No deterministic aria-label rule triggered',
  }
}

const VALID_NAV_LANDMARK_NAMES = new Set([
  'main',
  'primary',
  'secondary',
  'utility',
  'footer',
  'breadcrumb',
  'breadcrumbs',
  'pagination',
])

/** Audit an `aria-label` using Layer 1 rules + `aria-label` specialist head. */
export function auditAriaLabelWithModel(
  input: AriaLabelInput,
  model?: SemanticModel,
  options?: AuditOptions,
): AuditOutcome {
  const mode = options?.mode ?? 'hybrid'
  if (mode !== 'model') {
    const ruleOutcome = auditAriaLabelRules(input)
    if (ruleOutcome._tag === 'Flag' || mode === 'rules')
      return ruleOutcome
  }

  const activeModel = options?.model ?? model
  if (!activeModel) {
    return {
      _tag: 'Pass',
      status: 'pass',
      defect: 'ok',
      confidence: 0.85,
      reason: 'No model loaded; deterministic aria-label rules passed',
    }
  }

  const outcome = activeModel.predictHead(
    'aria-label',
    {
      role: input.role,
      primaryText: input.ariaLabel,
      secondaryText: input.placeholderOrHeading ?? '',
      context: { interactive: input.role === 'button' || input.role === 'link' || input.role === 'input' },
    },
    {
      failThreshold: options?.failThreshold ?? (activeModel.meta.format === 'm2v-colbert-film-int8-v10' ? activeModel.meta.heads['aria-label']?.failThreshold : undefined) ?? ARIA_LABEL_LITE_THRESHOLDS.failThreshold,
      reviewThreshold: options?.reviewThreshold ?? (activeModel.meta.format === 'm2v-colbert-film-int8-v10' ? activeModel.meta.heads['aria-label']?.reviewThreshold : undefined) ?? ARIA_LABEL_LITE_THRESHOLDS.reviewThreshold,
    },
  ).outcome

  const role = (input.role || '').toLowerCase()
  const labelLower = normalizeText(input.ariaLabel).toLowerCase()
  const phLower = normalizeText(input.placeholderOrHeading ?? '').toLowerCase()

  // Guard: W3C APG recommends concise `<nav aria-label="Main">` / "Primary" / "Breadcrumbs" without repeating "navigation".
  if (
    outcome._tag === 'Flag'
    && (outcome.defect === 'meaningless-landmark-or-dialog' || outcome.defect === 'role-echo-in-label')
    && (role === 'nav' || role === 'navigation')
    && VALID_NAV_LANDMARK_NAMES.has(labelLower)
  ) {
    return {
      _tag: 'Pass',
      status: 'pass',
      defect: 'ok',
      confidence: 0.9,
      reason: 'Concise navigation landmark name follows W3C APG guidance',
    }
  }

  // Guard: placeholder that directly contains the field label (e.g. "Alias" / "Enter alias") is never a contradiction.
  if (
    outcome._tag === 'Flag'
    && outcome.defect === 'label-placeholder-contradiction'
    && labelLower.length >= 3
    && phLower.includes(labelLower)
  ) {
    return {
      _tag: 'Pass',
      status: 'pass',
      defect: 'ok',
      confidence: 0.9,
      reason: 'Placeholder directly matches the field aria-label',
    }
  }

  return outcome
}
