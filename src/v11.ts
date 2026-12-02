import type {
  AccNameInput,
  AriaDescriptionInput,
  AriaLabelInput,
  AriaLiveInput,
  AuditOutcome,
  DefectClass,
  V4HeadName,
} from './types.ts'
import { normalizeAccNameInput } from './rules.ts'
import { attachWcag } from './wcag.ts'

/** Canonical 15-class output order matching `training/v11/train_v11_transformer.py`. */
export const V11_CLASSES: readonly DefectClass[] = [
  'ok',
  // accname (1..7)
  'filename-or-code',
  'generic-placeholder',
  'ambiguous-in-context',
  'redundant-with-context',
  'visual-not-functional',
  'ai-slop-verbose',
  'label-in-name-mismatch',
  // aria-label (8..10)
  'role-echo-in-label',
  'meaningless-landmark-or-dialog',
  'label-placeholder-contradiction',
  // aria-description (11..12)
  'paraphrased-label-echo',
  'vague-error-or-filler',
  // aria-live (13..14)
  'assertive-abuse',
  'context-free-status',
] as const

const TASK_DEFECT_INDICES: Record<V4HeadName, readonly number[]> = {
  'accname': [1, 2, 3, 4, 5, 6, 7],
  'aria-label': [8, 9, 10],
  'aria-description': [11, 12],
  'aria-live': [13, 14],
}

export interface V11TaskCalibration {
  temperature: number
  failThreshold: number
  reviewThreshold: number
}

export type V11ModelCalibration = Record<V4HeadName, V11TaskCalibration>

export interface V11ModelMeta {
  version: string
  backbone: string
  classes: DefectClass[]
  calibration: V11ModelCalibration
}

export const DEFAULT_V11_CALIBRATION: V11ModelCalibration = {
  'accname': { temperature: 1.0, failThreshold: 0.86, reviewThreshold: 0.68 },
  'aria-label': { temperature: 1.0, failThreshold: 0.82, reviewThreshold: 0.64 },
  'aria-description': { temperature: 1.0, failThreshold: 0.70, reviewThreshold: 0.52 },
  'aria-live': { temperature: 1.0, failThreshold: 0.67, reviewThreshold: 0.49 },
}

export type V11AuditInput
  = | { head: 'accname', input: AccNameInput }
    | { head: 'aria-label', input: AriaLabelInput }
    | { head: 'aria-description', input: AriaDescriptionInput }
    | { head: 'aria-live', input: AriaLiveInput }

export interface V11LogitsScore {
  /** Raw 15-class logits in `V11_CLASSES` order (before temperature scaling). */
  logits: Float32Array | readonly number[]
}

export type V11LogitsScorer = (texts: readonly string[]) => Promise<V11LogitsScore[]>

const WS_RE = /\s+/g
// eslint-disable-next-line no-control-regex
const NON_LATIN_RE = /[^\u0000-\u024F\u1E00-\u1EFF\u2000-\u206F\u2190-\u21FF\u2600-\u27BF]/g

function normV11(value: string | undefined | null): string {
  return String(value ?? '').replace(WS_RE, ' ').trim()
}

/** Return true when text is Latin-script English (matching v11 English-only training scope). */
export function isEnglishText(text: string): boolean {
  const s = normV11(text)
  if (!s)
    return true
  const matches = s.match(NON_LATIN_RE)
  if (!matches)
    return true
  return (matches.length / Math.max(1, s.length)) < 0.15
}

/** Serialize an `accname` element into the exact structured prompt expected by the v11 Transformer. */
export function serializeAccNameForV11(raw: AccNameInput): string {
  const s = normalizeAccNameInput(raw)
  const role = normV11(s.role || 'img').toLowerCase()
  const interactive = s.context.interactive
  const name = normV11(s.accName)
  const parts: string[] = [
    '[TASK] accname',
    `[ROLE] ${role}`,
    `[INT] ${interactive ? '1' : '0'}`,
    `[NAME] ${name.slice(0, 180)}`,
  ]
  const vis = normV11(s.context.visibleLabel)
  if (vis)
    parts.push(`[VIS] ${vis.slice(0, 120)}`)
  const adj = normV11(s.context.adjacentVisibleTextNoSelf)
  if (adj)
    parts.push(`[ADJ] ${adj.slice(0, 180)}`)
  const enc = normV11(s.context.enclosingText)
  const encL = enc.toLowerCase()
  const adjL = adj.toLowerCase()
  const nameL = name.toLowerCase()
  if (enc && encL !== adjL && encL !== nameL && !(adjL && encL.includes(adjL.slice(0, 60))))
    parts.push(`[ENC] ${enc.slice(0, 160)}`)
  const tbl = normV11(s.context.tableHeaders)
  if (tbl)
    parts.push(`[TBL] ${tbl.slice(0, 120)}`)
  const legend = normV11(s.context.fieldsetLegend)
  if (legend)
    parts.push(`[LEG] ${legend.slice(0, 120)}`)
  const url = normV11(s.context.urlHint)
  if (url && role !== 'button')
    parts.push(`[URL] ${url.slice(0, 120)}`)
  const dup = Math.floor(s.context.duplicateCount || 1)
  if (dup > 1)
    parts.push(`[DUP] ${Math.min(dup, 20)}`)
  if (s.context.isDownload)
    parts.push('[DL] 1')
  if (s.context.isDisclosure)
    parts.push('[DISC] 1')
  return parts.join(' ')
}

/** Serialize an `aria-label` element into the exact structured prompt expected by the v11 Transformer. */
export function serializeAriaLabelForV11(input: AriaLabelInput): string {
  const role = normV11(input.role || 'generic').toLowerCase()
  const label = normV11(input.ariaLabel)
  const ph = normV11(input.placeholderOrHeading)
  const parts: string[] = [
    '[TASK] aria-label',
    `[ROLE] ${role}`,
    `[LABEL] ${label}`,
  ]
  if (ph)
    parts.push(`[PH] ${ph.slice(0, 160)}`)
  return parts.join(' ')
}

/** Serialize an `aria-description` / `aria-errormessage` element for the v11 Transformer. */
export function serializeAriaDescriptionForV11(input: AriaDescriptionInput): string {
  const field = normV11(input.fieldLabel)
  const desc = normV11(input.description)
  const parts: string[] = ['[TASK] aria-description']
  if (field)
    parts.push(`[FIELD] ${field.slice(0, 120)}`)
  parts.push(`[DESC] ${desc.slice(0, 260)}`)
  return parts.join(' ')
}

/** Serialize an `aria-live` / `role="alert"` / `role="status"` element for the v11 Transformer. */
export function serializeAriaLiveForV11(input: AriaLiveInput): string {
  const role = normV11(input.role || 'status').toLowerCase()
  const pol = normV11(input.politeness || (role === 'alert' ? 'assertive' : 'polite')).toLowerCase()
  const txt = normV11(input.text)
  return `[TASK] aria-live [ROLE] ${role} [POL] ${pol} [TEXT] ${txt.slice(0, 260)}`
}

/** Canonical serializer dispatching any of the 4 audit heads to its v11 structured prompt. */
export function serializeForV11(item: V11AuditInput): string {
  switch (item.head) {
    case 'accname':
      return serializeAccNameForV11(item.input)
    case 'aria-label':
      return serializeAriaLabelForV11(item.input)
    case 'aria-description':
      return serializeAriaDescriptionForV11(item.input)
    case 'aria-live':
      return serializeAriaLiveForV11(item.input)
  }
}

function describeV11Defect(defect: Exclude<DefectClass, 'ok'>): string {
  switch (defect) {
    case 'filename-or-code':
      return 'Accessible name looks like a filename, URL, template leak, or code identifier'
    case 'generic-placeholder':
      return 'Accessible name uses generic placeholder wording'
    case 'ambiguous-in-context':
      return 'Accessible name is ambiguous or lacks purpose in context'
    case 'redundant-with-context':
      return 'Accessible name repeats adjacent visible text'
    case 'visual-not-functional':
      return 'Accessible name describes visual appearance instead of function'
    case 'ai-slop-verbose':
      return 'Alt text is overly verbose or formulaic'
    case 'label-in-name-mismatch':
      return 'Accessible name does not contain its visible label text'
    case 'role-echo-in-label':
      return 'aria-label repeats the element ARIA role'
    case 'meaningless-landmark-or-dialog':
      return 'Landmark or dialog aria-label uses a generic container name'
    case 'label-placeholder-contradiction':
      return 'Input aria-label contradicts its placeholder'
    case 'paraphrased-label-echo':
      return 'Description repeats the field label without adding guidance'
    case 'vague-error-or-filler':
      return 'Error or description is too vague to help fix the issue'
    case 'assertive-abuse':
      return 'Non-urgent update uses an assertive live region or alert role'
    case 'context-free-status':
      return 'Status message is too terse to understand without visual context'
  }
}

export function softmaxTemperature(logits: Float32Array | readonly number[], temperature: number): Float32Array {
  const t = Math.max(temperature, 1e-6)
  const n = logits.length
  const probs = new Float32Array(n)
  let maxVal = -Infinity
  for (let i = 0; i < n; i++) {
    const scaled = logits[i] / t
    if (scaled > maxVal)
      maxVal = scaled
  }
  let sum = 0
  for (let i = 0; i < n; i++) {
    const e = Math.exp((logits[i] / t) - maxVal)
    probs[i] = e
    sum += e
  }
  const inv = sum > 0 ? 1 / sum : 1 / Math.max(1, n)
  for (let i = 0; i < n; i++)
    probs[i] *= inv
  return probs
}

/**
 * Convert raw 15-class v11 Transformer logits into a calibrated consumer `AuditOutcome`
 * with W3C WCAG 2.2 metadata attached.
 */
export function logitsToV11Outcome(
  head: V4HeadName,
  logits: Float32Array | readonly number[],
  calibration: V11TaskCalibration,
  overrides?: { failThreshold?: number, reviewThreshold?: number },
): { outcome: AuditOutcome, failProb: number, probs: Float32Array } {
  const probs = softmaxTemperature(logits, calibration.temperature)
  const failProb = Math.max(0, Math.min(1, 1 - (probs[0] ?? 0)))
  const failTh = overrides?.failThreshold ?? calibration.failThreshold
  const reviewTh = overrides?.reviewThreshold ?? calibration.reviewThreshold

  const taskIndices = TASK_DEFECT_INDICES[head]
  let bestIdx = taskIndices[0]
  let bestProb = -1
  for (const idx of taskIndices) {
    const p = probs[idx] ?? 0
    if (p > bestProb) {
      bestProb = p
      bestIdx = idx
    }
  }
  const defect = V11_CLASSES[bestIdx] as Exclude<DefectClass, 'ok'>

  if (failProb >= failTh) {
    return {
      failProb,
      probs,
      outcome: attachWcag({
        _tag: 'Flag',
        status: 'fail',
        defect,
        confidence: failProb,
        reason: describeV11Defect(defect),
        ruleId: `gpu-a11y/v11-${defect}`,
        source: 'model',
      }),
    }
  }
  if (failProb >= reviewTh) {
    return {
      failProb,
      probs,
      outcome: attachWcag({
        _tag: 'Flag',
        status: 'review',
        defect,
        confidence: failProb,
        reason: `Review suggested: ${describeV11Defect(defect)}`,
        ruleId: `gpu-a11y/v11-${defect}`,
        source: 'model',
      }),
    }
  }
  return {
    failProb,
    probs,
    outcome: {
      _tag: 'Pass',
      status: 'pass',
      defect: 'ok',
      confidence: 1 - failProb,
      reason: 'Passed v11 unified semantic accessibility model',
    },
  }
}

/** Parse and validate `gpu_a11y_v11_meta.json` calibration payload cleanly at the boundary. */
export function parseV11Calibration(raw: unknown): V11ModelCalibration {
  if (!raw || typeof raw !== 'object')
    return DEFAULT_V11_CALIBRATION
  const cal = (raw as { calibration?: unknown }).calibration
  if (!cal || typeof cal !== 'object')
    return DEFAULT_V11_CALIBRATION
  const rec = cal as Record<string, Partial<V11TaskCalibration> | undefined>
  const pick = (head: V4HeadName): V11TaskCalibration => {
    const item = rec[head]
    const fallback = DEFAULT_V11_CALIBRATION[head]
    return {
      temperature: typeof item?.temperature === 'number' && Number.isFinite(item.temperature) ? item.temperature : fallback.temperature,
      failThreshold: typeof item?.failThreshold === 'number' && Number.isFinite(item.failThreshold) ? item.failThreshold : fallback.failThreshold,
      reviewThreshold: typeof item?.reviewThreshold === 'number' && Number.isFinite(item.reviewThreshold) ? item.reviewThreshold : fallback.reviewThreshold,
    }
  }
  return {
    'accname': pick('accname'),
    'aria-label': pick('aria-label'),
    'aria-description': pick('aria-description'),
    'aria-live': pick('aria-live'),
  }
}
