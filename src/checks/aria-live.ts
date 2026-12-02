import type { AriaLiveInput, AuditOptions, AuditOutcome, SemanticModel } from '../types.ts'
import { normalizeText } from '../rules.ts'

/** Default calibrated fail/review thresholds for the `aria-live` lite specialist. */
export const ARIA_LIVE_LITE_THRESHOLDS = {
  failThreshold: 0.72,
  reviewThreshold: 0.58,
} as const

/** Terse single-word or bare-verb status updates that make no sense without visual context (WCAG 4.1.3). */
const CONTEXT_FREE_STATUS_WORDS = new Set([
  'done',
  'updated',
  'ready',
  'added',
  'cleared',
  'saved',
  'ok',
  'okay',
  'success',
  'succeeded',
  'loaded',
  'sent',
  'copied',
  'removed',
  'deleted',
  'changed',
  'complete',
  'completed',
  'finished',
  'failed',
  'error',
  'warning',
  'applied',
  'submitted',
  'synced',
  'published',
  'archived',
  'restored',
  'cancelled',
  'canceled',
  'reload',
  'refresh',
])

const LEADING_SYMBOL_RE = /^[^\p{L}\p{N}]+/u
const TRAILING_PUNCT_RE = /[.!…]+$/
const BARE_NUMBER_RE = /^\d+(?:[.,]\d+)?%?$/
const WS_SPLIT_RE = /\s+/

/** Genuine error/failure/outage/expiry cues where `role="alert"` / `aria-live="assertive"` is legitimate. */
const LEGITIMATE_ALERT_RE = /\b(?:error|failed|failure|unavailable|offline|expired|expires|declined|denied|revoked|unrecognized|unable|cannot|couldn't|could not|does not match|rate limit|quota|timed out|timeout|aborted|disconnected|lost connection|critical|warning|invalid|blocked|went wrong|try again|please enter|valid|required|not available|not found|must be|too short|too long|already exists|incorrect|missing)\b/i

/** Generic fillers/pronouns that do NOT supply a concrete subject in terse polite status updates. */
const VAGUE_STATUS_SUBJECTS = new Set([
  'please',
  'now',
  'just',
  'successfully',
  'loading',
  'saving',
  'updating',
  'processing',
  'working',
  'waiting',
  'item',
  'items',
  'status',
  'state',
  'update',
  'updated',
  'saved',
  'done',
  'complete',
  'completed',
  'something',
  'nothing',
  'there',
  'here',
  'it',
  'this',
  'that',
  'all',
  'changes',
  'action',
  'operation',
  'request',
])

/** High-precision deterministic rules for `aria-live` announcements (Layer 1). */
export function auditAriaLiveRules(input: AriaLiveInput): AuditOutcome {
  const text = normalizeText(input.text)
  if (!text) {
    return {
      _tag: 'Pass',
      status: 'pass',
      defect: 'ok',
      confidence: 0.85,
      reason: 'Empty live region text is outside semantic audit scope',
    }
  }

  const stripped = text.replace(LEADING_SYMBOL_RE, '').replace(TRAILING_PUNCT_RE, '').trim().toLowerCase()
  if (CONTEXT_FREE_STATUS_WORDS.has(stripped) || BARE_NUMBER_RE.test(stripped)) {
    return {
      _tag: 'Flag',
      status: 'fail',
      defect: 'context-free-status',
      confidence: 0.95,
      reason: 'Live-region announcement is a bare word or number with no subject or context',
      ruleId: 'gpu-a11y/aria-live-context-free',
      source: 'rule',
    }
  }

  return {
    _tag: 'Pass',
    status: 'pass',
    defect: 'ok',
    confidence: 0.85,
    reason: 'No deterministic aria-live rule triggered',
  }
}

/** Audit an `aria-live` / `role="alert"` / `role="status"` announcement using Layer 1 rules + calibrated `aria-live` specialist head. */
export function auditAriaLiveWithModel(
  input: AriaLiveInput,
  model?: SemanticModel,
  options?: AuditOptions,
): AuditOutcome {
  const mode = options?.mode ?? 'hybrid'
  if (mode !== 'model') {
    const ruleOutcome = auditAriaLiveRules(input)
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
      reason: 'No model loaded; deterministic aria-live rules passed',
    }
  }

  const outcome = activeModel.predictHead(
    'aria-live',
    {
      role: input.role ?? (input.politeness === 'assertive' ? 'alert' : 'status'),
      primaryText: input.text,
      secondaryText: input.politeness,
      context: { politeness: input.politeness, interactive: false },
    },
    {
      failThreshold: options?.failThreshold ?? (activeModel.meta.format === 'm2v-colbert-film-int8-v10' ? activeModel.meta.heads['aria-live']?.failThreshold : undefined) ?? ARIA_LIVE_LITE_THRESHOLDS.failThreshold,
      reviewThreshold: options?.reviewThreshold ?? (activeModel.meta.format === 'm2v-colbert-film-int8-v10' ? activeModel.meta.heads['aria-live']?.reviewThreshold : undefined) ?? ARIA_LIVE_LITE_THRESHOLDS.reviewThreshold,
    },
  ).outcome

  // Guard: genuine multi-word error/outage/expiry notices are valid alerts (never assertive-abuse or context-free-status).
  const wordCount = normalizeText(input.text).split(WS_SPLIT_RE).length
  if (outcome._tag === 'Flag' && input.politeness === 'assertive' && wordCount >= 2 && LEGITIMATE_ALERT_RE.test(input.text)) {
    return {
      _tag: 'Pass',
      status: 'pass',
      defect: 'ok',
      confidence: 0.9,
      reason: 'Assertive live region reports a genuine error, outage, or expiry alert',
    }
  }

  // Guard: polite live regions cannot commit assertive-abuse.
  if (outcome._tag === 'Flag' && outcome.defect === 'assertive-abuse' && input.politeness !== 'assertive') {
    return {
      _tag: 'Pass',
      status: 'pass',
      defect: 'ok',
      confidence: 0.9,
      reason: 'Polite live region does not interrupt screen-reader output',
    }
  }

  // Guard: multi-word polite announcements with a concrete subject (e.g. "Link copied", "Image 1 out of 1.") are valid polite status updates.
  const normWords = normalizeText(input.text).split(WS_SPLIT_RE)
  const firstWord = (normWords[0] ?? '').replace(LEADING_SYMBOL_RE, '').replace(TRAILING_PUNCT_RE, '').toLowerCase()
  const hasConcreteSubject = Boolean(firstWord) && !VAGUE_STATUS_SUBJECTS.has(firstWord) && !CONTEXT_FREE_STATUS_WORDS.has(firstWord)
  if (
    outcome._tag === 'Flag'
    && outcome.defect === 'context-free-status'
    && input.politeness === 'polite'
    && wordCount >= 2
    && (outcome.confidence < 0.92 || hasConcreteSubject)
  ) {
    return {
      _tag: 'Pass',
      status: 'pass',
      defect: 'ok',
      confidence: 0.9,
      reason: 'Polite multi-word live region includes subject context',
    }
  }

  return outcome
}
