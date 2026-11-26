import type { AriaLiveInput, AuditOptions, AuditOutcome, SemanticModel } from '../types.ts'
import { normalizeText } from '../rules.ts'

/** Default calibrated fail/review thresholds for the v4 `aria-live` lite specialist (89.6% recall @ 0% FPR on holdout). */
export const ARIA_LIVE_LITE_THRESHOLDS = {
  failThreshold: 0.30,
  reviewThreshold: 0.22,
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
])

const TRAILING_PUNCT_RE = /[.!…]+$/

/** Genuine error/failure/outage/expiry cues where `role="alert"` / `aria-live="assertive"` is legitimate. */
const LEGITIMATE_ALERT_RE = /\b(?:error|failed|failure|unavailable|offline|expired|expires|declined|denied|revoked|unrecognized|unable|cannot|couldn't|could not|timed out|timeout|aborted|disconnected|lost connection|critical|warning|invalid|blocked)\b/i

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

  const stripped = text.replace(TRAILING_PUNCT_RE, '').trim().toLowerCase()
  if (CONTEXT_FREE_STATUS_WORDS.has(stripped)) {
    return {
      _tag: 'Flag',
      status: 'fail',
      defect: 'context-free-status',
      confidence: 0.95,
      reason: 'Live-region announcement is a single word with no subject or context',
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
      failThreshold: options?.failThreshold ?? ARIA_LIVE_LITE_THRESHOLDS.failThreshold,
      reviewThreshold: options?.reviewThreshold ?? ARIA_LIVE_LITE_THRESHOLDS.reviewThreshold,
    },
  ).outcome

  // Guard: genuine outage/error/expiry notices with 2+ words are valid assertive alerts.
  if (outcome._tag === 'Flag' && outcome.defect === 'assertive-abuse' && LEGITIMATE_ALERT_RE.test(input.text)) {
    return {
      _tag: 'Pass',
      status: 'pass',
      defect: 'ok',
      confidence: 0.9,
      reason: 'Assertive live region reports a genuine error, outage, or expiry alert',
    }
  }

  return outcome
}
