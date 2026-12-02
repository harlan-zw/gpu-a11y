import type { AriaDescriptionInput, AuditOptions, AuditOutcome, SemanticModel } from '../types.ts'
import { normalizeText } from '../rules.ts'

/** Default calibrated thresholds for the locked `aria-description` lite specialist (91.7% recall @ 0% FPR). */
export const ARIA_DESCRIPTION_LITE_THRESHOLDS = {
  failThreshold: 0.80,
  reviewThreshold: 0.45,
} as const

const VAGUE_ERROR_EXACT = new Set([
  'error',
  'invalid',
  'invalid input',
  'invalid value',
  'invalid field',
  'bad input',
  'bad value',
  'wrong',
  'wrong value',
  'wrong input',
  'failed',
  'something went wrong',
  'an error occurred',
  'an error has occurred',
  'please fix this',
  'fix this field',
  'check this field',
  'not valid',
  'unable to process',
])

const TRAILING_PUNCT_RE = /[.!]+$/
const FILLER_PREFIX_RE = /^(?:please\s+)?(?:here\s+is\s+where\s+you\s+(?:put|enter|type|write|provide)|type(?:\s+in)?|enter|input|provide|fill(?:\s+in|\s+out)?|write|put|select|choose|pick)\s+(?:your|the|a|an)?\s*/
const FILLER_SUFFIX_RE = /\s+(?:here|in\s+this\s+field|in\s+this\s+box|below)$/

/** High-precision deterministic rules for `aria-describedby` and `aria-errormessage` text (Layer 1). */
export function auditAriaDescriptionRules(input: AriaDescriptionInput): AuditOutcome {
  const desc = normalizeText(input.description)
  const label = normalizeText(input.fieldLabel)
  if (!desc) {
    return {
      _tag: 'Pass',
      status: 'pass',
      defect: 'ok',
      confidence: 0.85,
      reason: 'Empty description is outside semantic audit scope',
    }
  }

  const descLower = desc.replace(TRAILING_PUNCT_RE, '').trim().toLowerCase()
  const labelLower = label.replace(TRAILING_PUNCT_RE, '').trim().toLowerCase()

  if (VAGUE_ERROR_EXACT.has(descLower)) {
    return {
      _tag: 'Flag',
      status: 'fail',
      defect: 'vague-error-or-filler',
      confidence: 0.96,
      reason: 'Error or description is too vague to explain how to fix the field',
      ruleId: 'gpu-a11y/aria-description-vague',
      source: 'rule',
    }
  }

  const strippedFiller = descLower.replace(FILLER_PREFIX_RE, '').replace(FILLER_SUFFIX_RE, '').trim()
  if (labelLower.length >= 3 && (descLower === labelLower || (strippedFiller === labelLower && strippedFiller !== descLower))) {
    return {
      _tag: 'Flag',
      status: 'fail',
      defect: 'paraphrased-label-echo',
      confidence: 0.96,
      reason: 'Description repeats the field label without adding helpful instructions',
      ruleId: 'gpu-a11y/aria-description-echo',
      source: 'rule',
    }
  }

  return {
    _tag: 'Pass',
    status: 'pass',
    defect: 'ok',
    confidence: 0.85,
    reason: 'No deterministic aria-description rule triggered',
  }
}

/** Audit an `aria-describedby` or `aria-errormessage` string using Layer 1 rules + `aria-description` specialist head. */
export function auditAriaDescriptionWithModel(
  input: AriaDescriptionInput,
  model?: SemanticModel,
  options?: AuditOptions,
): AuditOutcome {
  const mode = options?.mode ?? 'hybrid'
  if (mode !== 'model') {
    const ruleOutcome = auditAriaDescriptionRules(input)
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
      reason: 'No model loaded; deterministic aria-description rules passed',
    }
  }

  return activeModel.predictHead(
    'aria-description',
    {
      role: 'input',
      primaryText: input.description,
      secondaryText: input.fieldLabel,
      context: { interactive: true },
    },
    {
      failThreshold: options?.failThreshold ?? (activeModel.meta.format === 'm2v-colbert-film-int8-v10' ? activeModel.meta.heads['aria-description']?.failThreshold : undefined) ?? ARIA_DESCRIPTION_LITE_THRESHOLDS.failThreshold,
      reviewThreshold: options?.reviewThreshold ?? (activeModel.meta.format === 'm2v-colbert-film-int8-v10' ? activeModel.meta.heads['aria-description']?.reviewThreshold : undefined) ?? ARIA_DESCRIPTION_LITE_THRESHOLDS.reviewThreshold,
    },
  ).outcome
}
