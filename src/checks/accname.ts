import type { AccNameInput, AuditOptions, AuditOutcome, SemanticModel } from '../types.ts'
import { auditWithModel } from '../auditor.ts'

/** Default calibrated thresholds for the `accname` lite specialist. */
export const ACCNAME_LITE_THRESHOLDS = {
  failThreshold: 0.80,
  reviewThreshold: 0.45,
} as const

/** Audit one accessible name using Layer 1 rules + `accname` specialist head. */
export function auditAccNameWithModel(
  input: AccNameInput,
  model?: SemanticModel,
  options?: AuditOptions,
): AuditOutcome {
  return auditWithModel(input, model, options)
}
