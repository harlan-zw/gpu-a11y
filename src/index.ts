import type { DomRootLike } from './dom.ts'
import type {
  AccNameInput,
  AriaDescriptionInput,
  AriaLabelInput,
  AriaLiveInput,
  AuditOptions,
  AuditOutcome,
  PageAuditReport,
  SemanticModel,
} from './types.ts'
import { auditBatchWithModel, auditExtractedBatch, auditWithModel } from './auditor.ts'
import { createBrowserAuditor } from './browser.ts'
import { auditAriaDescriptionWithModel } from './checks/aria-description.ts'
import { auditAriaLabelWithModel } from './checks/aria-label.ts'
import { auditAriaLiveWithModel } from './checks/aria-live.ts'
import { extractFromDocument } from './dom.ts'
import { extractAllFromHtml } from './html.ts'
import { loadDefaultModelSync } from './node-loader.ts'

export {
  ACCNAME_LITE_THRESHOLDS,
  ARIA_DESCRIPTION_LITE_THRESHOLDS,
  ARIA_LABEL_LITE_THRESHOLDS,
  ARIA_LIVE_LITE_THRESHOLDS,
  attachWcag,
  auditAccNameWithModel,
  auditAriaDescriptionRules,
  auditAriaDescriptionWithModel,
  auditAriaLabelRules,
  auditAriaLabelWithModel,
  auditAriaLiveRules,
  auditAriaLiveWithModel,
  auditBatchAsync,
  auditBatchWithModel,
  auditExtractedBatch,
  auditPageLang,
  auditPageTitle,
  auditRules,
  auditWithModel,
  createBrowserAuditor,
  createCpuModel,
  createWebGpuAuditor,
  createWebGpuModel,
  decodeModelWeights,
  DEFAULT_V11_CALIBRATION,
  detectProseLanguage,
  extractAllFromHtml,
  extractCharHashes,
  extractFromDocument,
  extractFromHtml,
  extractRuleFeatures,
  fnv1a32,
  isEnglishText,
  isWebGpuSupported,
  loadModelFromUrl,
  loadWeightsFromUrl,
  logitsToPrediction,
  logitsToV11Outcome,
  MLP_WGSL_SHADER,
  normalizeAccNameInput,
  normalizePrimaryLang,
  normalizeText,
  parseV11Calibration,
  resolveWcagReference,
  serializeAccNameForV11,
  serializeAriaDescriptionForV11,
  serializeAriaLabelForV11,
  serializeAriaLiveForV11,
  serializeForV11,
  sha256Hex,
  softmaxTemperature,
  summarizeReport,
  tokenizeWords,
  V11_CLASSES,
  writeV4FeatureVectors,
} from './browser.ts'
export type {
  BrowserAuditor,
  DecodedHeadWeights,
  DecodedWeights,
  DetectedLanguage,
  DomElementLike,
  DomRootLike,
  SupportedPageLang,
  V11AuditInput,
  V11LogitsScore,
  V11LogitsScorer,
  V11ModelCalibration,
  V11ModelMeta,
  V11TaskCalibration,
  WebGpuAuditor,
} from './browser.ts'
export { loadDefaultModelSync, loadModelFromDir } from './node-loader.ts'
export type * from './types.ts'

function resolveModel(options?: AuditOptions): SemanticModel | undefined {
  if (options?.mode === 'rules')
    return undefined
  if (options?.model)
    return options.model
  const loaded = loadDefaultModelSync()
  if (loaded._tag === 'Err')
    throw new Error(`gpu-a11y: ${loaded.error.code}: ${loaded.error.message}`)
  return loaded.value
}

/** Audit one accessible name using deterministic rules + v4 `accname` head. */
export function auditAccName(input: AccNameInput, options?: AuditOptions): AuditOutcome {
  return auditWithModel(input, resolveModel(options), options)
}

/** Audit an `aria-label` for role-echo, meaningless landmark/dialog names, or placeholder contradiction (Head 1). */
export function auditAriaLabel(input: AriaLabelInput, options?: AuditOptions): AuditOutcome {
  return auditAriaLabelWithModel(input, resolveModel(options), options)
}

/** Audit an `aria-describedby` or `aria-errormessage` string for label echo or vague error text (Head 2). */
export function auditAriaDescription(input: AriaDescriptionInput, options?: AuditOptions): AuditOutcome {
  return auditAriaDescriptionWithModel(input, resolveModel(options), options)
}

/** Audit an `aria-live` / `role="alert"` / `role="status"` message for assertive abuse or context-free wording (Head 3). */
export function auditAriaLive(input: AriaLiveInput, options?: AuditOptions): AuditOutcome {
  return auditAriaLiveWithModel(input, resolveModel(options), options)
}

/** Audit all 4 semantic ARIA checks (`accname`, `aria-label`, `aria-description`, `aria-live`) in an HTML string. */
export function auditHtml(html: string, options?: AuditOptions): PageAuditReport {
  return auditExtractedBatch(extractAllFromHtml(html, { url: options?.url }), resolveModel(options), options)
}

/** Audit all accessible names in a live DOM Document or Element. */
export function auditDocument(root: DomRootLike, options?: AuditOptions): PageAuditReport {
  return auditBatchWithModel(extractFromDocument(root), resolveModel(options), options)
}

/** Create a reusable synchronous CPU auditor pre-configured with options. */
export function createAuditor(options?: AuditOptions): ReturnType<typeof createBrowserAuditor> {
  const model = resolveModel(options)
  if (!model) {
    const loaded = loadDefaultModelSync()
    if (loaded._tag === 'Err')
      throw new Error(`gpu-a11y: ${loaded.error.code}: ${loaded.error.message}`)
    return createBrowserAuditor(loaded.value, options)
  }
  return createBrowserAuditor(model, options)
}
