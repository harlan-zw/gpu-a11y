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
import { auditBatchWithModel, auditWithModel } from './auditor.ts'
import { createBrowserAuditor } from './browser.ts'
import { extractFromDocument } from './dom.ts'
import { extractFromHtml } from './html.ts'
import { loadDefaultModelSync } from './node-loader.ts'

export {
  auditBatchAsync,
  auditBatchWithModel,
  auditRules,
  auditWithModel,
  createBrowserAuditor,
  createCpuModel,
  createWebGpuAuditor,
  createWebGpuModel,
  decodeModelWeights,
  extractCharHashes,
  extractFromDocument,
  extractFromHtml,
  extractRuleFeatures,
  fnv1a32,
  isWebGpuSupported,
  loadModelFromUrl,
  loadWeightsFromUrl,
  logitsToPrediction,
  MLP_WGSL_SHADER,
  normalizeAccNameInput,
  normalizeText,
  sha256Hex,
  summarizeReport,
  tokenizeWords,
  writeV4FeatureVectors,
} from './browser.ts'
export type { BrowserAuditor, DecodedHeadWeights, DecodedWeights, DomElementLike, DomRootLike, WebGpuAuditor } from './browser.ts'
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
  const model = resolveModel(options)
  if (!model)
    return { _tag: 'Pass', status: 'pass', defect: 'ok', confidence: 0.85, reason: 'Model disabled' }
  return model.predictHead(
    'aria-label',
    {
      role: input.role,
      primaryText: input.ariaLabel,
      secondaryText: input.placeholderOrHeading ?? '',
      context: { interactive: input.role === 'button' || input.role === 'link' || input.role === 'input' },
    },
    { failThreshold: options?.failThreshold, reviewThreshold: options?.reviewThreshold },
  ).outcome
}

/** Audit an `aria-describedby` or `aria-errormessage` string for label echo or vague error text (Head 2). */
export function auditAriaDescription(input: AriaDescriptionInput, options?: AuditOptions): AuditOutcome {
  const model = resolveModel(options)
  if (!model)
    return { _tag: 'Pass', status: 'pass', defect: 'ok', confidence: 0.85, reason: 'Model disabled' }
  return model.predictHead(
    'aria-description',
    {
      role: 'input',
      primaryText: input.description,
      secondaryText: input.fieldLabel,
      context: { interactive: true },
    },
    { failThreshold: options?.failThreshold, reviewThreshold: options?.reviewThreshold },
  ).outcome
}

/** Audit an `aria-live` / `role="alert"` / `role="status"` message for assertive abuse or context-free wording (Head 3). */
export function auditAriaLive(input: AriaLiveInput, options?: AuditOptions): AuditOutcome {
  const model = resolveModel(options)
  if (!model)
    return { _tag: 'Pass', status: 'pass', defect: 'ok', confidence: 0.85, reason: 'Model disabled' }
  return model.predictHead(
    'aria-live',
    {
      role: input.role ?? (input.politeness === 'assertive' ? 'alert' : 'status'),
      primaryText: input.text,
      secondaryText: input.politeness,
      context: { politeness: input.politeness, interactive: false },
    },
    { failThreshold: options?.failThreshold, reviewThreshold: options?.reviewThreshold },
  ).outcome
}

/** Audit all accessible names in an HTML string. */
export function auditHtml(html: string, options?: AuditOptions): PageAuditReport {
  return auditBatchWithModel(extractFromHtml(html), resolveModel(options), options)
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
