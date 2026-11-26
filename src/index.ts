import type { DomRootLike } from './dom.ts'
import type { AccNameInput, AuditOptions, AuditOutcome, PageAuditReport, SemanticModel } from './types.ts'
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
  writeFeatureVector,
} from './browser.ts'
export type { BrowserAuditor, DecodedWeights, DomElementLike, DomRootLike, WebGpuAuditor } from './browser.ts'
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

/** Audit one accessible name using bundled rules + 441 KB int8 CPU model. */
export function auditAccName(input: AccNameInput, options?: AuditOptions): AuditOutcome {
  return auditWithModel(input, resolveModel(options), options)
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
