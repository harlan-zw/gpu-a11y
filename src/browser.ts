import type {
  AccNameInput,
  AsyncSemanticModel,
  AuditOptions,
  AuditOutcome,
  ModelLoadError,
  ModelMeta,
  ModelThresholds,
  PageAuditReport,
  Result,
  SemanticModel,
} from './types.ts'
import { auditBatchAsync, auditBatchWithModel, auditExtractedBatch, auditWithModel } from './auditor.ts'
import { extractFromDocument } from './dom.ts'
import { extractAllFromHtml } from './html.ts'
import { createCpuModel } from './model-cpu.ts'
import { createWebGpuModel, isWebGpuSupported } from './webgpu.ts'

export { auditBatchAsync, auditBatchWithModel, auditExtractedBatch, auditWithModel, summarizeReport } from './auditor.ts'
export {
  ACCNAME_LITE_THRESHOLDS,
  ARIA_DESCRIPTION_LITE_THRESHOLDS,
  ARIA_LABEL_LITE_THRESHOLDS,
  ARIA_LIVE_LITE_THRESHOLDS,
  auditAccNameWithModel,
  auditAriaDescriptionRules,
  auditAriaDescriptionWithModel,
  auditAriaLabelRules,
  auditAriaLabelWithModel,
  auditAriaLiveRules,
  auditAriaLiveWithModel,
  auditPageLang,
  auditPageTitle,
  detectProseLanguage,
  normalizePrimaryLang,
} from './checks/index.ts'
export type { DetectedLanguage, SupportedPageLang } from './checks/index.ts'
export { extractFromDocument } from './dom.ts'
export type { DomElementLike, DomRootLike } from './dom.ts'
export { extractCharHashes, extractRuleFeatures, fnv1a32, tokenizeWords } from './features.ts'
export { extractAllFromHtml, extractFromHtml } from './html.ts'
export { createCpuModel, decodeModelWeights, logitsToPrediction, writeV4FeatureVectors } from './model-cpu.ts'
export type { DecodedHeadWeights, DecodedWeights } from './model-cpu.ts'
export { auditRules, normalizeAccNameInput, normalizeText } from './rules.ts'
export { sha256Hex } from './sha256.ts'
export type * from './types.ts'
export {
  DEFAULT_V11_CALIBRATION,
  isEnglishText,
  logitsToV11Outcome,
  parseV11Calibration,
  serializeAccNameForV11,
  serializeAriaDescriptionForV11,
  serializeAriaLabelForV11,
  serializeAriaLiveForV11,
  serializeForV11,
  softmaxTemperature,
  V11_CLASSES,
} from './v11.ts'
export type {
  V11AuditInput,
  V11LogitsScore,
  V11LogitsScorer,
  V11ModelCalibration,
  V11ModelMeta,
  V11TaskCalibration,
} from './v11.ts'
export { attachWcag, resolveWcagReference } from './wcag.ts'
export { createWebGpuModel, isWebGpuSupported, MLP_WGSL_SHADER } from './webgpu.ts'

export interface BrowserAuditor {
  readonly backend: 'cpu'
  auditAccName: (input: AccNameInput, options?: AuditOptions) => AuditOutcome
  auditHtml: (html: string, options?: AuditOptions & { url?: string }) => PageAuditReport
  auditDocument: (root: Parameters<typeof extractFromDocument>[0], options?: AuditOptions) => PageAuditReport
}

export interface WebGpuAuditor {
  readonly backend: 'webgpu'
  auditBatch: (inputs: readonly AccNameInput[], options?: Omit<AuditOptions, 'model'>) => Promise<PageAuditReport>
  auditHtml: (html: string, options?: Omit<AuditOptions, 'model'> & { url?: string }) => Promise<PageAuditReport>
  auditDocument: (root: Parameters<typeof extractFromDocument>[0], options?: Omit<AuditOptions, 'model'>) => Promise<PageAuditReport>
  dispose: () => void
}

/** Create a synchronous CPU auditor from a pre-loaded SemanticModel. */
export function createBrowserAuditor(model: SemanticModel, defaults?: Omit<AuditOptions, 'model'>): BrowserAuditor {
  return {
    backend: 'cpu',
    auditAccName(input, options) {
      return auditWithModel(input, model, { ...defaults, ...options })
    },
    auditHtml(html, options) {
      const { url, ...auditOpts } = options ?? {}
      return auditExtractedBatch(extractAllFromHtml(html, url ? { url } : undefined), model, { ...defaults, ...auditOpts })
    },
    auditDocument(root, options) {
      return auditBatchWithModel(extractFromDocument(root), model, { ...defaults, ...options })
    },
  }
}

/** Create an async WebGPU auditor from a pre-loaded AsyncSemanticModel. */
export function createWebGpuAuditor(model: AsyncSemanticModel, defaults?: Omit<AuditOptions, 'model'>): WebGpuAuditor {
  return {
    backend: 'webgpu',
    auditBatch(inputs, options) {
      return auditBatchAsync(inputs, model, { ...defaults, ...options })
    },
    auditHtml(html, options) {
      const { url, ...auditOpts } = options ?? {}
      return auditBatchAsync(extractAllFromHtml(html, url ? { url } : undefined).accNames, model, { ...defaults, ...auditOpts })
    },
    auditDocument(root, options) {
      return auditBatchAsync(extractFromDocument(root), model, { ...defaults, ...options })
    },
    dispose() {
      model.dispose()
    },
  }
}

const TRAILING_SLASH_RE = /\/+$/

/** Fetch meta_v8.json and gpu_a11y_v8_int8.bin from a base URL in browsers or edge runtimes. */
export async function loadWeightsFromUrl(
  baseUrl: string,
  fetcher: typeof fetch = globalThis.fetch,
): Promise<Result<{ meta: ModelMeta, rawBytes: Uint8Array }, ModelLoadError>> {
  const trimmed = baseUrl.replace(TRAILING_SLASH_RE, '')
  const [metaRes, binRes] = await Promise.all([
    fetcher(`${trimmed}/meta_v8.json`),
    fetcher(`${trimmed}/gpu_a11y_v8_int8.bin`),
  ])
  if (!metaRes.ok || !binRes.ok) {
    return {
      _tag: 'Err',
      error: {
        code: 'IoError',
        message: `Failed to fetch model weights from ${trimmed} (${metaRes.status}/${binRes.status})`,
      },
    }
  }
  const [meta, buf] = await Promise.all([
    metaRes.json() as Promise<ModelMeta>,
    binRes.arrayBuffer(),
  ])
  return { _tag: 'Ok', value: { meta, rawBytes: new Uint8Array(buf) } }
}

/** Load the CPU or WebGPU model from a hosted weights URL (falls back to CPU if WebGPU is unavailable). */
export async function loadModelFromUrl(
  baseUrl: string,
  options?: { backend?: 'cpu' | 'webgpu' | 'auto', thresholds?: ModelThresholds, fetcher?: typeof fetch },
): Promise<Result<SemanticModel | AsyncSemanticModel, ModelLoadError>> {
  const loaded = await loadWeightsFromUrl(baseUrl, options?.fetcher)
  if (loaded._tag === 'Err')
    return loaded

  const backend = options?.backend ?? 'cpu'
  if (backend === 'webgpu')
    return createWebGpuModel(loaded.value.meta, loaded.value.rawBytes, options?.thresholds)

  if (backend === 'auto' && isWebGpuSupported()) {
    const gpu = await createWebGpuModel(loaded.value.meta, loaded.value.rawBytes, options?.thresholds)
    if (gpu._tag === 'Ok')
      return gpu
  }

  return createCpuModel(loaded.value.meta, loaded.value.rawBytes, options?.thresholds)
}
