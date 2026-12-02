import type { PlaywrightPageLike } from './chrome.ts'
import type {
  AccNameInput,
  AriaLabelInput,
  AuditOptions,
  AuditOutcome,
  ElementAuditEntry,
  ExtractedAuditBatch,
  PageAuditReport,
  SemanticModel,
  V4HeadName,
} from './types.ts'
import type {
  V11LogitsScore,
  V11LogitsScorer,
  V11ModelCalibration,
} from './v11.ts'
import { existsSync, readFileSync } from 'node:fs'
import { basename, dirname, join, resolve } from 'node:path'
import { applyLinkPurposeEvidence, auditExtractedBatch, summarizeReport } from './auditor.ts'
import { auditAriaDescriptionRules, auditAriaDescriptionWithModel } from './checks/aria-description.ts'
import { auditAriaLabelRules, auditAriaLabelWithModel } from './checks/aria-label.ts'
import { auditAriaLiveRules, auditAriaLiveWithModel } from './checks/aria-live.ts'
import { auditPageLang } from './checks/page-lang.ts'
import { auditPageTitle } from './checks/page-title.ts'
import { extractFromChromeCdp } from './chrome.ts'
import {
  DEEP_ACCNAME_MANIFEST,
  downloadDeepModel,
  getDefaultDeepCacheDir,
  resolveDeepModelLocation,
  verifyDeepModelDir,
} from './deep-manifest.ts'
import { extractAllFromHtml } from './html.ts'
import { loadDefaultModelSync } from './node-loader.ts'
import { auditRules, normalizeAccNameInput, normalizeText } from './rules.ts'
import {
  DEFAULT_V11_CALIBRATION,
  isEnglishText,
  logitsToV11Outcome,
  parseV11Calibration,
  serializeAccNameForV11,
  serializeAriaDescriptionForV11,
  serializeAriaLabelForV11,
  serializeAriaLiveForV11,
  serializeForV11,
  V11_CLASSES,
} from './v11.ts'

export interface DeepSpecialistScore {
  failProb: number
  defect?: Exclude<AuditOutcome['defect'], 'ok'>
  reason?: string
}

export type DeepTextScorer = (texts: readonly string[]) => Promise<DeepSpecialistScore[]>

export interface DeepAuditorOptions {
  /** Explicit local directory or Hugging Face model ID for `accname-deep` (also reads `GPU_A11Y_MODEL_PATH`). */
  accNameModel?: string
  /** Alias for `accNameModel` when pointing at a local air-gapped ONNX directory. */
  modelPath?: string
  /** Optional model ID or local directory for `aria-label-deep` (defaults to `lite` specialist which already hits 100% @ 0% FPR on holdout). */
  ariaLabelModel?: string
  /** Preferred execution device for `@huggingface/transformers` (`'webgpu'` | `'wasm'` | `'cpu'` | `'auto'`). */
  device?: 'webgpu' | 'wasm' | 'cpu' | 'auto'
  /** ONNX weight dtype (`'q4'` | `'q8'` | `'fp16'` | `'fp32'`). Defaults to `'fp16'` on `'webgpu'` and `'q8'` on CPU/WASM. */
  dtype?: 'q4' | 'q8' | 'fp16' | 'fp32'
  /** Automatically download & SHA-256-verify pinned deep weights into `~/.cache/gpu-a11y/<rev>/` when not cached. */
  autoDownload?: boolean
  /** Override base URL when `autoDownload` fetches pinned deep weights. */
  baseUrl?: string
  /** Override cache directory when resolving or downloading pinned deep weights. */
  cacheDir?: string
  /** Calibrated fail threshold for `accname-deep` (default `0.50`, tuned for <= 2.5% FPR). */
  failThreshold?: number
  /** Review threshold for `accname-deep` (default `0.35`). */
  reviewThreshold?: number
  /** Explicit `lite` CPU model used for already-solved specialists (`aria-description`, `aria-live`, and `aria-label` fallback). */
  liteModel?: SemanticModel
  /** Optional custom batch scorer for testing or custom runtimes (bypasses `@huggingface/transformers`). */
  accNameScorer?: DeepTextScorer
  /** Optional custom batch scorer for `aria-label-deep`. */
  ariaLabelScorer?: DeepTextScorer
  /** Which checks to run (default: all 4). */
  checks?: readonly V4HeadName[]
}

export interface DeepAuditor {
  readonly backend: 'webgpu' | 'cpu'
  auditBatch: (batch: ExtractedAuditBatch, options?: Pick<AuditOptions, 'checks' | 'failThreshold' | 'reviewThreshold'>) => Promise<PageAuditReport>
  auditHtml: (html: string, options?: Pick<AuditOptions, 'checks' | 'failThreshold' | 'reviewThreshold'>) => Promise<PageAuditReport>
  auditPage: (page: PlaywrightPageLike, options?: Pick<AuditOptions, 'checks' | 'failThreshold' | 'reviewThreshold'>) => Promise<PageAuditReport>
}

const ALL_CHECKS: readonly V4HeadName[] = ['accname', 'aria-label', 'aria-description', 'aria-live']

/**
 * Canonical structured prompt serializer shared between `training/v5/train_accname_deep.py`
 * and the browser/Node WebGPU ONNX inference runtime.
 */
export function serializeAccNameForDeep(raw: AccNameInput): string {
  const s = normalizeAccNameInput(raw)
  const parts: string[] = [
    `[ROLE] ${s.role}`,
    `[INTERACTIVE] ${s.context.interactive ? '1' : '0'}`,
    `[NAME] ${normalizeText(s.accName)}`,
  ]
  if (s.context.visibleLabel)
    parts.push(`[VISIBLE] ${normalizeText(s.context.visibleLabel)}`)
  if (s.context.tableHeaders)
    parts.push(`[TBL] ${normalizeText(s.context.tableHeaders)}`)
  if (s.context.fieldsetLegend)
    parts.push(`[LEGEND] ${normalizeText(s.context.fieldsetLegend)}`)
  const ctxText = normalizeText(s.context.enclosingText || s.context.adjacentVisibleTextNoSelf || '')
  if (ctxText)
    parts.push(`[CTX] ${ctxText.slice(0, 220)}`)
  if (s.context.urlHint && s.role !== 'button')
    parts.push(`[URL] ${normalizeText(s.context.urlHint).slice(0, 120)}`)
  if (s.context.duplicateCount > 1)
    parts.push(`[DUP] ${s.context.duplicateCount}`)
  if (s.context.isDownload)
    parts.push('[DOWNLOAD] 1')
  if (s.context.lang)
    parts.push(`[LANG] ${s.context.lang}`)
  return parts.join(' ')
}

/** Structured prompt serializer for `aria-label-deep` slot-contradiction / role-echo cross-encoder. */
export function serializeAriaLabelForDeep(input: AriaLabelInput): string {
  const parts: string[] = [
    `[ROLE] ${(input.role || 'generic').toLowerCase()}`,
    `[LABEL] ${normalizeText(input.ariaLabel)}`,
  ]
  if (input.placeholderOrHeading)
    parts.push(`[PLACEHOLDER] ${normalizeText(input.placeholderOrHeading)}`)
  return parts.join(' ')
}

async function createTransformersTextScorer(
  modelId: string,
  device: 'webgpu' | 'wasm' | 'cpu',
  dtype: 'q4' | 'q8' | 'fp16' | 'fp32',
): Promise<DeepTextScorer> {
  let transformers: any
  try {
    // Dynamic peer import keeps `gpu-a11y` lite zero-dependency unless the caller opts into `gpu-a11y/deep`.
    const modName = '@huggingface/transformers'
    transformers = await import(/* @vite-ignore */ modName)
  }
  catch (err) {
    throw new Error(
      `gpu-a11y/deep requires optional peer "@huggingface/transformers": ${err instanceof Error ? err.message : String(err)}`,
    )
  }

  const isBrowser = typeof window !== 'undefined'
  const pipe = await transformers.pipeline('text-classification', modelId, {
    device: device === 'cpu' && isBrowser ? 'wasm' : device,
    dtype,
  })

  return async (texts: readonly string[]): Promise<DeepSpecialistScore[]> => {
    if (texts.length === 0)
      return []
    // Length-sorted micro-batches of 16 minimize padding overhead on both CPU and WebGPU.
    const order = texts.map((_, i) => i).sort((a, b) => texts[a].length - texts[b].length)
    const results: DeepSpecialistScore[] = Array.from({ length: texts.length })
    const batchSize = 16
    for (let start = 0; start < order.length; start += batchSize) {
      const slice = order.slice(start, start + batchSize)
      const batchTexts = slice.map(idx => texts[idx])
      const raw = await pipe(batchTexts, { top_k: null })
      const rows = Array.isArray(raw[0]) ? raw : [raw]
      for (let j = 0; j < slice.length; j++) {
        const scores = rows[j] as Array<{ label: string, score: number }>
        const okEntry = scores.find(s => s.label.toLowerCase() === 'ok' || s.label === 'LABEL_0')
        const failProb = okEntry ? Math.max(0, Math.min(1, 1 - okEntry.score)) : 0
        const topDefect = scores
          .filter(s => s.label.toLowerCase() !== 'ok' && s.label !== 'LABEL_0')
          .sort((a, b) => b.score - a.score)[0]
        results[slice[j]] = {
          failProb,
          defect: (topDefect?.label as Exclude<AuditOutcome['defect'], 'ok'> | undefined) ?? 'ambiguous-in-context',
        }
      }
    }
    return results
  }
}

function resolveDevice(pref: DeepAuditorOptions['device']): 'webgpu' | 'wasm' | 'cpu' {
  if (pref && pref !== 'auto')
    return pref
  const hasGpu = typeof navigator !== 'undefined' && Boolean((navigator as { gpu?: unknown }).gpu)
  return hasGpu ? 'webgpu' : 'cpu'
}

/**
 * Create a Tier-2 `deep` cascade auditor:
 * 1. Runs fast Layer 1 rules + solved `lite` specialists (`aria-description`, `aria-live`, `aria-label` rules) in < 2 ms.
 * 2. Routes unresolved `accname` (and optional `aria-label`) nodes to dedicated WebGPU ONNX cross-encoder specialists.
 */
export async function createDeepAuditor(options: DeepAuditorOptions = {}): Promise<DeepAuditor> {
  const device = resolveDevice(options.device)
  const dtype = options.dtype ?? (device === 'webgpu' ? 'fp16' : 'q8')
  const defaultFailThreshold = options.failThreshold ?? 0.50
  const defaultReviewThreshold = options.reviewThreshold ?? 0.35

  const liteModel = options.liteModel ?? (() => {
    const loaded = loadDefaultModelSync()
    return loaded._tag === 'Ok' ? loaded.value : undefined
  })()

  let resolvedAccNameModel: string | undefined
  if (!options.accNameScorer) {
    const loc = await resolveDeepModelLocation({
      modelPath: options.modelPath,
      accNameModel: options.accNameModel,
      dtype: dtype === 'fp16' ? 'fp16' : 'q8',
      autoDownload: options.autoDownload,
      cacheDir: options.cacheDir,
      baseUrl: options.baseUrl,
    })
    if (loc._tag === 'Err') {
      const e = loc.error
      if (e._tag === 'HashMismatchError')
        throw new Error(`gpu-a11y/deep SHA-256 mismatch for ${e.file}: expected ${e.expected}, got ${e.actual}`)
      if (e._tag === 'NetworkError')
        throw new Error(`gpu-a11y/deep failed to download ${e.url}: ${e.message}`)
      if (e._tag === 'CacheIoError')
        throw new Error(`gpu-a11y/deep cache I/O error at ${e.path}: ${e.message}`)
      throw new Error(`gpu-a11y/deep missing model files in ${e.dir}: ${e.missing.join(', ')}`)
    }
    resolvedAccNameModel = loc.value
  }
  const accNameScorer: DeepTextScorer | undefined = options.accNameScorer
    ?? (resolvedAccNameModel ? await createTransformersTextScorer(resolvedAccNameModel, device, dtype) : undefined)

  const ariaLabelScorer: DeepTextScorer | undefined = options.ariaLabelScorer
    ?? (options.ariaLabelModel ? await createTransformersTextScorer(options.ariaLabelModel, device, dtype) : undefined)

  async function auditBatch(
    batch: ExtractedAuditBatch,
    callOpts?: Pick<AuditOptions, 'checks' | 'failThreshold' | 'reviewThreshold'>,
  ): Promise<PageAuditReport> {
    const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now()
    const enabled = new Set<V4HeadName>(callOpts?.checks ?? options.checks ?? ALL_CHECKS)
    const failTh = callOpts?.failThreshold ?? defaultFailThreshold
    const reviewTh = callOpts?.reviewThreshold ?? defaultReviewThreshold

    const entries: ElementAuditEntry[] = []

    // 1. Head 0 (`accname`): WCAG 2.4.2 `<title>` + Layer 1 rules first, then cascade unresolved nodes to `accname-deep` (or `lite` fallback).
    if (enabled.has('accname')) {
      if (batch.pageTitle !== undefined) {
        entries.push({
          head: 'accname',
          input: normalizeAccNameInput({
            role: 'heading',
            accName: batch.pageTitle,
            selector: 'title',
          }),
          outcome: auditPageTitle(batch.pageTitle),
        })
      }
      if (batch.pageLang !== undefined && batch.bodyProse !== undefined && batch.bodyProse.length >= 45) {
        entries.push({
          head: 'accname',
          input: normalizeAccNameInput({
            role: 'heading',
            accName: batch.pageLang,
            selector: 'html',
            context: { lang: batch.pageLang },
          }),
          outcome: auditPageLang(batch.pageLang, batch.bodyProse),
        })
      }
      const normalized = batch.accNames.map(normalizeAccNameInput)
      const pendingIdx: number[] = []
      const pendingPrompts: string[] = []
      const accOutcomes: Array<AuditOutcome | undefined> = Array.from({ length: normalized.length })

      for (let i = 0; i < normalized.length; i++) {
        const ruleOutcome = auditRules(normalized[i])
        if (ruleOutcome._tag === 'Flag') {
          accOutcomes[i] = ruleOutcome
          continue
        }
        if (accNameScorer) {
          pendingIdx.push(i)
          pendingPrompts.push(serializeAccNameForDeep(normalized[i]))
        }
        else if (liteModel) {
          accOutcomes[i] = liteModel.predict(normalized[i], {
            failThreshold: callOpts?.failThreshold,
            reviewThreshold: callOpts?.reviewThreshold,
          }).outcome
        }
        else {
          accOutcomes[i] = ruleOutcome
        }
      }

      if (accNameScorer && pendingPrompts.length > 0) {
        const scored = await accNameScorer(pendingPrompts)
        for (let j = 0; j < pendingIdx.length; j++) {
          const idx = pendingIdx[j]
          const sample = normalized[idx]
          const score = scored[j]
          const defect = score.defect ?? 'ambiguous-in-context'
          const isExtendedCaption = sample.role === 'img'
            && defect === 'redundant-with-context'
            && sample.context.adjacentVisibleTextNoSelf.length >= Math.max(400, sample.accName.length * 2.5)
          const outcome: AuditOutcome = !isExtendedCaption && score.failProb >= failTh
            ? {
                _tag: 'Flag',
                status: 'fail',
                defect,
                confidence: score.failProb,
                reason: score.reason ?? 'Flagged by deep contextual accname cross-encoder',
                ruleId: 'gpu-a11y/accname-deep',
                source: 'model',
              }
            : !isExtendedCaption && score.failProb >= reviewTh
                ? {
                    _tag: 'Flag',
                    status: 'review',
                    defect,
                    confidence: score.failProb,
                    reason: score.reason ?? 'Review suggested by deep contextual accname cross-encoder',
                    ruleId: 'gpu-a11y/accname-deep',
                    source: 'model',
                  }
                : {
                    _tag: 'Pass',
                    status: 'pass',
                    defect: 'ok',
                    confidence: 1 - score.failProb,
                    reason: isExtendedCaption
                      ? 'Adjacent text is an extended description rather than a duplicate caption'
                      : 'Passed deep contextual accname cross-encoder',
                  }
          accOutcomes[idx] = outcome
        }
      }

      for (let i = 0; i < normalized.length; i++) {
        entries.push({
          head: 'accname',
          input: normalized[i],
          outcome: applyLinkPurposeEvidence(normalized[i], accOutcomes[i]!),
        })
      }
    }

    // 2. Head 1 (`aria-label`): Layer 1 rules first, optional `aria-label-deep`, else `lite` head.
    if (enabled.has('aria-label')) {
      const pendingIdx: number[] = []
      const pendingPrompts: string[] = []
      const labelOutcomes: Array<AuditOutcome | undefined> = Array.from({ length: batch.ariaLabels.length })

      for (let i = 0; i < batch.ariaLabels.length; i++) {
        const item = batch.ariaLabels[i]
        const ruleOutcome = auditAriaLabelRules(item)
        if (ruleOutcome._tag === 'Flag') {
          labelOutcomes[i] = ruleOutcome
        }
        else if (ariaLabelScorer) {
          pendingIdx.push(i)
          pendingPrompts.push(serializeAriaLabelForDeep(item))
        }
        else {
          labelOutcomes[i] = auditAriaLabelWithModel(item, liteModel, {
            failThreshold: callOpts?.failThreshold,
            reviewThreshold: callOpts?.reviewThreshold,
          })
        }
      }

      if (ariaLabelScorer && pendingPrompts.length > 0) {
        const scored = await ariaLabelScorer(pendingPrompts)
        for (let j = 0; j < pendingIdx.length; j++) {
          const score = scored[j]
          const defect = score.defect ?? 'label-placeholder-contradiction'
          labelOutcomes[pendingIdx[j]] = score.failProb >= failTh
            ? {
                _tag: 'Flag',
                status: 'fail',
                defect,
                confidence: score.failProb,
                reason: score.reason ?? 'Flagged by deep aria-label cross-encoder',
                ruleId: 'gpu-a11y/aria-label-deep',
                source: 'model',
              }
            : {
                _tag: 'Pass',
                status: 'pass',
                defect: 'ok',
                confidence: 1 - score.failProb,
                reason: 'Passed deep aria-label cross-encoder',
              }
        }
      }

      for (let i = 0; i < batch.ariaLabels.length; i++) {
        const item = batch.ariaLabels[i]
        entries.push({
          head: 'aria-label',
          input: normalizeAccNameInput({
            role: item.role === 'input' ? 'input' : 'heading',
            accName: item.ariaLabel,
            selector: item.selector,
            line: item.line,
            context: { adjacentVisibleTextNoSelf: item.placeholderOrHeading ?? '' },
          }),
          outcome: labelOutcomes[i]!,
        })
      }
    }

    // 3. Head 2 & 3 (`aria-description` & `aria-live`): reuse already-solved `lite` specialists (< 1 ms, ~94-100% @ 0% FP).
    if (enabled.has('aria-description')) {
      for (const item of batch.ariaDescriptions) {
        entries.push({
          head: 'aria-description',
          input: normalizeAccNameInput({
            role: 'input',
            accName: item.description,
            selector: item.selector,
            line: item.line,
            context: { adjacentVisibleTextNoSelf: item.fieldLabel },
          }),
          outcome: auditAriaDescriptionWithModel(item, liteModel),
        })
      }
    }

    if (enabled.has('aria-live')) {
      for (const item of batch.ariaLives) {
        entries.push({
          head: 'aria-live',
          input: normalizeAccNameInput({
            role: 'heading',
            accName: item.text,
            selector: item.selector,
            line: item.line,
            context: { politeness: item.politeness },
          }),
          outcome: auditAriaLiveWithModel(item, liteModel),
        })
      }
    }

    const durationMs = (typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0
    return summarizeReport(entries, device === 'webgpu' ? 'webgpu' : 'cpu', durationMs)
  }

  return {
    backend: device === 'webgpu' ? 'webgpu' : 'cpu',
    auditBatch,
    auditHtml(html, callOpts) {
      return auditBatch(extractAllFromHtml(html), callOpts)
    },
    async auditPage(page, callOpts) {
      const cdp = await page.context().newCDPSession(page)
      try {
        const batch = await extractFromChromeCdp(cdp)
        return await auditBatch(batch, callOpts)
      }
      finally {
        if (cdp.detach) {
          await cdp.detach().catch(() => {
            // Ignorable: page may already be closed.
          })
        }
      }
    },
  }
}

export interface UnifiedAuditorOptions {
  /** Local directory or Hugging Face repo ID containing v11 ONNX weights (`onnx/model_fp16.onnx` or `onnx/model_q4.onnx`) and tokenizer. */
  modelPath?: string
  /** Preferred execution device (`'webgpu'` | `'wasm'` | `'cpu'` | `'auto'`). */
  device?: 'webgpu' | 'wasm' | 'cpu' | 'auto'
  /** ONNX weight dtype (`'fp16'` | `'q4'` | `'q8'` | `'fp32'`). Defaults to `'fp16'`. */
  dtype?: 'q4' | 'q8' | 'fp16' | 'fp32'
  /**
   * Execution mode:
   * - `'model'` (default): pure zero-rules unified v11 Transformer across all 4 accessibility tasks.
   * - `'hybrid'`: Layer 1 deterministic rules run first, then unresolved elements go to the unified v11 Transformer.
   */
  mode?: 'model' | 'hybrid'
  /** Override per-task temperature and thresholds (auto-loaded from `gpu_a11y_v11_meta.json` when present in `modelPath`). */
  calibration?: Partial<V11ModelCalibration>
  /** Global fail threshold override across all tasks. */
  failThreshold?: number
  /** Global review threshold override across all tasks. */
  reviewThreshold?: number
  /** Maximum tokenizer sequence length (default `192`). */
  maxLength?: number
  /** Micro-batch size for length-sorted inference (default `16`). */
  batchSize?: number
  /** Skip non-English strings with Pass instead of running the English-only v11 model (default `true`). */
  skipNonEnglish?: boolean
  /** Optional custom logits scorer (for testing or custom ONNX runtimes). */
  scorer?: V11LogitsScorer
  /** Which checks to run (default: all 4). */
  checks?: readonly V4HeadName[]
}

/**
 * Create a raw-logit scorer backed by `@huggingface/transformers` (`AutoTokenizer` +
 * `AutoModelForSequenceClassification`) for the unified 15-class v11 ModernBERT model.
 */
export async function createTransformersV11Scorer(
  modelId: string,
  options?: {
    device?: 'webgpu' | 'wasm' | 'cpu'
    dtype?: 'q4' | 'q8' | 'fp16' | 'fp32'
    maxLength?: number
    batchSize?: number
  },
): Promise<V11LogitsScorer> {
  let transformers: any
  try {
    const modName = '@huggingface/transformers'
    transformers = await import(/* @vite-ignore */ modName)
  }
  catch (err) {
    throw new Error(
      `gpu-a11y/deep requires optional peer "@huggingface/transformers": ${err instanceof Error ? err.message : String(err)}`,
    )
  }

  const device = options?.device ?? 'cpu'
  const dtype = options?.dtype ?? 'fp16'
  const maxLength = options?.maxLength ?? 192
  const batchSize = options?.batchSize ?? 16
  const isBrowser = typeof window !== 'undefined'
  const isLocalPath = !isBrowser && (modelId.startsWith('/') || modelId.startsWith('./') || modelId.startsWith('../') || existsSync(modelId))

  let modelKey = modelId
  if (isLocalPath && transformers.env) {
    const abs = resolve(modelId)
    transformers.env.allowLocalModels = true
    transformers.env.allowRemoteModels = false
    transformers.env.localModelPath = dirname(abs)
    modelKey = basename(abs)
  }

  const loadOpts = isLocalPath ? { local_files_only: true } : {}
  const tokenizer = await transformers.AutoTokenizer.from_pretrained(modelKey, loadOpts)
  const model = await transformers.AutoModelForSequenceClassification.from_pretrained(modelKey, {
    ...loadOpts,
    device: device === 'cpu' && isBrowser ? 'wasm' : device,
    dtype,
  })

  return async (texts: readonly string[]): Promise<V11LogitsScore[]> => {
    if (texts.length === 0)
      return []
    const order = texts.map((_, i) => i).sort((a, b) => texts[a].length - texts[b].length)
    const results: V11LogitsScore[] = Array.from({ length: texts.length })
    for (let start = 0; start < order.length; start += batchSize) {
      const slice = order.slice(start, start + batchSize)
      const batchTexts = slice.map(idx => texts[idx])
      const inputs = tokenizer(batchTexts, {
        padding: true,
        truncation: true,
        max_length: maxLength,
      })
      const output = await model(inputs)
      const data = output.logits.data as Float32Array
      const dims = output.logits.dims as number[]
      const numClasses = dims.at(-1) ?? V11_CLASSES.length
      for (let j = 0; j < slice.length; j++) {
        results[slice[j]] = {
          logits: Float32Array.from(data.subarray(j * numClasses, (j + 1) * numClasses)),
        }
      }
    }
    return results
  }
}

function loadLocalV11Calibration(modelPath: string | undefined): V11ModelCalibration {
  if (!modelPath || typeof window !== 'undefined')
    return DEFAULT_V11_CALIBRATION
  const metaPath = join(modelPath, 'gpu_a11y_v11_meta.json')
  if (!existsSync(metaPath))
    return DEFAULT_V11_CALIBRATION
  try {
    const parsed = JSON.parse(readFileSync(metaPath, 'utf8'))
    return parseV11Calibration(parsed)
  }
  catch {
    // Fallback to default calibration if metadata JSON cannot be parsed.
    return DEFAULT_V11_CALIBRATION
  }
}

/**
 * Create a model-first unified v11 auditor powered by a single 15-class English Transformer
 * across all 4 accessibility tasks (`accname`, `aria-label`, `aria-description`, `aria-live`).
 *
 * Defaults to `mode: 'model'` (zero deterministic rules at inference time).
 */
export async function createUnifiedAuditor(options: UnifiedAuditorOptions = {}): Promise<DeepAuditor> {
  const device = resolveDevice(options.device)
  const dtype = options.dtype ?? 'fp16'
  const mode = options.mode ?? 'model'
  const skipNonEnglish = options.skipNonEnglish ?? true
  const modelPath = options.modelPath ?? (typeof process !== 'undefined' ? process.env?.GPU_A11Y_V11_MODEL_PATH : undefined)

  if (!options.scorer && !modelPath) {
    throw new Error('gpu-a11y/deep createUnifiedAuditor requires `modelPath`, `GPU_A11Y_V11_MODEL_PATH`, or an explicit `scorer`')
  }

  const baseCal = loadLocalV11Calibration(modelPath)
  const calibration: V11ModelCalibration = {
    'accname': { ...baseCal.accname, ...options.calibration?.accname },
    'aria-label': { ...baseCal['aria-label'], ...options.calibration?.['aria-label'] },
    'aria-description': { ...baseCal['aria-description'], ...options.calibration?.['aria-description'] },
    'aria-live': { ...baseCal['aria-live'], ...options.calibration?.['aria-live'] },
  }

  const scorer: V11LogitsScorer = options.scorer ?? await createTransformersV11Scorer(modelPath!, {
    device,
    dtype,
    maxLength: options.maxLength,
    batchSize: options.batchSize,
  })

  async function auditBatch(
    batch: ExtractedAuditBatch,
    callOpts?: Pick<AuditOptions, 'checks' | 'failThreshold' | 'reviewThreshold'>,
  ): Promise<PageAuditReport> {
    const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now()
    const enabled = new Set<V4HeadName>(callOpts?.checks ?? options.checks ?? ALL_CHECKS)
    const thresholdOverrides = {
      failThreshold: callOpts?.failThreshold ?? options.failThreshold,
      reviewThreshold: callOpts?.reviewThreshold ?? options.reviewThreshold,
    }

    interface Slot {
      head: V4HeadName
      input: ElementAuditEntry['input']
      outcome?: AuditOutcome
    }
    const slots: Slot[] = []
    const pendingSlotIdx: number[] = []
    const pendingHead: V4HeadName[] = []
    const pendingPrompts: string[] = []

    const pushPending = (slotIdx: number, head: V4HeadName, primaryText: string, prompt: string): void => {
      if (skipNonEnglish && !isEnglishText(primaryText)) {
        slots[slotIdx].outcome = {
          _tag: 'Pass',
          status: 'pass',
          defect: 'ok',
          confidence: 1,
          reason: 'Non-English text skipped by English-only v11 model',
        }
        return
      }
      pendingSlotIdx.push(slotIdx)
      pendingHead.push(head)
      pendingPrompts.push(prompt)
    }

    if (enabled.has('accname')) {
      for (const raw of batch.accNames) {
        const input = normalizeAccNameInput(raw)
        const slotIdx = slots.length
        slots.push({ head: 'accname', input })
        if (mode === 'hybrid') {
          const ruleOutcome = auditRules(input)
          if (ruleOutcome._tag === 'Flag') {
            slots[slotIdx].outcome = applyLinkPurposeEvidence(input, ruleOutcome)
            continue
          }
        }
        pushPending(slotIdx, 'accname', input.accName, serializeAccNameForV11(input))
      }
    }

    if (enabled.has('aria-label')) {
      for (const item of batch.ariaLabels) {
        const input = normalizeAccNameInput({
          role: item.role === 'input' ? 'input' : 'heading',
          accName: item.ariaLabel,
          selector: item.selector,
          line: item.line,
          context: { adjacentVisibleTextNoSelf: item.placeholderOrHeading ?? '' },
        })
        const slotIdx = slots.length
        slots.push({ head: 'aria-label', input })
        if (mode === 'hybrid') {
          const ruleOutcome = auditAriaLabelRules(item)
          if (ruleOutcome._tag === 'Flag') {
            slots[slotIdx].outcome = ruleOutcome
            continue
          }
        }
        pushPending(slotIdx, 'aria-label', item.ariaLabel, serializeAriaLabelForV11(item))
      }
    }

    if (enabled.has('aria-description')) {
      for (const item of batch.ariaDescriptions) {
        const input = normalizeAccNameInput({
          role: 'input',
          accName: item.description,
          selector: item.selector,
          line: item.line,
          context: { adjacentVisibleTextNoSelf: item.fieldLabel },
        })
        const slotIdx = slots.length
        slots.push({ head: 'aria-description', input })
        if (mode === 'hybrid') {
          const ruleOutcome = auditAriaDescriptionRules(item)
          if (ruleOutcome._tag === 'Flag') {
            slots[slotIdx].outcome = ruleOutcome
            continue
          }
        }
        pushPending(slotIdx, 'aria-description', item.description, serializeAriaDescriptionForV11(item))
      }
    }

    if (enabled.has('aria-live')) {
      for (const item of batch.ariaLives) {
        const input = normalizeAccNameInput({
          role: 'heading',
          accName: item.text,
          selector: item.selector,
          line: item.line,
          context: { politeness: item.politeness },
        })
        const slotIdx = slots.length
        slots.push({ head: 'aria-live', input })
        if (mode === 'hybrid') {
          const ruleOutcome = auditAriaLiveRules(item)
          if (ruleOutcome._tag === 'Flag') {
            slots[slotIdx].outcome = ruleOutcome
            continue
          }
        }
        pushPending(slotIdx, 'aria-live', item.text, serializeAriaLiveForV11(item))
      }
    }

    if (pendingPrompts.length > 0) {
      const scored = await scorer(pendingPrompts)
      for (let j = 0; j < pendingSlotIdx.length; j++) {
        const slotIdx = pendingSlotIdx[j]
        const head = pendingHead[j]
        const { outcome } = logitsToV11Outcome(head, scored[j].logits, calibration[head], thresholdOverrides)
        slots[slotIdx].outcome = outcome
      }
    }

    const entries: ElementAuditEntry[] = slots.map(slot => ({
      head: slot.head,
      input: slot.input,
      outcome: slot.outcome!,
    }))
    const durationMs = (typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0
    return summarizeReport(entries, device === 'webgpu' ? 'webgpu' : 'cpu', durationMs)
  }

  return {
    backend: device === 'webgpu' ? 'webgpu' : 'cpu',
    auditBatch,
    auditHtml(html, callOpts) {
      return auditBatch(extractAllFromHtml(html), callOpts)
    },
    async auditPage(page, callOpts) {
      const cdp = await page.context().newCDPSession(page)
      try {
        const batch = await extractFromChromeCdp(cdp)
        return await auditBatch(batch, callOpts)
      }
      finally {
        if (cdp.detach) {
          await cdp.detach().catch(() => {
            // Ignorable: page may already be closed.
          })
        }
      }
    },
  }
}

export { auditExtractedBatch }
export {
  DEEP_ACCNAME_MANIFEST,
  downloadDeepModel,
  getDefaultDeepCacheDir,
  resolveDeepModelLocation,
  verifyDeepModelDir,
}
export type {
  DeepManifestError,
  DeepManifestFile,
  DeepModelManifest,
  DeepWeightDtype,
  DownloadDeepOptions,
  DownloadDeepSuccess,
} from './deep-manifest.ts'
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
  V11_CLASSES,
}
export type {
  V11AuditInput,
  V11LogitsScore,
  V11LogitsScorer,
  V11ModelCalibration,
  V11ModelMeta,
  V11TaskCalibration,
} from './v11.ts'
