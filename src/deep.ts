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
import { applyLinkPurposeEvidence, auditExtractedBatch, summarizeReport } from './auditor.ts'
import { auditAriaDescriptionWithModel } from './checks/aria-description.ts'
import { auditAriaLabelRules, auditAriaLabelWithModel } from './checks/aria-label.ts'
import { auditAriaLiveWithModel } from './checks/aria-live.ts'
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
