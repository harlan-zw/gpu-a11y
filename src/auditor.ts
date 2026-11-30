import type {
  AccNameInput,
  AsyncSemanticModel,
  AuditOptions,
  AuditOutcome,
  ElementAuditEntry,
  ExtractedAuditBatch,
  NormalizedAccNameInput,
  PageAuditReport,
  SemanticModel,
  V4HeadName,
} from './types.ts'
import { auditAriaDescriptionWithModel } from './checks/aria-description.ts'
import { auditAriaLabelWithModel } from './checks/aria-label.ts'
import { auditAriaLiveWithModel } from './checks/aria-live.ts'
import { auditPageLang } from './checks/page-lang.ts'
import { auditPageTitle } from './checks/page-title.ts'
import { auditRules, hasLinkPurposeEvidence, hasRepeatedLinkTargetEvidence, normalizeAccNameInput, normalizeText, SOFT_ARBITER_RULES } from './rules.ts'

const ASCII_LATIN_RE = /[a-z]/i
const PDF_DOWNLOAD_LABEL_RE = /^download pdf ([a-z0-9]+(?:[-_][a-z0-9]+)+)\.pdf$/i
const QUERY_OR_FRAGMENT_RE = /[?#]/
const TITLE_WORD_RE = /[a-z]{3,}/g
const ALL_CHECKS: readonly V4HeadName[] = ['accname', 'aria-label', 'aria-description', 'aria-live']

function nowMs(): number {
  return typeof performance !== 'undefined' ? performance.now() : Date.now()
}

function applyPdfLinkContext(input: NormalizedAccNameInput, outcome: AuditOutcome): AuditOutcome {
  if (input.role !== 'link' || outcome.defect !== 'filename-or-code')
    return outcome

  const stem = PDF_DOWNLOAD_LABEL_RE.exec(normalizeText(input.accName).toLowerCase())?.[1]
  const target = input.context.urlHint.split(QUERY_OR_FRAGMENT_RE, 1)[0]?.split('/').at(-1)?.toLowerCase()
  if (!stem || target !== `${stem}.pdf`)
    return outcome

  const titleWords = new Set(stem.match(TITLE_WORD_RE))
  const contextWords = new Set(input.context.adjacentVisibleTextNoSelf.toLowerCase().match(TITLE_WORD_RE))
  if (titleWords.size < 3 || ![...titleWords].some(word => contextWords.has(word)))
    return outcome

  return {
    _tag: 'Pass',
    status: 'pass',
    defect: 'ok',
    confidence: 0.85,
    reason: 'The link names the PDF described by nearby text',
  }
}

export function applyLinkPurposeEvidence(input: NormalizedAccNameInput, outcome: AuditOutcome): AuditOutcome {
  if (outcome._tag !== 'Flag' || outcome.source !== 'model' || outcome.defect !== 'ambiguous-in-context')
    return outcome
  const reason = hasLinkPurposeEvidence(input)
    ? 'The associated text explains the purpose of the link'
    : hasRepeatedLinkTargetEvidence(input) ? 'The link label matches its destination path' : undefined
  if (reason) {
    return { _tag: 'Pass', status: 'pass', defect: 'ok', confidence: 0.85, reason }
  }
  return outcome
}

function applyHybridLinkContext(input: NormalizedAccNameInput, outcome: AuditOutcome): AuditOutcome {
  return applyPdfLinkContext(input, applyLinkPurposeEvidence(input, outcome))
}

/** Audit a single accessible name using deterministic rules, the int8 model, or both (hybrid). */
export function auditWithModel(
  rawInput: AccNameInput,
  model?: SemanticModel,
  options?: AuditOptions,
): AuditOutcome {
  const sample = normalizeAccNameInput(rawInput)
  const mode = options?.mode ?? 'hybrid'

  const activeModel = options?.model ?? model
  const isV9Arbiter = activeModel?.meta.format === 'm2v-colbert-film-int8-v9'

  if (mode !== 'model') {
    const ruleOutcome = auditRules(sample)
    if (mode === 'rules')
      return ruleOutcome
    if (ruleOutcome._tag === 'Flag' && (!isV9Arbiter || !SOFT_ARBITER_RULES.has(ruleOutcome.ruleId)))
      return ruleOutcome
  }

  if (!activeModel) {
    return {
      _tag: 'Pass',
      status: 'pass',
      defect: 'ok',
      confidence: 0.85,
      reason: 'No model loaded; deterministic rules passed',
    }
  }

  const outcome = activeModel.predict(sample, {
    failThreshold: options?.failThreshold,
    reviewThreshold: options?.reviewThreshold,
  }).outcome

  // Guard: English-distilled word embeddings have zero semantic coverage on pure non-Latin scripts
  // (Cyrillic, Korean, Hebrew, Arabic, CJK); deterministic rules still audit those scripts cleanly.
  if (
    outcome._tag === 'Flag'
    && outcome.defect !== 'redundant-with-context'
    && !ASCII_LATIN_RE.test(sample.accName)
  ) {
    return {
      _tag: 'Pass',
      status: 'pass',
      defect: 'ok',
      confidence: 0.8,
      reason: 'Pure non-Latin text is outside English neural vocabulary (deterministic rules passed)',
    }
  }

  // Do not treat an extended multi-paragraph description/table (>= 400 chars and >= 2.5x alt length) as caption redundancy.
  if (
    sample.role === 'img'
    && outcome._tag === 'Flag'
    && outcome.defect === 'redundant-with-context'
    && sample.context.adjacentVisibleTextNoSelf.length >= Math.max(400, sample.accName.length * 2.5)
  ) {
    return {
      _tag: 'Pass',
      status: 'pass',
      defect: 'ok',
      confidence: 0.85,
      reason: 'Adjacent text is an extended description rather than a duplicate caption',
    }
  }

  return mode === 'hybrid' ? applyHybridLinkContext(sample, outcome) : outcome
}

/** Summarize audited entries into a structured report. */
export function summarizeReport(
  entries: ElementAuditEntry[],
  backend: 'cpu' | 'webgpu' | 'rules',
  durationMs: number,
): PageAuditReport {
  let passed = 0
  let review = 0
  let failed = 0
  const findings: ElementAuditEntry[] = []

  for (const entry of entries) {
    if (entry.outcome.status === 'pass') {
      passed++
    }
    else if (entry.outcome.status === 'review') {
      review++
      findings.push(entry)
    }
    else {
      failed++
      findings.push(entry)
    }
  }

  return {
    backend,
    durationMs: Number(durationMs.toFixed(3)),
    total: entries.length,
    passed,
    review,
    failed,
    findings,
    entries,
  }
}

/** Audit a batch of accessible names synchronously on CPU (or rules-only). */
export function auditBatchWithModel(
  inputs: readonly AccNameInput[],
  model?: SemanticModel,
  options?: AuditOptions,
): PageAuditReport {
  const t0 = nowMs()
  const activeModel = options?.model ?? model
  const mode = options?.mode ?? 'hybrid'
  const entries: ElementAuditEntry[] = inputs.map((raw) => {
    const normalized = normalizeAccNameInput(raw)
    return {
      head: 'accname',
      input: normalized,
      outcome: auditWithModel(normalized, activeModel, options),
    }
  })
  const backend = mode === 'rules' || !activeModel ? 'rules' : 'cpu'
  return summarizeReport(entries, backend, nowMs() - t0)
}

function toDisplayRole(role: string): 'img' | 'link' | 'button' | 'heading' | 'input' {
  const lower = role.toLowerCase()
  if (lower === 'img' || lower === 'link' || lower === 'button' || lower === 'heading' || lower === 'input')
    return lower
  if (lower === 'textbox' || lower === 'searchbox' || lower === 'combobox')
    return 'input'
  return 'heading'
}

/** Audit a full extracted batch across all enabled specialist checks (`accname`, `aria-label`, `aria-description`, `aria-live`). */
export function auditExtractedBatch(
  batch: ExtractedAuditBatch,
  model?: SemanticModel,
  options?: AuditOptions,
): PageAuditReport {
  const t0 = nowMs()
  const activeModel = options?.model ?? model
  const mode = options?.mode ?? 'hybrid'
  const enabled = new Set<V4HeadName>(options?.checks ?? ALL_CHECKS)
  const entries: ElementAuditEntry[] = []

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
    for (const item of batch.accNames) {
      const normalized = normalizeAccNameInput(item)
      entries.push({
        head: 'accname',
        input: normalized,
        outcome: auditWithModel(normalized, activeModel, options),
      })
    }
  }

  if (enabled.has('aria-label')) {
    for (const item of batch.ariaLabels) {
      entries.push({
        head: 'aria-label',
        input: normalizeAccNameInput({
          role: toDisplayRole(item.role),
          accName: item.ariaLabel,
          selector: item.selector,
          line: item.line,
          context: { adjacentVisibleTextNoSelf: item.placeholderOrHeading ?? '' },
        }),
        outcome: auditAriaLabelWithModel(item, activeModel, options),
      })
    }
  }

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
        outcome: auditAriaDescriptionWithModel(item, activeModel, options),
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
        outcome: auditAriaLiveWithModel(item, activeModel, options),
      })
    }
  }

  const backend = mode === 'rules' || !activeModel ? 'rules' : 'cpu'
  return summarizeReport(entries, backend, nowMs() - t0)
}

/** Audit a batch of accessible names using an async WebGPU model (runs Layer 1 rules first in hybrid mode). */
export async function auditBatchAsync(
  inputs: readonly AccNameInput[],
  model: AsyncSemanticModel,
  options?: Omit<AuditOptions, 'model'>,
): Promise<PageAuditReport> {
  const t0 = nowMs()
  const mode = options?.mode ?? 'hybrid'
  const normalized = inputs.map(normalizeAccNameInput)
  const outcomes: Array<AuditOutcome | undefined> = Array.from({ length: normalized.length })
  const pendingIndices: number[] = []
  const pendingInputs = []

  const isV9Arbiter = model.meta.format === 'm2v-colbert-film-int8-v9'

  for (let i = 0; i < normalized.length; i++) {
    if (mode !== 'model') {
      const ruleOutcome = auditRules(normalized[i])
      if (mode === 'rules' || (ruleOutcome._tag === 'Flag' && (!isV9Arbiter || !SOFT_ARBITER_RULES.has(ruleOutcome.ruleId)))) {
        outcomes[i] = ruleOutcome
        continue
      }
    }
    pendingIndices.push(i)
    pendingInputs.push(normalized[i])
  }

  if (pendingInputs.length > 0 && mode !== 'rules') {
    const preds = await model.predictBatch(pendingInputs, {
      failThreshold: options?.failThreshold,
      reviewThreshold: options?.reviewThreshold,
    })
    for (let j = 0; j < pendingIndices.length; j++) {
      const outcome = preds[j].outcome
      outcomes[pendingIndices[j]] = mode === 'hybrid' ? applyHybridLinkContext(pendingInputs[j], outcome) : outcome
    }
  }

  const entries: ElementAuditEntry[] = normalized.map((input, i) => ({
    input,
    outcome: outcomes[i] ?? {
      _tag: 'Pass',
      status: 'pass',
      defect: 'ok',
      confidence: 0.85,
      reason: 'No rule triggered',
    },
  }))

  return summarizeReport(entries, mode === 'rules' ? 'rules' : model.backend, nowMs() - t0)
}
