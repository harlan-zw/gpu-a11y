import type {
  AccNameInput,
  AsyncSemanticModel,
  AuditOptions,
  AuditOutcome,
  ElementAuditEntry,
  PageAuditReport,
  SemanticModel,
} from './types.ts'
import { auditRules, normalizeAccNameInput } from './rules.ts'

function nowMs(): number {
  return typeof performance !== 'undefined' ? performance.now() : Date.now()
}

/** Audit a single accessible name using deterministic rules, the int8 model, or both (hybrid). */
export function auditWithModel(
  rawInput: AccNameInput,
  model?: SemanticModel,
  options?: AuditOptions,
): AuditOutcome {
  const sample = normalizeAccNameInput(rawInput)
  const mode = options?.mode ?? 'hybrid'

  if (mode !== 'model') {
    const ruleOutcome = auditRules(sample)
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
      reason: 'No model loaded; deterministic rules passed',
    }
  }

  return activeModel.predict(sample, {
    failThreshold: options?.failThreshold,
    reviewThreshold: options?.reviewThreshold,
  }).outcome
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
      input: normalized,
      outcome: auditWithModel(normalized, activeModel, options),
    }
  })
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

  for (let i = 0; i < normalized.length; i++) {
    if (mode !== 'model') {
      const ruleOutcome = auditRules(normalized[i])
      if (ruleOutcome._tag === 'Flag' || mode === 'rules') {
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
    for (let j = 0; j < pendingIndices.length; j++)
      outcomes[pendingIndices[j]] = preds[j].outcome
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
