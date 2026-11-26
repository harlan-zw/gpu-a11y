export type DefectClass
  = | 'ok'
    | 'filename-or-code'
    | 'generic-placeholder'
    | 'ambiguous-in-context'
    | 'redundant-with-context'
    | 'visual-not-functional'
    | 'ai-slop-verbose'

export type ElementRole = 'img' | 'link' | 'button' | 'heading' | 'input'

export interface AccNameContext {
  /** Adjacent visible text in parent or container with this element's own name stripped. */
  adjacentVisibleTextNoSelf: string
  /** Normalized href slug or image src path (for example "/pricing" or "search.svg"). */
  urlHint: string
  /** True when the element is interactive (button, link, or img inside button/link). */
  interactive: boolean
  /** Count of page elements sharing identical normalized accName with distinct targets. */
  duplicateCount: number
  /** Visible text inside an interactive control for WCAG 2.5.3 Label in Name checks. */
  visibleLabel?: string
  /** True when the link carries a download attribute where filenames can be valid. */
  isDownload?: boolean
}

export interface AccNameInput {
  role: ElementRole
  accName: string
  context?: Partial<AccNameContext>
  selector?: string
  line?: number
  column?: number
}

export interface NormalizedAccNameInput {
  role: ElementRole
  accName: string
  context: AccNameContext
  selector?: string
  line?: number
  column?: number
}

export type AuditStatus = 'pass' | 'review' | 'fail'
export type AuditSource = 'rule' | 'model'

export type AuditOutcome
  = | {
    _tag: 'Pass'
    status: 'pass'
    defect: 'ok'
    confidence: number
    reason: string
  }
  | {
    _tag: 'Flag'
    status: 'fail' | 'review'
    defect: Exclude<DefectClass, 'ok'>
    confidence: number
    reason: string
    ruleId: string
    source: AuditSource
  }

export type Result<T, E>
  = | { _tag: 'Ok', value: T }
    | { _tag: 'Err', error: E }

export interface ModelLoadError {
  code: 'ChecksumMismatch' | 'InvalidFormat' | 'IoError' | 'WebGpuUnavailable'
  message: string
}

export interface ModelMeta {
  format: 'm2v-char-mlp-int8-v2'
  sha256: string
  classes: DefectClass[]
  vocabSize: number
  wordDim: number
  charBuckets: number
  charDim: number
  hiddenDim: number
  numRuleFeatures: number
  temperature: number
  failThreshold: number
  reviewThreshold: number
  vocab: Record<string, number>
}

export interface ModelThresholds {
  failThreshold?: number
  reviewThreshold?: number
}

export interface RawPrediction {
  logits: Float32Array
  probs: Float32Array
  failProb: number
  outcome: AuditOutcome
}

export interface SemanticModel {
  readonly backend: 'cpu'
  readonly meta: ModelMeta
  predict: (input: NormalizedAccNameInput, thresholds?: ModelThresholds) => RawPrediction
  predictBatch: (inputs: readonly NormalizedAccNameInput[], thresholds?: ModelThresholds) => RawPrediction[]
}

export interface AsyncSemanticModel {
  readonly backend: 'webgpu'
  readonly meta: ModelMeta
  predictBatch: (inputs: readonly NormalizedAccNameInput[], thresholds?: ModelThresholds) => Promise<RawPrediction[]>
  dispose: () => void
}

export interface AuditOptions {
  /** Override ML fail threshold (default: meta.failThreshold = 0.85). */
  failThreshold?: number
  /** Override ML review threshold (default: meta.reviewThreshold = 0.60). */
  reviewThreshold?: number
  /** Choose hybrid (default), deterministic rules only, or ML model only. */
  mode?: 'hybrid' | 'rules' | 'model'
  /** Explicit pre-loaded CPU model instance. */
  model?: SemanticModel
}

export interface ElementAuditEntry {
  input: NormalizedAccNameInput
  outcome: AuditOutcome
}

export interface PageAuditReport {
  backend: 'cpu' | 'webgpu' | 'rules'
  durationMs: number
  total: number
  passed: number
  review: number
  failed: number
  findings: ElementAuditEntry[]
  entries: ElementAuditEntry[]
}
