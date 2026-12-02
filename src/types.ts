export type DefectClass
  = | 'ok'
    | 'filename-or-code'
    | 'generic-placeholder'
    | 'ambiguous-in-context'
    | 'redundant-with-context'
    | 'visual-not-functional'
    | 'ai-slop-verbose'
    | 'label-in-name-mismatch'
    | 'role-echo-in-label'
    | 'meaningless-landmark-or-dialog'
    | 'label-placeholder-contradiction'
    | 'paraphrased-label-echo'
    | 'vague-error-or-filler'
    | 'assertive-abuse'
    | 'context-free-status'

export type V4HeadName = 'accname' | 'aria-label' | 'aria-description' | 'aria-live'

export type ElementRole = 'img' | 'link' | 'button' | 'heading' | 'input'

export interface LinkPurposeEvidence {
  kind: 'heading' | 'same-destination' | 'paragraph' | 'list-item'
  text: string
}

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
  /** Live-region politeness setting (`polite` or `assertive`). */
  politeness?: string
  /** Resolved table row and column `<th>` headers when inside a table cell. */
  tableHeaders?: string
  /** Enclosing `<fieldset><legend>` or ARIA group label for form inputs. */
  fieldsetLegend?: string
  /** Enclosing sentence, list item, or card text for contextual link/button disambiguation. */
  enclosingText?: string
  /** Associated text that explains a generic or repeated link's purpose (WCAG 2.4.4). */
  linkPurpose?: LinkPurposeEvidence
  /** Nearest inherited BCP-47 `lang` attribute. */
  lang?: string
  /** True when a button controls a disclosure/menu (`aria-expanded` or `aria-haspopup`). */
  isDisclosure?: boolean
}

export interface AccNameInput {
  role: ElementRole
  accName: string
  context?: Partial<AccNameContext>
  selector?: string
  line?: number
  column?: number
}

export interface AriaLabelInput {
  role: string
  ariaLabel: string
  /** Placeholder (for inputs) or child heading text (for landmarks/dialogs). */
  placeholderOrHeading?: string
  selector?: string
  line?: number
}

export interface AriaDescriptionInput {
  description: string
  fieldLabel: string
  selector?: string
  line?: number
}

export interface AriaLiveInput {
  text: string
  politeness: 'polite' | 'assertive'
  role?: 'alert' | 'status' | string
  selector?: string
  line?: number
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
export type WcagLevel = 'A' | 'AA' | 'best-practice'

export interface WcagReference {
  /** WCAG 2.2 Success Criterion number when normative (for example `2.5.3`). */
  sc?: string
  /** Short W3C criterion or guidance title. */
  title: string
  /** Conformance level (`A`, `AA`) or non-normative `best-practice` guidance. */
  level: WcagLevel
  /** Authoritative W3C WAI or WCAG 2.2 specification URL. */
  url: string
}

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
    /** Authoritative W3C WCAG 2.2 or WAI-ARIA reference for this finding. */
    wcag?: WcagReference
  }

export type Result<T, E>
  = | { _tag: 'Ok', value: T }
    | { _tag: 'Err', error: E }

export interface ModelLoadError {
  code: 'ChecksumMismatch' | 'InvalidFormat' | 'IoError' | 'WebGpuUnavailable'
  message: string
}

export interface HeadMeta {
  classes: DefectClass[]
  hiddenDim: number
  temperature: number
  failThreshold: number
  reviewThreshold: number
  oofEce15?: number
}

export interface ModelMeta {
  format: 'm2v-film-resmlp-int8-v4' | 'm2v-colbert-film-int8-v8' | 'm2v-colbert-film-int8-v9' | 'm2v-colbert-film-int8-v10'
  backbone: string
  sha256: string
  vocabSize: number
  wordDim: number
  charBuckets: number
  charDim: number
  trunkDim: number
  numRuleFeatures: number
  rmsEps: number
  headOrder: V4HeadName[]
  heads: Record<V4HeadName, HeadMeta>
  vocab: Record<string, number>
}

export interface ModelThresholds {
  failThreshold?: number
  reviewThreshold?: number
}

export interface RawPrediction {
  head: V4HeadName
  logits: Float32Array
  probs: Float32Array
  failProb: number
  outcome: AuditOutcome
}

export interface HeadSample {
  role: string
  primaryText: string
  secondaryText?: string
  context?: Partial<AccNameContext>
}

export interface SemanticModel {
  readonly backend: 'cpu'
  readonly meta: ModelMeta
  predict: (input: NormalizedAccNameInput, thresholds?: ModelThresholds) => RawPrediction
  predictHead: (head: V4HeadName, sample: HeadSample, thresholds?: ModelThresholds) => RawPrediction
  predictBatch: (inputs: readonly NormalizedAccNameInput[], thresholds?: ModelThresholds) => RawPrediction[]
}

export interface AsyncSemanticModel {
  readonly backend: 'webgpu'
  readonly meta: ModelMeta
  predictBatch: (inputs: readonly NormalizedAccNameInput[], thresholds?: ModelThresholds) => Promise<RawPrediction[]>
  predictHeadBatch: (head: V4HeadName, samples: readonly HeadSample[], thresholds?: ModelThresholds) => Promise<RawPrediction[]>
  dispose: () => void
}

export interface ExtractedAuditBatch {
  accNames: NormalizedAccNameInput[]
  ariaLabels: AriaLabelInput[]
  ariaDescriptions: AriaDescriptionInput[]
  ariaLives: AriaLiveInput[]
  /** Extracted `<title>` or Chrome `RootWebArea` document title when auditing a full document. */
  pageTitle?: string
  /** Declared `<html lang="...">` primary language attribute when auditing a full document. */
  pageLang?: string
  /** Concatenated visible document body prose (up to 3000 chars) for WCAG 3.1.1 language mismatch checks. */
  bodyProse?: string
}

export interface AuditOptions {
  /** Override ML fail threshold (defaults to per-head calibrated conformal threshold). */
  failThreshold?: number
  /** Override ML review threshold (defaults to per-head calibrated conformal threshold). */
  reviewThreshold?: number
  /** Choose hybrid (default), deterministic rules only, or ML model only. */
  mode?: 'hybrid' | 'rules' | 'model'
  /** Explicit pre-loaded CPU model instance. */
  model?: SemanticModel
  /** Which specialist checks to run in page/HTML audits (default: all 4). */
  checks?: readonly V4HeadName[]
  /** Page URL used to resolve and deduplicate relative link targets in HTML audits. */
  url?: string
}

export interface ElementAuditEntry {
  head?: V4HeadName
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
