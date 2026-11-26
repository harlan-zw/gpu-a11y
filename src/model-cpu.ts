import type {
  AuditOutcome,
  DefectClass,
  ModelLoadError,
  ModelMeta,
  ModelThresholds,
  NormalizedAccNameInput,
  RawPrediction,
  Result,
  SemanticModel,
} from './types.ts'
import { extractCharHashes, extractRuleFeatures, tokenizeWords } from './features.ts'
import { sha256Hex } from './sha256.ts'

export interface DecodedWeights {
  meta: ModelMeta
  inDim: number
  numClasses: number
  wordMatrix: Float32Array
  charMatrix: Float32Array
  fc1Weight: Float32Array
  fc1Bias: Float32Array
  fc2Weight: Float32Array
  fc2Bias: Float32Array
}

function readRowwiseInt8ToFloat32(
  view: DataView,
  bytes: Uint8Array,
  offset: number,
  rows: number,
  cols: number,
): { matrix: Float32Array, nextOffset: number } {
  const scales = new Float32Array(rows)
  let pos = offset
  for (let r = 0; r < rows; r++) {
    scales[r] = view.getFloat32(pos, true)
    pos += 4
  }
  const matrix = new Float32Array(rows * cols)
  for (let r = 0; r < rows; r++) {
    const scale = scales[r]
    const base = r * cols
    for (let c = 0; c < cols; c++) {
      const signed = (bytes[pos++] << 24) >> 24
      matrix[base + c] = signed * scale
    }
  }
  return { matrix, nextOffset: pos }
}

function readFloat32Vec(view: DataView, offset: number, len: number): { vec: Float32Array, nextOffset: number } {
  const vec = new Float32Array(len)
  let pos = offset
  for (let i = 0; i < len; i++) {
    vec[i] = view.getFloat32(pos, true)
    pos += 4
  }
  return { vec, nextOffset: pos }
}

function poolMatrixRows(ids: number[], mat: Float32Array, dim: number, normalize: boolean): Float32Array {
  const out = new Float32Array(dim)
  if (ids.length === 0)
    return out
  for (let i = 0; i < ids.length; i++) {
    const base = ids[i] * dim
    for (let d = 0; d < dim; d++)
      out[d] += mat[base + d]
  }
  const inv = 1 / ids.length
  let sq = 0
  for (let d = 0; d < dim; d++) {
    out[d] *= inv
    sq += out[d] * out[d]
  }
  if (normalize) {
    const norm = Math.sqrt(sq)
    if (norm > 1e-8) {
      const invN = 1 / norm
      for (let d = 0; d < dim; d++)
        out[d] *= invN
    }
  }
  return out
}

function dot(a: Float32Array, b: Float32Array): number {
  let s = 0
  for (let i = 0; i < a.length; i++)
    s += a[i] * b[i]
  return s
}

/** Verify SHA-256 and dequantize the row-wise int8 model buffer into Float32 tensors. */
export function decodeModelWeights(meta: ModelMeta, rawBytes: Uint8Array): Result<DecodedWeights, ModelLoadError> {
  if (meta.format !== 'm2v-char-mlp-int8-v2') {
    return {
      _tag: 'Err',
      error: { code: 'InvalidFormat', message: `Unsupported weight format: ${String(meta.format)}` },
    }
  }

  const digest = sha256Hex(rawBytes)
  if (digest !== meta.sha256) {
    return {
      _tag: 'Err',
      error: {
        code: 'ChecksumMismatch',
        message: `Weight SHA-256 mismatch: expected ${meta.sha256.slice(0, 12)}, got ${digest.slice(0, 12)}`,
      },
    }
  }

  const view = new DataView(rawBytes.buffer, rawBytes.byteOffset, rawBytes.byteLength)
  let pos = 0

  const word = readRowwiseInt8ToFloat32(view, rawBytes, pos, meta.vocabSize, meta.wordDim)
  pos = word.nextOffset
  const char = readRowwiseInt8ToFloat32(view, rawBytes, pos, meta.charBuckets, meta.charDim)
  pos = char.nextOffset

  // Layout omits v_url by design: [v_name, v_adj, cos(v_name, v_adj), v_char, 24 rule features].
  const inDim = meta.wordDim * 2 + 1 + meta.charDim + meta.numRuleFeatures
  const fc1W = readRowwiseInt8ToFloat32(view, rawBytes, pos, meta.hiddenDim, inDim)
  pos = fc1W.nextOffset
  const fc1B = readFloat32Vec(view, pos, meta.hiddenDim)
  pos = fc1B.nextOffset

  const numClasses = meta.classes.length
  const fc2W = readRowwiseInt8ToFloat32(view, rawBytes, pos, numClasses, meta.hiddenDim)
  pos = fc2W.nextOffset
  const fc2B = readFloat32Vec(view, pos, numClasses)

  return {
    _tag: 'Ok',
    value: {
      meta,
      inDim,
      numClasses,
      wordMatrix: word.matrix,
      charMatrix: char.matrix,
      fc1Weight: fc1W.matrix,
      fc1Bias: fc1B.vec,
      fc2Weight: fc2W.matrix,
      fc2Bias: fc2B.vec,
    },
  }
}

/** Populate one model input row of length `weights.inDim` at `targetOffset`. */
export function writeFeatureVector(
  weights: DecodedWeights,
  sample: Pick<NormalizedAccNameInput, 'role' | 'accName' | 'context'>,
  target: Float32Array,
  targetOffset = 0,
): void {
  const { meta } = weights
  const vocab = meta.vocab
  const wName = tokenizeWords(sample.accName).map(t => vocab[t] ?? 0)
  const wAdj = tokenizeWords(sample.context.adjacentVisibleTextNoSelf).map(t => vocab[t] ?? 0)
  const cHashes = extractCharHashes(sample.accName, meta.charBuckets)
  const ruleFeats = extractRuleFeatures(sample)

  const vName = poolMatrixRows(wName, weights.wordMatrix, meta.wordDim, true)
  const vAdj = poolMatrixRows(wAdj, weights.wordMatrix, meta.wordDim, true)
  const vChar = poolMatrixRows(cHashes, weights.charMatrix, meta.charDim, false)

  let o = targetOffset
  target.set(vName, o)
  o += meta.wordDim
  target.set(vAdj, o)
  o += meta.wordDim
  target[o++] = dot(vName, vAdj)
  target.set(vChar, o)
  o += meta.charDim
  target.set(ruleFeats, o)
}

/** Apply temperature-scaled softmax and map probabilities to a tagged AuditOutcome. */
export function logitsToPrediction(
  meta: ModelMeta,
  logits: Float32Array,
  thresholds?: ModelThresholds,
): RawPrediction {
  const numClasses = meta.classes.length
  const invT = 1 / meta.temperature
  let maxScaled = -Infinity
  for (let r = 0; r < numClasses; r++) {
    const scaled = logits[r] * invT
    if (scaled > maxScaled)
      maxScaled = scaled
  }

  const probs = new Float32Array(numClasses)
  let expSum = 0
  for (let r = 0; r < numClasses; r++) {
    const e = Math.exp(logits[r] * invT - maxScaled)
    probs[r] = e
    expSum += e
  }
  for (let r = 0; r < numClasses; r++)
    probs[r] /= expSum

  const failProb = 1 - probs[0]
  let bestDefectIdx = 1
  for (let r = 2; r < numClasses; r++) {
    if (probs[r] > probs[bestDefectIdx])
      bestDefectIdx = r
  }
  const defect = meta.classes[bestDefectIdx] as Exclude<DefectClass, 'ok'>
  const failThreshold = thresholds?.failThreshold ?? meta.failThreshold
  const reviewThreshold = thresholds?.reviewThreshold ?? meta.reviewThreshold

  const outcome: AuditOutcome = failProb >= failThreshold
    ? {
        _tag: 'Flag',
        status: 'fail',
        defect,
        confidence: failProb,
        reason: describeDefect(defect),
        ruleId: 'gpu-a11y/model',
        source: 'model',
      }
    : failProb >= reviewThreshold
      ? {
          _tag: 'Flag',
          status: 'review',
          defect,
          confidence: failProb,
          reason: `Review suggested: ${describeDefect(defect).toLowerCase()}`,
          ruleId: 'gpu-a11y/model',
          source: 'model',
        }
      : {
          _tag: 'Pass',
          status: 'pass',
          defect: 'ok',
          confidence: probs[0],
          reason: 'Below review threshold',
        }

  return { logits, probs, failProb, outcome }
}

function describeDefect(defect: Exclude<DefectClass, 'ok'>): string {
  switch (defect) {
    case 'visual-not-functional':
      return 'Interactive control describes icon appearance instead of its action'
    case 'redundant-with-context':
      return 'Accessible name repeats surrounding visible text'
    case 'generic-placeholder':
      return 'Accessible name uses generic placeholder wording'
    case 'ai-slop-verbose':
      return 'Alt text is overly verbose or formulaic'
    case 'filename-or-code':
      return 'Accessible name looks like a filename or code identifier'
    case 'ambiguous-in-context':
      return 'Accessible name is ambiguous in its surrounding context'
  }
}

/** Create a synchronous zero-dependency CPU model from pre-loaded meta and int8 weight bytes. */
export function createCpuModel(
  meta: ModelMeta,
  rawBytes: Uint8Array,
  defaultThresholds?: ModelThresholds,
): Result<SemanticModel, ModelLoadError> {
  const decoded = decodeModelWeights(meta, rawBytes)
  if (decoded._tag === 'Err')
    return decoded

  const w = decoded.value
  const xBuf = new Float32Array(w.inDim)
  const hBuf = new Float32Array(meta.hiddenDim)

  function predict(sample: NormalizedAccNameInput, thresholds?: ModelThresholds): RawPrediction {
    writeFeatureVector(w, sample, xBuf, 0)

    for (let r = 0; r < meta.hiddenDim; r++) {
      let sum = w.fc1Bias[r]
      const base = r * w.inDim
      for (let c = 0; c < w.inDim; c++)
        sum += w.fc1Weight[base + c] * xBuf[c]
      hBuf[r] = sum > 0 ? sum : 0
    }

    const logits = new Float32Array(w.numClasses)
    for (let r = 0; r < w.numClasses; r++) {
      let sum = w.fc2Bias[r]
      const base = r * meta.hiddenDim
      for (let c = 0; c < meta.hiddenDim; c++)
        sum += w.fc2Weight[base + c] * hBuf[c]
      logits[r] = sum
    }

    return logitsToPrediction(meta, logits, thresholds ?? defaultThresholds)
  }

  return {
    _tag: 'Ok',
    value: {
      backend: 'cpu',
      meta,
      predict,
      predictBatch(inputs, thresholds) {
        return inputs.map(item => predict(item, thresholds))
      },
    },
  }
}
