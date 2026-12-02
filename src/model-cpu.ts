import type {
  AuditOutcome,
  DefectClass,
  HeadSample,
  ModelLoadError,
  ModelMeta,
  ModelThresholds,
  NormalizedAccNameInput,
  RawPrediction,
  Result,
  SemanticModel,
  V4HeadName,
} from './types.ts'
import { extractCharHashesV4, extractV4Features, extractV8RuleFeatures, extractV9RuleFeatures, extractV10RuleFeatures, tokenizeUrlV8, tokenizeWordsV4 } from './features-v4.ts'
import { sha256Hex } from './sha256.ts'
import { resolveWcagReference } from './wcag.ts'

export interface DecodedHeadWeights {
  fc1Weight: Float32Array
  fc1Bias: Float32Array
  fc2Weight: Float32Array
  fc2Bias: Float32Array
  hiddenDim: number
  numClasses: number
}

export interface DecodedWeights {
  meta: ModelMeta
  textInDim: number
  wordMatrix: Float32Array
  charMatrix: Float32Array
  textProjWeight: Float32Array
  textProjBias: Float32Array
  filmProjWeight: Float32Array
  filmProjBias: Float32Array
  norm1Weight: Float32Array
  norm2Weight: Float32Array
  resFcWeight: Float32Array
  resFcBias: Float32Array
  heads: Record<V4HeadName, DecodedHeadWeights>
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

function silu(x: number): number {
  return x / (1 + Math.exp(-x))
}

function rmsNorm(input: Float32Array, weight: Float32Array, eps: number, out: Float32Array): void {
  let sq = 0
  for (let i = 0; i < input.length; i++)
    sq += input[i] * input[i]
  const invRms = 1 / Math.sqrt(sq / input.length + eps)
  for (let i = 0; i < input.length; i++)
    out[i] = input[i] * invRms * weight[i]
}

function linear(x: Float32Array, w: Float32Array, b: Float32Array, rows: number, cols: number, out: Float32Array): void {
  for (let r = 0; r < rows; r++) {
    let sum = b[r]
    const base = r * cols
    for (let c = 0; c < cols; c++)
      sum += w[base + c] * x[c]
    out[r] = sum
  }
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
    case 'label-in-name-mismatch':
      return 'Accessible name does not contain the visible label text'
    case 'filename-or-code':
      return 'Accessible name looks like a filename or code identifier'
    case 'ambiguous-in-context':
      return 'Accessible name is ambiguous in its surrounding context'
    case 'role-echo-in-label':
      return 'aria-label redundantly repeats the element ARIA role'
    case 'meaningless-landmark-or-dialog':
      return 'Landmark or dialog aria-label uses a generic container name'
    case 'label-placeholder-contradiction':
      return 'Input aria-label contradicts its placeholder'
    case 'paraphrased-label-echo':
      return 'Description merely restates the field label without adding information'
    case 'vague-error-or-filler':
      return 'Error or description is too vague to help the user fix the issue'
    case 'assertive-abuse':
      return 'Routine or success update interrupts screen readers via alert/assertive live region'
    case 'context-free-status':
      return 'Live-region announcement is too terse to understand without visual context'
  }
}

/** Verify SHA-256 and dequantize the v4, v8, or v9 4-head FiLM-ResMLP int8 binary buffer. */
export function decodeModelWeights(meta: ModelMeta, rawBytes: Uint8Array): Result<DecodedWeights, ModelLoadError> {
  if (
    meta.format !== 'm2v-film-resmlp-int8-v4'
    && meta.format !== 'm2v-colbert-film-int8-v8'
    && meta.format !== 'm2v-colbert-film-int8-v9'
    && meta.format !== 'm2v-colbert-film-int8-v10'
  ) {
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

  const isColbert = meta.format === 'm2v-colbert-film-int8-v8' || meta.format === 'm2v-colbert-film-int8-v9' || meta.format === 'm2v-colbert-film-int8-v10'
  const textInDim = isColbert
    ? meta.wordDim * 7 + 11 + meta.charDim
    : meta.wordDim * 4 + 1 + meta.charDim
  const textProjW = readRowwiseInt8ToFloat32(view, rawBytes, pos, meta.trunkDim, textInDim)
  pos = textProjW.nextOffset
  const textProjB = readFloat32Vec(view, pos, meta.trunkDim)
  pos = textProjB.nextOffset

  const filmProjW = readRowwiseInt8ToFloat32(view, rawBytes, pos, meta.trunkDim * 2, meta.numRuleFeatures)
  pos = filmProjW.nextOffset
  const filmProjB = readFloat32Vec(view, pos, meta.trunkDim * 2)
  pos = filmProjB.nextOffset

  const norm1W = readFloat32Vec(view, pos, meta.trunkDim)
  pos = norm1W.nextOffset
  const norm2W = readFloat32Vec(view, pos, meta.trunkDim)
  pos = norm2W.nextOffset

  const resFcW = readRowwiseInt8ToFloat32(view, rawBytes, pos, meta.trunkDim, meta.trunkDim)
  pos = resFcW.nextOffset
  const resFcB = readFloat32Vec(view, pos, meta.trunkDim)
  pos = resFcB.nextOffset

  const heads = {} as Record<V4HeadName, DecodedHeadWeights>
  for (const h of meta.headOrder) {
    const hm = meta.heads[h]
    const numClasses = hm.classes.length
    const fc1W = readRowwiseInt8ToFloat32(view, rawBytes, pos, hm.hiddenDim, meta.trunkDim)
    pos = fc1W.nextOffset
    const fc1B = readFloat32Vec(view, pos, hm.hiddenDim)
    pos = fc1B.nextOffset
    const fc2W = readRowwiseInt8ToFloat32(view, rawBytes, pos, numClasses, hm.hiddenDim)
    pos = fc2W.nextOffset
    const fc2B = readFloat32Vec(view, pos, numClasses)
    pos = fc2B.nextOffset
    heads[h] = {
      fc1Weight: fc1W.matrix,
      fc1Bias: fc1B.vec,
      fc2Weight: fc2W.matrix,
      fc2Bias: fc2B.vec,
      hiddenDim: hm.hiddenDim,
      numClasses,
    }
  }

  return {
    _tag: 'Ok',
    value: {
      meta,
      textInDim,
      wordMatrix: word.matrix,
      charMatrix: char.matrix,
      textProjWeight: textProjW.matrix,
      textProjBias: textProjB.vec,
      filmProjWeight: filmProjW.matrix,
      filmProjBias: filmProjB.vec,
      norm1Weight: norm1W.vec,
      norm2Weight: norm2W.vec,
      resFcWeight: resFcW.matrix,
      resFcBias: resFcB.vec,
      heads,
    },
  }
}

function dotVec(a: Float32Array, b: Float32Array): number {
  let sum = 0
  for (let d = 0; d < a.length; d++)
    sum += a[d] * b[d]
  return sum
}

function rowNorm(mat: Float32Array, row: number, dim: number): number {
  let sq = 0
  const base = row * dim
  for (let d = 0; d < dim; d++) {
    const v = mat[base + d]
    sq += v * v
  }
  const n = Math.sqrt(sq)
  return n > 1e-8 ? n : 1e-8
}

function colbertMaxSim(
  idsA: readonly number[],
  idsB: readonly number[],
  wordMatrix: Float32Array,
  dim: number,
): readonly [number, number, number] {
  const validA = idsA.filter(id => id > 0)
  const validB = idsB.filter(id => id > 0)
  if (validA.length === 0 || validB.length === 0)
    return [0, 0, 0]

  const normsB = validB.map(id => rowNorm(wordMatrix, id, dim))
  let sumMax = 0
  let minMax = 2
  let maxMax = -2

  for (let i = 0; i < validA.length; i++) {
    const rowA = validA[i]
    const baseA = rowA * dim
    const normA = rowNorm(wordMatrix, rowA, dim)
    let best = -2
    for (let j = 0; j < validB.length; j++) {
      const baseB = validB[j] * dim
      let dot = 0
      for (let d = 0; d < dim; d++)
        dot += wordMatrix[baseA + d] * wordMatrix[baseB + d]
      const sim = dot / (normA * normsB[j])
      if (sim > best)
        best = sim
    }
    sumMax += best
    if (best < minMax)
      minMax = best
    if (best > maxMax)
      maxMax = best
  }

  return [sumMax / validA.length, minMax, maxMax]
}

/** Populate the shared text pair vector (`textInDim`) and DOM rule feature vector (v4 28-dim or v8 32-dim). */
export function writeV4FeatureVectors(
  weights: DecodedWeights,
  sample: HeadSample,
  textTarget: Float32Array,
  textOffset: number,
  ruleTarget: Float32Array,
  ruleOffset: number,
): void {
  const { meta } = weights
  const vocab = meta.vocab
  const secondary = sample.secondaryText ?? sample.context?.adjacentVisibleTextNoSelf ?? ''

  if (meta.format === 'm2v-colbert-film-int8-v8' || meta.format === 'm2v-colbert-film-int8-v9' || meta.format === 'm2v-colbert-film-int8-v10') {
    const role = (sample.role || 'img').toLowerCase()
    const urlStr = role === 'button' ? '' : (sample.context?.urlHint ?? '')
    const w1 = tokenizeWordsV4(sample.primaryText).slice(0, 12).map(t => vocab[t] ?? 0)
    const w2 = tokenizeWordsV4(secondary).slice(0, 32).map(t => vocab[t] ?? 0)
    const w3 = tokenizeUrlV8(urlStr).slice(0, 12).map(t => vocab[t] ?? 0)
    const wl = tokenizeWordsV4(sample.context?.fieldsetLegend ?? '').slice(0, 12).map(t => vocab[t] ?? 0)
    const wt = tokenizeWordsV4(sample.context?.tableHeaders ?? '').slice(0, 12).map(t => vocab[t] ?? 0)
    const cHashes = extractCharHashesV4(sample.primaryText, meta.charBuckets).slice(0, 128)
    const rf = meta.format === 'm2v-colbert-film-int8-v10'
      ? extractV10RuleFeatures(sample)
      : meta.format === 'm2v-colbert-film-int8-v9'
        ? extractV9RuleFeatures(sample)
        : extractV8RuleFeatures(sample)

    const v1 = poolMatrixRows(w1, weights.wordMatrix, meta.wordDim, true)
    const v2 = poolMatrixRows(w2, weights.wordMatrix, meta.wordDim, true)
    const v3 = poolMatrixRows(w3, weights.wordMatrix, meta.wordDim, true)
    const vl = poolMatrixRows(wl, weights.wordMatrix, meta.wordDim, true)
    const vt = poolMatrixRows(wt, weights.wordMatrix, meta.wordDim, true)
    const vc = poolMatrixRows(cHashes, weights.charMatrix, meta.charDim, false)

    let o = textOffset
    textTarget.set(v1, o)
    o += meta.wordDim
    textTarget.set(v2, o)
    o += meta.wordDim
    let cos12 = 0
    for (let d = 0; d < meta.wordDim; d++) {
      const prod = v1[d] * v2[d]
      textTarget[o + d] = prod
      cos12 += prod
    }
    o += meta.wordDim
    for (let d = 0; d < meta.wordDim; d++)
      textTarget[o + d] = Math.abs(v1[d] - v2[d])
    o += meta.wordDim

    textTarget.set(v3, o)
    o += meta.wordDim
    let cos13 = 0
    for (let d = 0; d < meta.wordDim; d++) {
      const prod = v1[d] * v3[d]
      textTarget[o + d] = prod
      cos13 += prod
    }
    o += meta.wordDim
    for (let d = 0; d < meta.wordDim; d++)
      textTarget[o + d] = Math.abs(v1[d] - v3[d])
    o += meta.wordDim

    const [ms12Mean, ms12Min, ms12Max] = colbertMaxSim(w1, w2, weights.wordMatrix, meta.wordDim)
    const [ms13Mean, ms13Min, ms13Max] = colbertMaxSim(w1, w3, weights.wordMatrix, meta.wordDim)
    textTarget[o++] = cos12
    textTarget[o++] = cos13
    textTarget[o++] = dotVec(v2, v3)
    textTarget[o++] = dotVec(v1, vl)
    textTarget[o++] = dotVec(v1, vt)
    textTarget[o++] = ms12Mean
    textTarget[o++] = ms12Min
    textTarget[o++] = ms12Max
    textTarget[o++] = ms13Mean
    textTarget[o++] = ms13Min
    textTarget[o++] = ms13Max
    textTarget.set(vc, o)

    ruleTarget.set(rf, ruleOffset)
    return
  }

  const w1 = tokenizeWordsV4(sample.primaryText).map(t => vocab[t] ?? 0)
  const w2 = tokenizeWordsV4(secondary).map(t => vocab[t] ?? 0)
  const cHashes = extractCharHashesV4(sample.primaryText, meta.charBuckets)
  const rf = extractV4Features(sample)

  const v1 = poolMatrixRows(w1, weights.wordMatrix, meta.wordDim, true)
  const v2 = poolMatrixRows(w2, weights.wordMatrix, meta.wordDim, true)
  const vc = poolMatrixRows(cHashes, weights.charMatrix, meta.charDim, false)

  let o = textOffset
  textTarget.set(v1, o)
  o += meta.wordDim
  textTarget.set(v2, o)
  o += meta.wordDim
  let cos = 0
  for (let d = 0; d < meta.wordDim; d++) {
    const prod = v1[d] * v2[d]
    textTarget[o + d] = prod
    cos += prod
  }
  o += meta.wordDim
  for (let d = 0; d < meta.wordDim; d++)
    textTarget[o + d] = Math.abs(v1[d] - v2[d])
  o += meta.wordDim
  textTarget[o++] = cos
  textTarget.set(vc, o)

  ruleTarget.set(rf, ruleOffset)
}

/** Convert raw head logits into calibrated probabilities and a WCAG-invariant AuditOutcome. */
export function logitsToPrediction(
  meta: ModelMeta,
  head: V4HeadName,
  sample: HeadSample,
  logits: Float32Array,
  thresholds?: ModelThresholds,
): RawPrediction {
  const hm = meta.heads[head]
  const numClasses = hm.classes.length
  const invT = 1 / hm.temperature
  let maxScaled = -Infinity
  for (let r = 0; r < numClasses; r++) {
    const sc = logits[r] * invT
    if (sc > maxScaled)
      maxScaled = sc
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

  let failProb = 1 - probs[0]
  let bestDefectIdx = 1
  for (let r = 2; r < numClasses; r++) {
    if (probs[r] > probs[bestDefectIdx])
      bestDefectIdx = r
  }
  let defect: DefectClass = hm.classes[bestDefectIdx]

  // Structural WCAG role invariants for Head 0 (`accname`):
  // - `redundant-with-context` and `ai-slop-verbose` apply only to `img` alt text.
  // - `visual-not-functional` applies only to interactive img/button/link controls (never form inputs or headings).
  if (head === 'accname') {
    const role = sample.role.toLowerCase()
    const isImg = role === 'img'
    const isIconControl = role === 'img' || role === 'button' || role === 'link'
    const isInteractive = Boolean(sample.context?.interactive)
    let suppressed = 0
    const allowed: boolean[] = hm.classes.map((cls, idx) => {
      if (idx === 0)
        return true
      if ((cls === 'redundant-with-context' || cls === 'ai-slop-verbose') && !isImg)
        return false
      if (cls === 'visual-not-functional' && (!isInteractive || !isIconControl))
        return false
      return true
    })
    for (let r = 1; r < numClasses; r++) {
      if (!allowed[r])
        suppressed += probs[r]
    }
    failProb = Math.max(0, 1 - probs[0] - suppressed)
    let bestAllowed = -1
    for (let r = 1; r < numClasses; r++) {
      if (allowed[r] && (bestAllowed === -1 || probs[r] > probs[bestAllowed]))
        bestAllowed = r
    }
    defect = bestAllowed === -1 ? 'ok' : hm.classes[bestAllowed]
  }

  const failThreshold = thresholds?.failThreshold ?? hm.failThreshold
  const reviewThreshold = thresholds?.reviewThreshold ?? hm.reviewThreshold

  const ruleId = `gpu-a11y/${head}`
  const outcome: AuditOutcome = (failProb >= failThreshold && defect !== 'ok')
    ? {
        _tag: 'Flag',
        status: 'fail',
        defect,
        confidence: failProb,
        reason: describeDefect(defect),
        ruleId,
        source: 'model',
        wcag: resolveWcagReference(ruleId, defect),
      }
    : (failProb >= reviewThreshold && defect !== 'ok')
        ? {
            _tag: 'Flag',
            status: 'review',
            defect,
            confidence: failProb,
            reason: `Review suggested: ${describeDefect(defect).toLowerCase()}`,
            ruleId,
            source: 'model',
            wcag: resolveWcagReference(ruleId, defect),
          }
        : {
            _tag: 'Pass',
            status: 'pass',
            defect: 'ok',
            confidence: probs[0],
            reason: 'Below review threshold',
          }

  return { head, logits, probs, failProb, outcome }
}

/** Create a synchronous zero-dependency CPU model for all 4 v4 FiLM-ResMLP heads. */
export function createCpuModel(
  meta: ModelMeta,
  rawBytes: Uint8Array,
  defaultThresholds?: ModelThresholds,
): Result<SemanticModel, ModelLoadError> {
  const decoded = decodeModelWeights(meta, rawBytes)
  if (decoded._tag === 'Err')
    return decoded

  const w = decoded.value
  const textBuf = new Float32Array(w.textInDim)
  const ruleBuf = new Float32Array(meta.numRuleFeatures)
  const h0Buf = new Float32Array(meta.trunkDim)
  const filmBuf = new Float32Array(meta.trunkDim * 2)
  const normBuf = new Float32Array(meta.trunkDim)
  const h1Buf = new Float32Array(meta.trunkDim)
  const resBuf = new Float32Array(meta.trunkDim)
  const trunkBuf = new Float32Array(meta.trunkDim)

  function predictHead(head: V4HeadName, sample: HeadSample, thresholds?: ModelThresholds): RawPrediction {
    writeV4FeatureVectors(w, sample, textBuf, 0, ruleBuf, 0)

    linear(textBuf, w.textProjWeight, w.textProjBias, meta.trunkDim, w.textInDim, h0Buf)
    linear(ruleBuf, w.filmProjWeight, w.filmProjBias, meta.trunkDim * 2, meta.numRuleFeatures, filmBuf)
    rmsNorm(h0Buf, w.norm1Weight, meta.rmsEps, normBuf)
    for (let i = 0; i < meta.trunkDim; i++)
      h1Buf[i] = h0Buf[i] + silu(normBuf[i] * (1 + filmBuf[i]) + filmBuf[meta.trunkDim + i])

    rmsNorm(h1Buf, w.norm2Weight, meta.rmsEps, normBuf)
    linear(normBuf, w.resFcWeight, w.resFcBias, meta.trunkDim, meta.trunkDim, resBuf)
    for (let i = 0; i < meta.trunkDim; i++)
      trunkBuf[i] = h1Buf[i] + silu(resBuf[i])

    const hw = w.heads[head]
    const hh = new Float32Array(hw.hiddenDim)
    linear(trunkBuf, hw.fc1Weight, hw.fc1Bias, hw.hiddenDim, meta.trunkDim, hh)
    for (let i = 0; i < hw.hiddenDim; i++)
      hh[i] = silu(hh[i])

    const logits = new Float32Array(hw.numClasses)
    linear(hh, hw.fc2Weight, hw.fc2Bias, hw.numClasses, hw.hiddenDim, logits)

    return logitsToPrediction(meta, head, sample, logits, thresholds ?? defaultThresholds)
  }

  function predict(sample: NormalizedAccNameInput, thresholds?: ModelThresholds): RawPrediction {
    return predictHead(
      'accname',
      {
        role: sample.role,
        primaryText: sample.accName,
        secondaryText: sample.context.adjacentVisibleTextNoSelf,
        context: sample.context,
      },
      thresholds,
    )
  }

  return {
    _tag: 'Ok',
    value: {
      backend: 'cpu',
      meta,
      predict,
      predictHead,
      predictBatch(inputs, thresholds) {
        return inputs.map(item => predict(item, thresholds))
      },
    },
  }
}
