import type {
  AsyncSemanticModel,
  HeadSample,
  ModelLoadError,
  ModelMeta,
  ModelThresholds,
  RawPrediction,
  Result,
  V4HeadName,
} from './types.ts'
import { decodeModelWeights, logitsToPrediction, writeV4FeatureVectors } from './model-cpu.ts'
import { V4_FILM_RESMLP_WGSL } from './webgpu-v4.ts'

export const MLP_WGSL_SHADER = V4_FILM_RESMLP_WGSL

interface GpuBufferLike {
  getMappedRange: () => ArrayBuffer
  mapAsync: (mode: number) => Promise<void>
  unmap: () => void
  destroy: () => void
}

interface GpuDeviceLike {
  createShaderModule: (descriptor: { code: string }) => unknown
  createComputePipeline: (descriptor: { layout: 'auto', compute: { module: unknown, entryPoint: string } }) => {
    getBindGroupLayout: (index: number) => unknown
  }
  createBuffer: (descriptor: { size: number, usage: number, mappedAtCreation?: boolean }) => GpuBufferLike
  createBindGroup: (descriptor: { layout: unknown, entries: Array<{ binding: number, resource: { buffer: GpuBufferLike } }> }) => unknown
  createCommandEncoder: () => {
    beginComputePass: () => {
      setPipeline: (pipeline: unknown) => void
      setBindGroup: (index: number, group: unknown) => void
      dispatchWorkgroups: (x: number) => void
      end: () => void
    }
    copyBufferToBuffer: (src: GpuBufferLike, srcOffset: number, dst: GpuBufferLike, dstOffset: number, size: number) => void
    finish: () => unknown
  }
  queue: {
    writeBuffer: (buffer: GpuBufferLike, offset: number, data: ArrayBufferView) => void
    submit: (commands: unknown[]) => void
  }
  destroy?: () => void
}

interface NavigatorGpuLike {
  requestAdapter: () => Promise<{ requestDevice: () => Promise<GpuDeviceLike> } | null>
}

const GPU_BUFFER_USAGE = {
  MAP_READ: 0x0001,
  COPY_SRC: 0x0004,
  COPY_DST: 0x0008,
  UNIFORM: 0x0040,
  STORAGE: 0x0080,
} as const

const GPU_MAP_MODE_READ = 0x0001

function getNavigatorGpu(): NavigatorGpuLike | undefined {
  const nav = (globalThis as { navigator?: { gpu?: NavigatorGpuLike } }).navigator
  return nav?.gpu
}

/** Check whether WebGPU is available in the current runtime. */
export function isWebGpuSupported(): boolean {
  return typeof getNavigatorGpu()?.requestAdapter === 'function'
}

function createStaticStorageBuffer(device: GpuDeviceLike, data: Float32Array): GpuBufferLike {
  const buffer = device.createBuffer({
    size: Math.max(4, data.byteLength),
    usage: GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST,
  })
  device.queue.writeBuffer(buffer, 0, data)
  return buffer
}

function f32ToU32Bits(v: number): number {
  const buf = new ArrayBuffer(4)
  new Float32Array(buf)[0] = v
  return new Uint32Array(buf)[0]
}

/** Create an optional WebGPU compute backend running the v4 2-block FiLM-ResMLP across all 4 heads. */
export async function createWebGpuModel(
  meta: ModelMeta,
  rawBytes: Uint8Array,
  defaultThresholds?: ModelThresholds,
): Promise<Result<AsyncSemanticModel, ModelLoadError>> {
  const gpu = getNavigatorGpu()
  if (!gpu) {
    return {
      _tag: 'Err',
      error: { code: 'WebGpuUnavailable', message: 'WebGPU (navigator.gpu) is unavailable in this runtime' },
    }
  }

  const decoded = decodeModelWeights(meta, rawBytes)
  if (decoded._tag === 'Err')
    return decoded

  const w = decoded.value
  if (meta.trunkDim > 256) {
    return {
      _tag: 'Err',
      error: { code: 'InvalidFormat', message: `WGSL shader supports trunkDim <= 256, got ${meta.trunkDim}` },
    }
  }

  const adapter = await gpu.requestAdapter()
  if (!adapter) {
    return {
      _tag: 'Err',
      error: { code: 'WebGpuUnavailable', message: 'No WebGPU adapter available on this device' },
    }
  }

  const device = await adapter.requestDevice()
  const module = device.createShaderModule({ code: V4_FILM_RESMLP_WGSL })
  const pipeline = device.createComputePipeline({
    layout: 'auto',
    compute: { module, entryPoint: 'main' },
  })
  const bindGroupLayout = pipeline.getBindGroupLayout(0)

  // Pack all trunk + head tensors into one contiguous float32 buffer to stay within WebGPU's 8-buffer limit.
  const chunks: Float32Array[] = []
  let totalFloats = 0
  function appendChunk(arr: Float32Array): number {
    const off = totalFloats
    chunks.push(arr)
    totalFloats += arr.length
    return off
  }

  const offTextProjW = appendChunk(w.textProjWeight)
  const offTextProjB = appendChunk(w.textProjBias)
  const offFilmProjW = appendChunk(w.filmProjWeight)
  const offFilmProjB = appendChunk(w.filmProjBias)
  const offNorm1W = appendChunk(w.norm1Weight)
  const offNorm2W = appendChunk(w.norm2Weight)
  const offResFcW = appendChunk(w.resFcWeight)
  const offResFcB = appendChunk(w.resFcBias)

  const headOffsets = {} as Record<V4HeadName, { fc1W: number, fc1B: number, fc2W: number, fc2B: number }>
  for (const h of meta.headOrder) {
    const hw = w.heads[h]
    headOffsets[h] = {
      fc1W: appendChunk(hw.fc1Weight),
      fc1B: appendChunk(hw.fc1Bias),
      fc2W: appendChunk(hw.fc2Weight),
      fc2B: appendChunk(hw.fc2Bias),
    }
  }

  const packedWeights = new Float32Array(totalFloats)
  let cursor = 0
  for (const chunk of chunks) {
    packedWeights.set(chunk, cursor)
    cursor += chunk.length
  }

  const weightsBuf = createStaticStorageBuffer(device, packedWeights)
  const paramsBuf = device.createBuffer({
    size: 80,
    usage: GPU_BUFFER_USAGE.UNIFORM | GPU_BUFFER_USAGE.COPY_DST,
  })
  const rmsEpsBits = f32ToU32Bits(meta.rmsEps)

  async function predictHeadBatch(
    head: V4HeadName,
    samples: readonly HeadSample[],
    thresholds?: ModelThresholds,
  ): Promise<RawPrediction[]> {
    const batchSize = samples.length
    if (batchSize === 0)
      return []

    const hw = w.heads[head]
    const ho = headOffsets[head]
    const hostText = new Float32Array(batchSize * w.textInDim)
    const hostRule = new Float32Array(batchSize * meta.numRuleFeatures)
    for (let i = 0; i < batchSize; i++)
      writeV4FeatureVectors(w, samples[i], hostText, i * w.textInDim, hostRule, i * meta.numRuleFeatures)

    const paramsData = new Uint32Array([
      batchSize,
      w.textInDim,
      meta.numRuleFeatures,
      meta.trunkDim,
      hw.hiddenDim,
      hw.numClasses,
      rmsEpsBits,
      offTextProjW,
      offTextProjB,
      offFilmProjW,
      offFilmProjB,
      offNorm1W,
      offNorm2W,
      offResFcW,
      offResFcB,
      ho.fc1W,
      ho.fc1B,
      ho.fc2W,
      ho.fc2B,
      0,
    ])
    device.queue.writeBuffer(paramsBuf, 0, paramsData)

    const textInBuf = createStaticStorageBuffer(device, hostText)
    const ruleInBuf = createStaticStorageBuffer(device, hostRule)
    const outBytes = batchSize * hw.numClasses * 4
    const outputBuf = device.createBuffer({
      size: outBytes,
      usage: GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_SRC,
    })
    const readbackBuf = device.createBuffer({
      size: outBytes,
      usage: GPU_BUFFER_USAGE.MAP_READ | GPU_BUFFER_USAGE.COPY_DST,
    })

    const bindGroup = device.createBindGroup({
      layout: bindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: paramsBuf } },
        { binding: 1, resource: { buffer: textInBuf } },
        { binding: 2, resource: { buffer: ruleInBuf } },
        { binding: 3, resource: { buffer: weightsBuf } },
        { binding: 4, resource: { buffer: outputBuf } },
      ],
    })

    const encoder = device.createCommandEncoder()
    const pass = encoder.beginComputePass()
    pass.setPipeline(pipeline)
    pass.setBindGroup(0, bindGroup)
    pass.dispatchWorkgroups(Math.ceil(batchSize / 64))
    pass.end()
    encoder.copyBufferToBuffer(outputBuf, 0, readbackBuf, 0, outBytes)
    device.queue.submit([encoder.finish()])

    await readbackBuf.mapAsync(GPU_MAP_MODE_READ)
    const allLogits = new Float32Array(readbackBuf.getMappedRange().slice(0))
    readbackBuf.unmap()

    textInBuf.destroy()
    ruleInBuf.destroy()
    outputBuf.destroy()
    readbackBuf.destroy()

    const results: RawPrediction[] = []
    for (let i = 0; i < batchSize; i++) {
      const slice = allLogits.slice(i * hw.numClasses, (i + 1) * hw.numClasses)
      results.push(logitsToPrediction(meta, head, samples[i], slice, thresholds ?? defaultThresholds))
    }
    return results
  }

  return {
    _tag: 'Ok',
    value: {
      backend: 'webgpu',
      meta,
      predictHeadBatch,
      predictBatch(inputs, thresholds) {
        return predictHeadBatch(
          'accname',
          inputs.map(item => ({
            role: item.role,
            primaryText: item.accName,
            secondaryText: item.context.adjacentVisibleTextNoSelf,
            context: item.context,
          })),
          thresholds,
        )
      },
      dispose() {
        weightsBuf.destroy()
        paramsBuf.destroy()
        device.destroy?.()
      },
    },
  }
}
