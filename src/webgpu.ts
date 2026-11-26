import type {
  AsyncSemanticModel,
  ModelLoadError,
  ModelMeta,
  ModelThresholds,
  NormalizedAccNameInput,
  RawPrediction,
  Result,
} from './types.ts'
import { decodeModelWeights, logitsToPrediction, writeFeatureVector } from './model-cpu.ts'

/** Minimal WebGPU structural types to stay zero-dependency without @webgpu/types. */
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

/**
 * WGSL compute shader executing the exact 2-layer ReLU MLP (inDim -> hiddenDim -> numClasses)
 * across a batch of accessible-name feature vectors in a single compute pass.
 */
export const MLP_WGSL_SHADER = /* wgsl */ `
struct Params {
  batchSize: u32,
  inDim: u32,
  hiddenDim: u32,
  numClasses: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> inputs: array<f32>;
@group(0) @binding(2) var<storage, read> fc1Weight: array<f32>;
@group(0) @binding(3) var<storage, read> fc1Bias: array<f32>;
@group(0) @binding(4) var<storage, read> fc2Weight: array<f32>;
@group(0) @binding(5) var<storage, read> fc2Bias: array<f32>;
@group(0) @binding(6) var<storage, read_write> outputs: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= params.batchSize) {
    return;
  }

  let inBase = idx * params.inDim;
  var hidden: array<f32, 128>;
  for (var h: u32 = 0u; h < params.hiddenDim; h = h + 1u) {
    var acc = fc1Bias[h];
    let wBase = h * params.inDim;
    for (var c: u32 = 0u; c < params.inDim; c = c + 1u) {
      acc = acc + fc1Weight[wBase + c] * inputs[inBase + c];
    }
    hidden[h] = max(acc, 0.0);
  }

  let outBase = idx * params.numClasses;
  for (var k: u32 = 0u; k < params.numClasses; k = k + 1u) {
    var acc = fc2Bias[k];
    let wBase = k * params.hiddenDim;
    for (var h: u32 = 0u; h < params.hiddenDim; h = h + 1u) {
      acc = acc + fc2Weight[wBase + h] * hidden[h];
    }
    outputs[outBase + k] = acc;
  }
}
`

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

/** Create an optional WebGPU compute backend running the exact MLP in WGSL. */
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
  if (meta.hiddenDim > 128) {
    return {
      _tag: 'Err',
      error: { code: 'InvalidFormat', message: `WGSL shader supports hiddenDim <= 128, got ${meta.hiddenDim}` },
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
  const module = device.createShaderModule({ code: MLP_WGSL_SHADER })
  const pipeline = device.createComputePipeline({
    layout: 'auto',
    compute: { module, entryPoint: 'main' },
  })
  const bindGroupLayout = pipeline.getBindGroupLayout(0)

  const fc1WBuf = createStaticStorageBuffer(device, w.fc1Weight)
  const fc1BBuf = createStaticStorageBuffer(device, w.fc1Bias)
  const fc2WBuf = createStaticStorageBuffer(device, w.fc2Weight)
  const fc2BBuf = createStaticStorageBuffer(device, w.fc2Bias)
  const paramsBuf = device.createBuffer({
    size: 16,
    usage: GPU_BUFFER_USAGE.UNIFORM | GPU_BUFFER_USAGE.COPY_DST,
  })

  async function predictBatch(
    inputs: readonly NormalizedAccNameInput[],
    thresholds?: ModelThresholds,
  ): Promise<RawPrediction[]> {
    const batchSize = inputs.length
    if (batchSize === 0)
      return []

    const hostInput = new Float32Array(batchSize * w.inDim)
    for (let i = 0; i < batchSize; i++)
      writeFeatureVector(w, inputs[i], hostInput, i * w.inDim)

    const paramsData = new Uint32Array([batchSize, w.inDim, meta.hiddenDim, w.numClasses])
    device.queue.writeBuffer(paramsBuf, 0, paramsData)

    const inputBuf = createStaticStorageBuffer(device, hostInput)
    const outBytes = batchSize * w.numClasses * 4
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
        { binding: 1, resource: { buffer: inputBuf } },
        { binding: 2, resource: { buffer: fc1WBuf } },
        { binding: 3, resource: { buffer: fc1BBuf } },
        { binding: 4, resource: { buffer: fc2WBuf } },
        { binding: 5, resource: { buffer: fc2BBuf } },
        { binding: 6, resource: { buffer: outputBuf } },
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

    inputBuf.destroy()
    outputBuf.destroy()
    readbackBuf.destroy()

    const results: RawPrediction[] = []
    for (let i = 0; i < batchSize; i++) {
      const slice = allLogits.slice(i * w.numClasses, (i + 1) * w.numClasses)
      results.push(logitsToPrediction(meta, slice, thresholds ?? defaultThresholds))
    }
    return results
  }

  return {
    _tag: 'Ok',
    value: {
      backend: 'webgpu',
      meta,
      predictBatch,
      dispose() {
        fc1WBuf.destroy()
        fc1BBuf.destroy()
        fc2WBuf.destroy()
        fc2BBuf.destroy()
        paramsBuf.destroy()
        device.destroy?.()
      },
    },
  }
}
