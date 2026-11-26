/**
 * WGSL compute shader executing the v4 2-block FiLM Pre-RMSNorm Residual SiLU trunk
 * plus any selected bottleneck head (192 -> 48 SiLU -> K) in a single GPU compute pass.
 *
 * Uses only 4 storage buffers (well below WebGPU's universal maxStorageBuffersPerShaderStage = 8)
 * by packing all static weights into one contiguous float32 storage buffer with uniform offsets.
 */
export const V4_FILM_RESMLP_WGSL = /* wgsl */ `
struct Params {
  batchSize: u32,
  textInDim: u32,
  ruleDim: u32,
  trunkDim: u32,
  headHidden: u32,
  numClasses: u32,
  rmsEpsBits: u32,
  offTextProjW: u32,
  offTextProjB: u32,
  offFilmProjW: u32,
  offFilmProjB: u32,
  offNorm1W: u32,
  offNorm2W: u32,
  offResFcW: u32,
  offResFcB: u32,
  offHeadFc1W: u32,
  offHeadFc1B: u32,
  offHeadFc2W: u32,
  offHeadFc2B: u32,
  _pad: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> textIn: array<f32>;
@group(0) @binding(2) var<storage, read> ruleIn: array<f32>;
@group(0) @binding(3) var<storage, read> weights: array<f32>;
@group(0) @binding(4) var<storage, read_write> outputs: array<f32>;

fn silu(x: f32) -> f32 {
  return x / (1.0 + exp(-x));
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= params.batchSize) {
    return;
  }

  let eps = bitcast<f32>(params.rmsEpsBits);
  let tBase = idx * params.textInDim;
  let rBase = idx * params.ruleDim;

  var h0: array<f32, 256>;
  var sq0: f32 = 0.0;
  for (var i: u32 = 0u; i < params.trunkDim; i = i + 1u) {
    var acc = weights[params.offTextProjB + i];
    let wBase = params.offTextProjW + i * params.textInDim;
    for (var c: u32 = 0u; c < params.textInDim; c = c + 1u) {
      acc = acc + weights[wBase + c] * textIn[tBase + c];
    }
    h0[i] = acc;
    sq0 = sq0 + acc * acc;
  }
  let invRms0 = inverseSqrt(sq0 / f32(params.trunkDim) + eps);

  var h1: array<f32, 256>;
  var sq1: f32 = 0.0;
  for (var i: u32 = 0u; i < params.trunkDim; i = i + 1u) {
    var gamma = weights[params.offFilmProjB + i];
    var beta = weights[params.offFilmProjB + params.trunkDim + i];
    let gBase = params.offFilmProjW + i * params.ruleDim;
    let bBase = params.offFilmProjW + (params.trunkDim + i) * params.ruleDim;
    for (var c: u32 = 0u; c < params.ruleDim; c = c + 1u) {
      let rv = ruleIn[rBase + c];
      gamma = gamma + weights[gBase + c] * rv;
      beta = beta + weights[bBase + c] * rv;
    }
    let normed = h0[i] * invRms0 * weights[params.offNorm1W + i];
    let v = h0[i] + silu(normed * (1.0 + gamma) + beta);
    h1[i] = v;
    sq1 = sq1 + v * v;
  }
  let invRms1 = inverseSqrt(sq1 / f32(params.trunkDim) + eps);

  var normed1: array<f32, 256>;
  for (var i: u32 = 0u; i < params.trunkDim; i = i + 1u) {
    normed1[i] = h1[i] * invRms1 * weights[params.offNorm2W + i];
  }

  var trunk: array<f32, 256>;
  for (var i: u32 = 0u; i < params.trunkDim; i = i + 1u) {
    var acc = weights[params.offResFcB + i];
    let wBase = params.offResFcW + i * params.trunkDim;
    for (var c: u32 = 0u; c < params.trunkDim; c = c + 1u) {
      acc = acc + weights[wBase + c] * normed1[c];
    }
    trunk[i] = h1[i] + silu(acc);
  }

  var hh: array<f32, 64>;
  for (var i: u32 = 0u; i < params.headHidden; i = i + 1u) {
    var acc = weights[params.offHeadFc1B + i];
    let wBase = params.offHeadFc1W + i * params.trunkDim;
    for (var c: u32 = 0u; c < params.trunkDim; c = c + 1u) {
      acc = acc + weights[wBase + c] * trunk[c];
    }
    hh[i] = silu(acc);
  }

  let outBase = idx * params.numClasses;
  for (var k: u32 = 0u; k < params.numClasses; k = k + 1u) {
    var acc = weights[params.offHeadFc2B + k];
    let wBase = params.offHeadFc2W + k * params.headHidden;
    for (var i: u32 = 0u; i < params.headHidden; i = i + 1u) {
      acc = acc + weights[wBase + i] * hh[i];
    }
    outputs[outBase + k] = acc;
  }
}
`
