import type { ModelLoadError, ModelMeta, ModelThresholds, Result, SemanticModel } from './types.ts'
import { existsSync, readFileSync } from 'node:fs'
import { readFile } from 'node:fs/promises'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { createCpuModel } from './model-cpu.ts'

let cachedDefaultModel: Result<SemanticModel, ModelLoadError> | undefined

function resolveWeightFiles(dir: string): { metaFile: string, binFile: string } {
  if (existsSync(join(dir, 'meta_v8.json')) && existsSync(join(dir, 'gpu_a11y_v8_int8.bin')))
    return { metaFile: 'meta_v8.json', binFile: 'gpu_a11y_v8_int8.bin' }
  return { metaFile: 'meta_v4.json', binFile: 'gpu_a11y_v4_int8.bin' }
}

function getDefaultWeightsDir(): string {
  let dir = dirname(fileURLToPath(import.meta.url))
  for (let i = 0; i < 4; i++) {
    const candidate = join(dir, 'weights')
    if (existsSync(join(candidate, 'meta_v8.json')) || existsSync(join(candidate, 'meta_v4.json')))
      return candidate
    dir = dirname(dir)
  }
  return fileURLToPath(new URL('../weights/', import.meta.url))
}

/** Load the bundled 4-head FiLM-ResMLP int8 model synchronously from disk (cached after first load). */
export function loadDefaultModelSync(thresholds?: ModelThresholds): Result<SemanticModel, ModelLoadError> {
  if (!thresholds && cachedDefaultModel)
    return cachedDefaultModel

  const dir = getDefaultWeightsDir()
  const { metaFile, binFile } = resolveWeightFiles(dir)
  let metaText: string
  let rawBytes: Uint8Array
  try {
    metaText = readFileSync(join(dir, metaFile), 'utf8')
    rawBytes = new Uint8Array(readFileSync(join(dir, binFile)))
  }
  catch (err) {
    return {
      _tag: 'Err',
      error: {
        code: 'IoError',
        message: `Could not read bundled weights from ${dir}: ${err instanceof Error ? err.message : String(err)}`,
      },
    }
  }

  const meta = JSON.parse(metaText) as ModelMeta
  const result = createCpuModel(meta, rawBytes, thresholds)
  if (!thresholds)
    cachedDefaultModel = result
  return result
}

/** Load model weights (v8 or v4) from a custom local directory. */
export async function loadModelFromDir(
  weightsDir: string,
  thresholds?: ModelThresholds,
): Promise<Result<SemanticModel, ModelLoadError>> {
  const { metaFile, binFile } = resolveWeightFiles(weightsDir)
  let metaText: string
  let rawBytes: Uint8Array
  try {
    const [m, b] = await Promise.all([
      readFile(join(weightsDir, metaFile), 'utf8'),
      readFile(join(weightsDir, binFile)),
    ])
    metaText = m
    rawBytes = new Uint8Array(b)
  }
  catch (err) {
    return {
      _tag: 'Err',
      error: {
        code: 'IoError',
        message: `Could not read weights from ${weightsDir}: ${err instanceof Error ? err.message : String(err)}`,
      },
    }
  }

  const meta = JSON.parse(metaText) as ModelMeta
  return createCpuModel(meta, rawBytes, thresholds)
}
