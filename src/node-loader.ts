import type { ModelLoadError, ModelMeta, ModelThresholds, Result, SemanticModel } from './types.ts'
import { existsSync, readFileSync } from 'node:fs'
import { readFile } from 'node:fs/promises'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { createCpuModel } from './model-cpu.ts'

let cachedDefaultModel: Result<SemanticModel, ModelLoadError> | undefined

function getDefaultWeightsDir(): string {
  // Walk up from import.meta.url so dev (src/), flat dist/, and chunked dist/_chunks/ all resolve weights/.
  let dir = dirname(fileURLToPath(import.meta.url))
  for (let i = 0; i < 4; i++) {
    const candidate = join(dir, 'weights')
    if (existsSync(join(candidate, 'meta.json')))
      return candidate
    dir = dirname(dir)
  }
  return fileURLToPath(new URL('../weights/', import.meta.url))
}

/** Load the bundled 441 KB int8 model synchronously from disk (cached after first load). */
export function loadDefaultModelSync(thresholds?: ModelThresholds): Result<SemanticModel, ModelLoadError> {
  if (!thresholds && cachedDefaultModel)
    return cachedDefaultModel

  const dir = getDefaultWeightsDir()
  let metaText: string
  let rawBytes: Uint8Array
  try {
    metaText = readFileSync(join(dir, 'meta.json'), 'utf8')
    rawBytes = new Uint8Array(readFileSync(join(dir, 'model2vec_mlp_int8.bin')))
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

/** Load model weights from a custom local directory. */
export async function loadModelFromDir(
  weightsDir: string,
  thresholds?: ModelThresholds,
): Promise<Result<SemanticModel, ModelLoadError>> {
  let metaText: string
  let rawBytes: Uint8Array
  try {
    const [m, b] = await Promise.all([
      readFile(join(weightsDir, 'meta.json'), 'utf8'),
      readFile(join(weightsDir, 'model2vec_mlp_int8.bin')),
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
