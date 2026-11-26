import type { Result } from './types.ts'
import { createHash } from 'node:crypto'
import { existsSync, mkdirSync, readFileSync, renameSync, unlinkSync, writeFileSync } from 'node:fs'
import { homedir } from 'node:os'
import { dirname, join } from 'node:path'

export type DeepWeightDtype = 'q8' | 'fp16'

export interface DeepManifestFile {
  readonly path: string
  /** Lowercase hex SHA-256 checksum (empty string skips verification only for custom overrides). */
  readonly sha256: string
  readonly bytes: number
  readonly group: 'common' | 'q8' | 'fp16'
}

export interface DeepModelManifest {
  readonly id: string
  readonly revision: string
  readonly defaultBaseUrl: string
  readonly failThreshold: number
  readonly reviewThreshold: number
  readonly files: readonly DeepManifestFile[]
}

export type DeepManifestError
  = | { readonly _tag: 'HashMismatchError', readonly file: string, readonly expected: string, readonly actual: string }
    | { readonly _tag: 'NetworkError', readonly url: string, readonly status?: number, readonly message: string }
    | { readonly _tag: 'CacheIoError', readonly path: string, readonly message: string }
    | { readonly _tag: 'MissingFilesError', readonly dir: string, readonly missing: readonly string[] }

/**
 * Pinned Tier-2 `accname-deep` ONNX manifest (`BAAI/bge-small-en-v1.5`, MIT).
 * Both CPU/WASM (`onnx/model_quantized.onnx`, MatMul-only int8) and WebGPU (`onnx/model_fp16.onnx`)
 * carry pinned SHA-256 digests so corrupted or tampered weights fail fast with a typed error.
 */
export const DEEP_ACCNAME_MANIFEST: DeepModelManifest = {
  id: 'gpu-a11y/accname-deep-v7',
  revision: 'v7.0.0',
  defaultBaseUrl: 'https://huggingface.co/harlan-zw/gpu-a11y-accname-deep/resolve/v7.0.0',
  failThreshold: 0.85,
  reviewThreshold: 0.70,
  files: [
    { path: 'config.json', sha256: '88a806079683501d1bd7fc694cbffa92714871819c02db10c65c43531e4f25f5', bytes: 1093, group: 'common' },
    { path: 'tokenizer.json', sha256: '1df3266d8f29dd3afdf73a9ee31322104ff93f8575a6bae998be07284b792e89', bytes: 711649, group: 'common' },
    { path: 'tokenizer_config.json', sha256: '649e41f8cf1cb1b67acc193795ccaef07bcaa3c4e0fc7d286ba8255fab79cffa', bytes: 443, group: 'common' },
    { path: 'gpu_a11y_meta.json', sha256: 'ca39146b9b55117f89cc2e9266deabb1c921c9469e5cc437ef091b8b81f84adc', bytes: 3986, group: 'common' },
    { path: 'onnx/model_quantized.onnx', sha256: '4e76d1b3400a75e8d5d3e413dfb29d82716b650a543658425b06c1ef1133693b', bytes: 69665788, group: 'q8' },
    { path: 'onnx/model_fp16.onnx', sha256: '03dfede7389f04586a4852c1bd2246ae1ba9cad8c3b2c0ad3a99cde17f48621c', bytes: 67058423, group: 'fp16' },
  ],
}

export interface DownloadDeepOptions {
  /** Which ONNX weights to fetch (`'q8'` for CPU/WASM, `'fp16'` for WebGPU, `'all'` for both). Defaults to `'q8'`. */
  dtype?: DeepWeightDtype | 'all'
  /** Override destination directory (defaults to `GPU_A11Y_CACHE_DIR` or `~/.cache/gpu-a11y/<revision>`). */
  dir?: string
  /** Override base URL hosting the manifest files (also reads `GPU_A11Y_MODEL_BASE_URL`). */
  baseUrl?: string
  /** Override manifest (useful for custom fine-tunes or tests). */
  manifest?: DeepModelManifest
  /** Injectable fetch implementation for testing or custom proxies. */
  fetchImpl?: typeof fetch
  /** Optional progress callback per file. */
  onProgress?: (event: { file: string, status: 'cached' | 'downloading' | 'verified', bytes?: number }) => void
}

export interface DownloadDeepSuccess {
  readonly dir: string
  readonly files: readonly string[]
  readonly downloaded: number
  readonly cached: number
}

/** Resolve the default cache directory for pinned Tier-2 deep ONNX weights. */
export function getDefaultDeepCacheDir(manifest: DeepModelManifest = DEEP_ACCNAME_MANIFEST): string {
  const envCache = typeof process !== 'undefined' ? process.env?.GPU_A11Y_CACHE_DIR : undefined
  if (envCache)
    return join(envCache, manifest.revision)
  return join(homedir(), '.cache', 'gpu-a11y', manifest.revision)
}

/** Return the manifest file entries required for a given weight dtype. */
export function selectManifestFiles(
  dtype: DeepWeightDtype | 'all',
  manifest: DeepModelManifest = DEEP_ACCNAME_MANIFEST,
): readonly DeepManifestFile[] {
  return manifest.files.filter(f => f.group === 'common' || dtype === 'all' || f.group === dtype)
}

/** Compute lowercase hex SHA-256 for an in-memory byte buffer. */
export function sha256Bytes(bytes: Uint8Array): string {
  return createHash('sha256').update(bytes).digest('hex')
}

/**
 * Verify that all required files for `dtype` exist inside `dir` and match every non-empty
 * SHA-256 digest in `manifest`. Returns a typed error on missing files or checksum mismatch.
 */
export function verifyDeepModelDir(
  dir: string,
  dtype: DeepWeightDtype | 'all' = 'q8',
  manifest: DeepModelManifest = DEEP_ACCNAME_MANIFEST,
): Result<string, DeepManifestError> {
  const required = selectManifestFiles(dtype, manifest)
  const missing: string[] = []
  for (const entry of required) {
    const fullPath = join(dir, entry.path)
    if (!existsSync(fullPath)) {
      missing.push(entry.path)
      continue
    }
    if (entry.sha256) {
      let bytes: Uint8Array
      try {
        bytes = new Uint8Array(readFileSync(fullPath))
      }
      catch (err) {
        return {
          _tag: 'Err',
          error: {
            _tag: 'CacheIoError',
            path: fullPath,
            message: err instanceof Error ? err.message : String(err),
          },
        }
      }
      const actual = sha256Bytes(bytes)
      if (actual !== entry.sha256.toLowerCase()) {
        return {
          _tag: 'Err',
          error: {
            _tag: 'HashMismatchError',
            file: entry.path,
            expected: entry.sha256.toLowerCase(),
            actual,
          },
        }
      }
    }
  }
  if (missing.length > 0) {
    return {
      _tag: 'Err',
      error: { _tag: 'MissingFilesError', dir, missing },
    }
  }
  return { _tag: 'Ok', value: dir }
}

/**
 * Download and SHA-256-verify pinned Tier-2 `accname-deep` ONNX weights into the local cache.
 * Writes each file via a temp file and atomic rename so interrupted downloads never corrupt cache.
 */
const TRAILING_SLASHES_RE = /\/+$/

export async function downloadDeepModel(
  options: DownloadDeepOptions = {},
): Promise<Result<DownloadDeepSuccess, DeepManifestError>> {
  const manifest = options.manifest ?? DEEP_ACCNAME_MANIFEST
  const dtype = options.dtype ?? 'q8'
  const destDir = options.dir ?? getDefaultDeepCacheDir(manifest)
  const envBaseUrl = typeof process !== 'undefined' ? process.env?.GPU_A11Y_MODEL_BASE_URL : undefined
  const baseUrl = (options.baseUrl ?? envBaseUrl ?? manifest.defaultBaseUrl).replace(TRAILING_SLASHES_RE, '')
  const fetchFn = options.fetchImpl ?? globalThis.fetch
  const required = selectManifestFiles(dtype, manifest)

  let downloaded = 0
  let cached = 0
  const verifiedFiles: string[] = []

  for (const entry of required) {
    const targetPath = join(destDir, entry.path)
    if (existsSync(targetPath)) {
      if (!entry.sha256) {
        cached++
        verifiedFiles.push(entry.path)
        options.onProgress?.({ file: entry.path, status: 'cached' })
        continue
      }
      let existingBytes: Uint8Array
      try {
        existingBytes = new Uint8Array(readFileSync(targetPath))
      }
      catch (err) {
        return {
          _tag: 'Err',
          error: {
            _tag: 'CacheIoError',
            path: targetPath,
            message: err instanceof Error ? err.message : String(err),
          },
        }
      }
      if (sha256Bytes(existingBytes) === entry.sha256.toLowerCase()) {
        cached++
        verifiedFiles.push(entry.path)
        options.onProgress?.({ file: entry.path, status: 'cached', bytes: existingBytes.byteLength })
        continue
      }
    }

    const url = `${baseUrl}/${entry.path}`
    options.onProgress?.({ file: entry.path, status: 'downloading' })

    let res: Response
    try {
      res = await fetchFn(url)
    }
    catch (err) {
      return {
        _tag: 'Err',
        error: {
          _tag: 'NetworkError',
          url,
          message: err instanceof Error ? err.message : String(err),
        },
      }
    }

    if (!res.ok) {
      return {
        _tag: 'Err',
        error: {
          _tag: 'NetworkError',
          url,
          status: res.status,
          message: `HTTP ${res.status} ${res.statusText}`,
        },
      }
    }

    const bytes = new Uint8Array(await res.arrayBuffer())
    if (entry.sha256) {
      const actual = sha256Bytes(bytes)
      if (actual !== entry.sha256.toLowerCase()) {
        return {
          _tag: 'Err',
          error: {
            _tag: 'HashMismatchError',
            file: entry.path,
            expected: entry.sha256.toLowerCase(),
            actual,
          },
        }
      }
    }

    const tmpPath = `${targetPath}.tmp-${process.pid}-${Date.now()}`
    try {
      mkdirSync(dirname(targetPath), { recursive: true })
      writeFileSync(tmpPath, bytes)
      renameSync(tmpPath, targetPath)
    }
    catch (err) {
      try {
        if (existsSync(tmpPath))
          unlinkSync(tmpPath)
      }
      catch {
        // Ignorable: best-effort cleanup of temp download file.
      }
      return {
        _tag: 'Err',
        error: {
          _tag: 'CacheIoError',
          path: targetPath,
          message: err instanceof Error ? err.message : String(err),
        },
      }
    }

    downloaded++
    verifiedFiles.push(entry.path)
    options.onProgress?.({ file: entry.path, status: 'verified', bytes: bytes.byteLength })
  }

  return {
    _tag: 'Ok',
    value: { dir: destDir, files: verifiedFiles, downloaded, cached },
  }
}

/**
 * Resolve the Tier-2 `accname-deep` model location in priority order:
 *   1. Explicit `modelPath` or `accNameModel`
 *   2. `GPU_A11Y_MODEL_PATH` environment variable
 *   3. Verified local cache directory (`~/.cache/gpu-a11y/<revision>`)
 *   4. Optional pinned download when `autoDownload: true`
 */
export async function resolveDeepModelLocation(options: {
  modelPath?: string
  accNameModel?: string
  dtype?: DeepWeightDtype
  autoDownload?: boolean
  cacheDir?: string
  baseUrl?: string
  manifest?: DeepModelManifest
  fetchImpl?: typeof fetch
}): Promise<Result<string | undefined, DeepManifestError>> {
  const envModelPath = typeof process !== 'undefined' ? process.env?.GPU_A11Y_MODEL_PATH : undefined
  const explicit = options.modelPath ?? options.accNameModel ?? envModelPath
  if (explicit)
    return { _tag: 'Ok', value: explicit }

  const manifest = options.manifest ?? DEEP_ACCNAME_MANIFEST
  const dtype = options.dtype ?? 'q8'
  const cacheDir = options.cacheDir ?? getDefaultDeepCacheDir(manifest)
  const verified = verifyDeepModelDir(cacheDir, dtype, manifest)
  if (verified._tag === 'Ok')
    return verified
  if (verified.error._tag === 'HashMismatchError')
    return verified

  if (!options.autoDownload)
    return { _tag: 'Ok', value: undefined }

  const dl = await downloadDeepModel({
    dtype,
    dir: cacheDir,
    baseUrl: options.baseUrl,
    manifest,
    fetchImpl: options.fetchImpl,
  })
  if (dl._tag === 'Err')
    return dl
  return { _tag: 'Ok', value: dl.value.dir }
}
