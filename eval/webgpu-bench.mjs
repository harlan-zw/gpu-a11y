/**
 * Live Browser WebGPU Verification & Benchmark (`google-chrome` via Playwright).
 *
 * Proves real browser GPU execution (NOT a mock) for BOTH:
 *   1. `gpu-a11y` Lite WGSL Compute Shader (`createWebGpuAuditor` on 200 real DOM elements)
 *   2. `gpu-a11y/deep` Tier-2 ONNX Transformer (`fp16` or `q8`) via `@huggingface/transformers` WebGPU EP
 *      when `--deep-model <dir>` is passed!
 *
 * Verifies exact CPU vs WebGPU numerical parity and reports p50/p95 latency + adapter info.
 *
 * Usage:
 *   node eval/webgpu-bench.mjs [--deep-model /home/harlan/scratch/accname_deep_v7] [--dtype fp16|q8]
 */
import { existsSync, readdirSync, readFileSync } from 'node:fs'
import { createServer } from 'node:http'
import { extname, join, resolve } from 'node:path'

const ROOT = resolve(import.meta.dirname, '..')
const deepIdx = process.argv.indexOf('--deep-model')
const DEEP_MODEL_DIR = deepIdx !== -1 && process.argv[deepIdx + 1] ? resolve(process.argv[deepIdx + 1]) : undefined
const dtypeIdx = process.argv.indexOf('--dtype')
const DEEP_DTYPE = dtypeIdx !== -1 && process.argv[dtypeIdx + 1] ? process.argv[dtypeIdx + 1] : 'q8'
const USE_V11 = process.argv.includes('--v11')

function findOrtWebDist() {
  const direct = join(ROOT, 'node_modules/onnxruntime-web/dist')
  if (existsSync(direct))
    return direct
  const pnpmDir = join(ROOT, 'node_modules/.pnpm')
  if (existsSync(pnpmDir)) {
    const match = readdirSync(pnpmDir).find(d => d.startsWith('onnxruntime-web@'))
    if (match) {
      const candidate = join(pnpmDir, match, 'node_modules/onnxruntime-web/dist')
      if (existsSync(candidate))
        return candidate
    }
  }
  return direct
}

const ORT_WEB_DIST = findOrtWebDist()

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.bin': 'application/octet-stream',
  '.onnx': 'application/octet-stream',
  '.wasm': 'application/wasm',
}

function buildTestInputs(count = 200) {
  const evalPath = join(ROOT, 'training/v4/eval/eval_accname.jsonl')
  const rows = readFileSync(evalPath, 'utf8').split('\n').filter(Boolean).map(l => JSON.parse(l))
  const out = []
  for (let i = 0; i < count; i++) {
    const r = rows[i % rows.length]
    out.push({ role: r.role, accName: r.accName, context: r.context })
  }
  return out
}

const TEST_INPUTS = buildTestInputs(200)

const server = createServer((req, res) => {
  const urlPath = (req.url || '/').split('?')[0]
  if (urlPath === '/') {
    res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' })
    res.end(`<!doctype html><html><head><title>gpu-a11y WebGPU bench</title>
<script type="importmap">
{
  "imports": {
    "onnxruntime-common": "/vendor/ort/ort.webgpu.bundle.min.mjs",
    "onnxruntime-web": "/vendor/ort/ort.webgpu.bundle.min.mjs",
    "onnxruntime-web/webgpu": "/vendor/ort/ort.webgpu.bundle.min.mjs",
    "onnxruntime-web/wasm": "/vendor/ort/ort.wasm.bundle.min.mjs"
  }
}
</script>
</head><body>
<script type="module">
import {
  auditBatchWithModel,
  createCpuModel,
  createWebGpuAuditor,
  createWebGpuModel,
  isWebGpuSupported,
  loadWeightsFromUrl,
  normalizeAccNameInput,
  normalizeText,
  serializeAccNameForV11,
} from '/dist/browser.mjs'

function serializeForDeep(raw) {
  const s = normalizeAccNameInput(raw)
  const parts = [
    '[ROLE] ' + s.role,
    '[INTERACTIVE] ' + (s.context.interactive ? '1' : '0'),
    '[NAME] ' + normalizeText(s.accName),
  ]
  if (s.context.visibleLabel) parts.push('[VISIBLE] ' + normalizeText(s.context.visibleLabel))
  if (s.context.tableHeaders) parts.push('[TBL] ' + normalizeText(s.context.tableHeaders))
  if (s.context.fieldsetLegend) parts.push('[LEGEND] ' + normalizeText(s.context.fieldsetLegend))
  const ctxText = normalizeText(s.context.enclosingText || s.context.adjacentVisibleTextNoSelf || '')
  if (ctxText) parts.push('[CTX] ' + ctxText.slice(0, 220))
  if (s.context.urlHint && s.role !== 'button') parts.push('[URL] ' + normalizeText(s.context.urlHint).slice(0, 120))
  if (s.context.duplicateCount > 1) parts.push('[DUP] ' + s.context.duplicateCount)
  if (s.context.isDownload) parts.push('[DOWNLOAD] 1')
  if (s.context.lang) parts.push('[LANG] ' + s.context.lang)
  return parts.join(' ')
}

window.__runBench = async (inputs, hasDeepModel, deepDtype, useV11 = false) => {
  const webgpuAvailable = isWebGpuSupported()
  let adapterInfo = null
  if (webgpuAvailable) {
    const adapter = await navigator.gpu.requestAdapter()
    if (adapter) {
      adapterInfo = adapter.info ? {
        vendor: adapter.info.vendor,
        architecture: adapter.info.architecture,
        device: adapter.info.device,
        description: adapter.info.description,
      } : { available: true }
    }
  }

  const loaded = await loadWeightsFromUrl('/weights')
  if (loaded._tag !== 'Ok')
    throw new Error(loaded.error.message)
  const cpuModelRes = createCpuModel(loaded.value.meta, loaded.value.rawBytes)
  if (cpuModelRes._tag !== 'Ok')
    throw new Error(cpuModelRes.error.message)
  const cpuModel = cpuModelRes.value

  const tCpu0 = performance.now()
  const cpuRep = auditBatchWithModel(inputs, cpuModel)
  const cpuMs = performance.now() - tCpu0

  let gpuResult = { available: webgpuAvailable, adapterInfo, error: null }
  if (webgpuAvailable && adapterInfo) {
    try {
      const gpuModelRes = await createWebGpuModel(loaded.value.meta, loaded.value.rawBytes)
      if (gpuModelRes._tag !== 'Ok')
        throw new Error(gpuModelRes.error.message)
      const gpuAuditor = createWebGpuAuditor(gpuModelRes.value)
      await gpuAuditor.auditBatch(inputs.slice(0, 16))
      const runs = []
      let lastGpuRep = null
      for (let r = 0; r < 5; r++) {
        const t0 = performance.now()
        lastGpuRep = await gpuAuditor.auditBatch(inputs)
        runs.push(performance.now() - t0)
      }
      runs.sort((a, b) => a - b)
      let parityMatches = 0
      let maxConfDiff = 0
      for (let i = 0; i < inputs.length; i++) {
        const c = cpuRep.entries[i].outcome
        const g = lastGpuRep.entries[i].outcome
        if (c.status === g.status && c.defect === g.defect)
          parityMatches++
        maxConfDiff = Math.max(maxConfDiff, Math.abs(c.confidence - g.confidence))
      }
      gpuAuditor.dispose()
      gpuResult = {
        available: true,
        backend: gpuAuditor.backend,
        adapterInfo,
        count: inputs.length,
        p50Ms: Number(runs[2].toFixed(2)),
        p95Ms: Number(runs[4].toFixed(2)),
        perElMs: Number((runs[2] / inputs.length).toFixed(4)),
        parityExact: parityMatches,
        parityTotal: inputs.length,
        maxConfDiff: Number(maxConfDiff.toFixed(6)),
      }
    }
    catch (err) {
      gpuResult.error = String(err && err.stack ? err.stack : err)
    }
  }

  let deepResult = null
  if (hasDeepModel && webgpuAvailable && adapterInfo) {
    try {
      const { env, pipeline } = await import('/vendor/transformers/transformers.web.min.js')
      env.allowRemoteModels = false
      env.allowLocalModels = true
      env.localModelPath = '/models/'
      if (env.backends?.onnx?.wasm) {
        env.backends.onnx.wasm.wasmPaths = '/vendor/ort/'
      }
      const prompts = inputs.map(useV11 ? serializeAccNameForV11 : serializeForDeep)
      const order = prompts.map((_, i) => i).sort((a, b) => prompts[a].length - prompts[b].length)

      const tLoad0 = performance.now()
      const gpuPipe = await pipeline('text-classification', 'deep', {
        device: 'webgpu',
        dtype: deepDtype,
      })
      const loadMs = performance.now() - tLoad0

      // Warmup WebGPU shader compilation
      await gpuPipe(prompts.slice(0, 8), { top_k: null })

      const runBatched = async (pipe, batchSize = 16) => {
        const scores = new Array(prompts.length)
        const t0 = performance.now()
        for (let start = 0; start < order.length; start += batchSize) {
          const slice = order.slice(start, start + batchSize)
          const raw = await pipe(slice.map(idx => prompts[idx]), { top_k: null })
          const rows = Array.isArray(raw[0]) ? raw : [raw]
          for (let j = 0; j < slice.length; j++) {
            const ok = rows[j].find(s => s.label.toLowerCase() === 'ok' || s.label === 'LABEL_0')
            scores[slice[j]] = ok ? 1 - ok.score : 0
          }
        }
        return { ms: performance.now() - t0, scores }
      }

      const gpuRun1 = await runBatched(gpuPipe, 16)
      const gpuRun2 = await runBatched(gpuPipe, 16)
      const gpuMs = Math.min(gpuRun1.ms, gpuRun2.ms)

      // Compare against WASM CPU execution on first 32 elements for exact parity check
      const wasmPipe = await pipeline('text-classification', 'deep', {
        device: 'wasm',
        dtype: deepDtype,
      })
      const tWasm0 = performance.now()
      const wasmRaw = await wasmPipe(prompts.slice(0, 32), { top_k: null })
      const wasmMs32 = performance.now() - tWasm0
      const wasmRows = Array.isArray(wasmRaw[0]) ? wasmRaw : [wasmRaw]
      let maxDiff = 0
      for (let i = 0; i < 32; i++) {
        const ok = wasmRows[i].find(s => s.label.toLowerCase() === 'ok' || s.label === 'LABEL_0')
        const wFail = ok ? 1 - ok.score : 0
        maxDiff = Math.max(maxDiff, Math.abs(wFail - gpuRun2.scores[i]))
      }

      deepResult = {
        dtype: deepDtype,
        device: 'webgpu',
        loadMs: Number(loadMs.toFixed(1)),
        count: prompts.length,
        webgpuTotalMs: Number(gpuMs.toFixed(1)),
        webgpuPerElMs: Number((gpuMs / prompts.length).toFixed(2)),
        wasmPerElMs: Number((wasmMs32 / 32).toFixed(2)),
        speedupVsWasm: Number(((wasmMs32 / 32) / (gpuMs / prompts.length)).toFixed(2)),
        parityMaxFailProbDiff32: Number(maxDiff.toFixed(6)),
      }
    }
    catch (err) {
      deepResult = { dtype: deepDtype, error: String(err && err.stack ? err.stack : err) }
    }
  }

  return {
    cpu: {
      count: inputs.length,
      ms: Number(cpuMs.toFixed(2)),
      perElMs: Number((cpuMs / inputs.length).toFixed(4)),
      failed: cpuRep.failed,
    },
    webgpuLite: gpuResult,
    webgpuDeep: deepResult,
  }
}
window.__ready = true
</script>
</body></html>`)
    return
  }

  let filePath = null
  if (urlPath.startsWith('/dist/') || urlPath.startsWith('/weights/')) {
    filePath = join(ROOT, urlPath.slice(1))
  }
  else if (urlPath.startsWith('/vendor/ort/')) {
    filePath = join(ORT_WEB_DIST, urlPath.slice('/vendor/ort/'.length))
  }
  else if (urlPath.startsWith('/vendor/transformers/')) {
    const rel = urlPath.slice('/vendor/transformers/'.length)
    const p1 = join(ROOT, 'node_modules/@huggingface/transformers/dist', rel)
    const p2 = join(ORT_WEB_DIST, rel)
    filePath = existsSync(p1) ? p1 : p2
  }
  else if (DEEP_MODEL_DIR && urlPath.startsWith('/models/deep/')) {
    filePath = join(DEEP_MODEL_DIR, urlPath.slice('/models/deep/'.length))
  }

  if (filePath && existsSync(filePath)) {
    res.writeHead(200, { 'Content-Type': MIME[extname(filePath)] || 'application/octet-stream' })
    res.end(readFileSync(filePath))
    return
  }
  res.writeHead(404)
  res.end('Not found')
})

async function main() {
  await new Promise(resolveListen => server.listen(0, '127.0.0.1', resolveListen))
  const port = server.address().port

  let chromium
  for (const candidate of [
    'playwright',
    '/home/harlan/.local/share/pnpm/global/5/node_modules/playwright/index.mjs',
    '/home/harlan/.local/share/pnpm/global/5/node_modules/playwright-core/index.mjs',
  ]) {
    try {
      const mod = await import(candidate)
      chromium = mod.chromium ?? mod.default?.chromium
      if (chromium)
        break
    }
    catch {
      // Try next candidate
    }
  }

  if (!chromium) {
    console.error('Could not locate playwright module')
    server.close()
    process.exit(1)
  }

  const browser = await chromium.launch({
    executablePath: existsSync('/usr/bin/google-chrome') ? '/usr/bin/google-chrome' : undefined,
    headless: true,
    args: [
      '--enable-unsafe-webgpu',
      '--enable-features=Vulkan',
      '--use-angle=vulkan',
      '--enable-gpu',
      '--ignore-gpu-blocklist',
      '--no-sandbox',
    ],
  })

  try {
    const page = await browser.newPage()
    page.on('console', (msg) => {
      if (msg.type() === 'error')
        console.error('[chrome]', msg.text())
    })
    await page.goto(`http://127.0.0.1:${port}/`, { waitUntil: 'networkidle' })
    await page.waitForFunction(() => window.__ready === true)
    const result = await page.evaluate(({ inputs, hasDeep, dtype, useV11 }) => window.__runBench(inputs, hasDeep, dtype, useV11), {
      inputs: TEST_INPUTS,
      hasDeep: Boolean(DEEP_MODEL_DIR),
      dtype: DEEP_DTYPE,
      useV11: USE_V11,
    })
    process.stdout.write(`${JSON.stringify(result, null, 2)}\n`)
  }
  finally {
    await browser.close()
    server.close()
  }
}

main()
