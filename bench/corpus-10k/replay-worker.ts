import type { Engine } from './audit.ts'
import type { WorkerConfig } from './replay-pool.ts'
import type { Snapshot } from './store.ts'
import { parentPort, workerData } from 'node:worker_threads'
import { loadEngine, scorePages } from './audit.ts'

async function loadVerifiedEngine(config: WorkerConfig): Promise<Engine> {
  const engine = await loadEngine(config.packageDir, config.mode, config.version)
  if (engine.engineSha256 !== config.engineSha256 || engine.weightsSha256 !== config.weightsSha256)
    throw new Error('The gpu-a11y build changed during replay.')
  return engine
}

const port = parentPort!
const config = workerData as WorkerConfig
let engine: Engine | undefined
port.on('message', async (pages: Snapshot[]) => {
  engine ??= await loadVerifiedEngine(config)
  port.postMessage(await scorePages(config.dir, engine, pages))
})
