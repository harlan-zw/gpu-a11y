import type { AuditOptions } from '../../src/types.ts'
import type { AuditedPage, Replay } from './audit.ts'
import type { Snapshot } from './store.ts'
import { Worker } from 'node:worker_threads'

export interface WorkerConfig {
  dir: string
  packageDir: string
  version: string
  engineSha256: string
  weightsSha256: string
  mode: NonNullable<AuditOptions['mode']>
}

interface ReplayWorker {
  score: (pages: Snapshot[]) => Promise<AuditedPage[]>
  close: () => Promise<number>
}

function startWorker(config: WorkerConfig): ReplayWorker {
  const worker = new Worker(new URL('./replay-worker.ts', import.meta.url), { workerData: config })
  let failure: Error | undefined
  let rejectBatch: ((error: Error) => void) | undefined
  function fail(error: Error): void {
    failure ??= error
    rejectBatch?.(error)
    rejectBatch = undefined
  }
  worker.on('error', fail)
  worker.once('exit', (code) => {
    fail(new Error(`Replay worker exited with status ${code}.`))
  })
  return {
    score: pages => new Promise((resolve, reject) => {
      if (failure)
        return reject(failure)
      const done = (result: AuditedPage[]): void => {
        rejectBatch = undefined
        resolve(result)
      }
      rejectBatch = (error) => {
        worker.off('message', done)
        reject(error)
      }
      worker.once('message', done)
      worker.postMessage(pages)
    }),
    close: () => worker.terminate(),
  }
}

export function startReplayPool(workers: number, config: WorkerConfig): Replay & { close: () => Promise<number[]> } {
  const lanes: ReplayWorker[] = []
  for (let i = 0; i < workers; i++)
    lanes.push(startWorker(config))
  const perWorker = 8
  const pagesPerTask = 2
  return {
    batchSize: workers * perWorker,
    async score(pages) {
      const results = Array.from<AuditedPage[]>({ length: Math.ceil(pages.length / pagesPerTask) })
      let next = 0
      async function scoreLane(worker: ReplayWorker): Promise<void> {
        while (next < results.length) {
          const index = next++
          const offset = index * pagesPerTask
          results[index] = await worker.score(pages.slice(offset, offset + pagesPerTask))
        }
      }
      // Refill each lane as it becomes idle. Keep the original page order for SQLite writes.
      await Promise.all(lanes.map(scoreLane))
      return results.flat()
    },
    close: () => Promise.all(lanes.map(worker => worker.close())),
  }
}
