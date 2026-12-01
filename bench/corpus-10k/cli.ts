import type { AuditOptions } from '../../src/types.ts'
import { existsSync, realpathSync } from 'node:fs'
import { mkdir, readFile, rm, writeFile } from 'node:fs/promises'
import { availableParallelism, homedir } from 'node:os'
import { dirname, join, resolve, sep } from 'node:path'
import { fileURLToPath } from 'node:url'
import { parseArgs } from 'node:util'
import { auditCorpus, loadEngine } from './audit.ts'
import { crawlCorpus } from './crawl.ts'
import { publicFetcher } from './network.ts'
import { parseRecallKey, runRecallSample } from './recall-run.ts'
import { parseRecallLabels, scoreRecall } from './recall-score.ts'
import { startReplayPool } from './replay-pool.ts'
import { diffRuns, reportRun } from './report.ts'
import { parseJudgeRows, sampleRun, scoreSample } from './sample.ts'
import { get, openCorpus } from './store.ts'
import { buildTargets, parseManifest, readExclusions } from './targets.ts'

const repo = fileURLToPath(new URL('../../', import.meta.url))
const usage = 'Usage: node bench/corpus-10k/cli.ts <targets|crawl|audit|report|diff|sample|score|recall-sample|recall-score> [options]'

function physicalPath(path: string): string {
  return existsSync(path) ? realpathSync(path) : join(physicalPath(dirname(path)), path.split(sep).at(-1)!)
}

function outsideRepo(path: string): string {
  const absolute = physicalPath(resolve(path))
  for (let parent = absolute; dirname(parent) !== parent; parent = dirname(parent)) {
    if (existsSync(join(parent, '.git')))
      throw new Error('Store corpus and evaluation data outside Git worktrees.')
  }
  return absolute
}

function required(value: string | undefined, option: string): string {
  if (!value)
    throw new Error(`Supply ${option}.`)
  return value
}

async function main(): Promise<void> {
  const [command, ...args] = process.argv.slice(2)
  const { values, positionals } = parseArgs({
    args,
    allowPositionals: true,
    options: {
      'cache': { type: 'string' },
      'help': { type: 'boolean', short: 'h' },
      'tranco': { type: 'string' },
      'training-domains': { type: 'string', multiple: true },
      'count': { type: 'string' },
      'reserve': { type: 'string' },
      'lang': { type: 'string' },
      'all-scripts': { type: 'boolean' },
      'seed': { type: 'string' },
      'output': { type: 'string' },
      'manifest': { type: 'string' },
      'concurrency': { type: 'string' },
      'max-attempts': { type: 'string' },
      'wait-for-retries': { type: 'boolean' },
      'engine': { type: 'string' },
      'version': { type: 'string' },
      'mode': { type: 'string' },
      'workers': { type: 'string' },
      'limit': { type: 'string' },
      'size': { type: 'string' },
      'out-dir': { type: 'string' },
      'key': { type: 'string' },
      'labels': { type: 'string' },
      'exclude-sites': { type: 'string', multiple: true },
    },
  })
  if (!command || command === '--help' || command === '-h' || values.help) {
    process.stdout.write(`${usage}\nSee bench/corpus-10k/README.md for command options.\n`)
    return
  }
  const optionsByCommand: Record<string, string[]> = {
    'targets': ['tranco', 'training-domains', 'count', 'reserve', 'lang', 'all-scripts', 'seed', 'output'],
    'crawl': ['cache', 'manifest', 'concurrency', 'max-attempts', 'wait-for-retries'],
    'audit': ['cache', 'engine', 'version', 'mode', 'workers'],
    'report': ['cache', 'limit'],
    'diff': ['cache'],
    'sample': ['cache', 'size', 'seed', 'out-dir'],
    'score': ['key', 'labels'],
    'recall-sample': ['cache', 'count', 'out-dir', 'seed', 'size', 'workers', 'exclude-sites'],
    'recall-score': ['key', 'labels'],
  }
  if (!Object.hasOwn(optionsByCommand, command))
    throw new Error(usage)
  const unsupported = Object.keys(values).find(option => !optionsByCommand[command]!.includes(option))
  if (unsupported)
    throw new Error(`Option --${unsupported} is unavailable for ${command}.`)
  const output = (result: unknown): boolean => process.stdout.write(`${JSON.stringify(result, null, 2)}\n`)
  if (command === 'targets') {
    if (positionals.length || (values['all-scripts'] && values.lang))
      throw new Error('Choose --lang or --all-scripts.')
    const file = outsideRepo(required(values.output, '--output'))
    const { blocklist, sources } = await readExclusions(repo, values['training-domains'] ?? [])
    const ranking = await readFile(required(values.tranco, '--tranco'), 'utf8')
    const manifest = buildTargets(ranking, blocklist, {
      count: Number(values.count ?? '10000'),
      reserve: Number(values.reserve ?? '0'),
      lang: values['all-scripts'] ? '*' : (values.lang ?? 'en').toLowerCase(),
      seed: values.seed ?? 'gpu-a11y-corpus-1',
      holdout: 0.5,
    }, sources)
    await writeFile(file, `${JSON.stringify(manifest, null, 2)}\n`, { flag: 'wx' })
    output({ manifest: file, sites: manifest.count, reserves: manifest.reserve, blocked: blocklist.size, sources })
    return
  }
  if (command === 'score') {
    if (positionals.length)
      throw new Error('Supply the evaluation key and judge rows with --key and --labels.')
    const key = JSON.parse(await readFile(required(values.key, '--key'), 'utf8'))
    const grades = parseJudgeRows(await readFile(required(values.labels, '--labels'), 'utf8'))
    output(scoreSample(key, grades))
    return
  }
  if (command === 'recall-score') {
    if (positionals.length)
      throw new Error('Supply the recall key and labels with --key and --labels.')
    const key = parseRecallKey(JSON.parse(await readFile(required(values.key, '--key'), 'utf8')))
    const labels = parseRecallLabels(await readFile(required(values.labels, '--labels'), 'utf8'))
    output({ samples: key.samples, pages: key.pages, weightsSha256: key.weightsSha256, axeVersion: key.axeVersion, chromiumVersion: key.chromiumVersion, ...scoreRecall(key.cases, labels) })
    return
  }
  const dir = outsideRepo(values.cache ?? join(homedir(), 'scratch', 'gpu-a11y-10k'))
  if (command === 'recall-sample') {
    if (positionals.length)
      throw new Error('Supply the recall sample options without a run ID.')
    output(await runRecallSample({
      cache: dir,
      folder: outsideRepo(required(values['out-dir'], '--out-dir')),
      pages: Number(values.count ?? '130'),
      size: Number(values.size ?? '500'),
      seed: required(values.seed, '--seed'),
      lanes: Number(values.workers ?? '4'),
      exclusions: values['exclude-sites'] ?? [],
    }))
    return
  }
  if (command === 'crawl') {
    if (positionals.length)
      throw new Error('Supply the target file with --manifest.')
    const manifest = parseManifest(JSON.parse(await readFile(required(values.manifest, '--manifest'), 'utf8')))
    const { db, close } = openCorpus(dir)
    const network = publicFetcher()
    const controller = new AbortController()
    const stop = (): void => controller.abort()
    process.once('SIGINT', stop)
    process.once('SIGTERM', stop)
    try {
      const result = await crawlCorpus(db, dir, manifest, {
        fetcher: network.fetcher,
        concurrency: Number(values.concurrency ?? '24'),
        maxAttempts: values['max-attempts'] === undefined ? undefined : Number(values['max-attempts']),
        waitForRetries: values['wait-for-retries'],
        signal: controller.signal,
      })
      output(result)
      if (result.interrupted)
        process.exitCode = 130
      else if (!result.sealed)
        process.exitCode = 2
    }
    finally {
      process.removeListener('SIGINT', stop)
      process.removeListener('SIGTERM', stop)
      await network.close()
      close()
    }
    return
  }
  const expected = command === 'diff' ? 2 : 1
  if (positionals.length !== expected)
    throw new Error(expected === 1 ? 'Supply one audit run ID.' : 'Supply the before and after audit run IDs.')
  if (!existsSync(join(dir, 'corpus.sqlite')))
    throw new Error('Crawl a corpus first or supply its --cache directory.')
  const { db, close } = openCorpus(dir)
  const runId = positionals[0]!
  try {
    switch (command) {
      case 'audit': {
        const selected = values.mode ?? 'hybrid'
        if (selected !== 'hybrid' && selected !== 'rules' && selected !== 'model')
          throw new Error('Choose hybrid, rules, or model mode.')
        const mode: NonNullable<AuditOptions['mode']> = selected
        const pages = get<{ count: number }>(db, `SELECT count(*) AS count FROM pages WHERE state = 'cached'`)!.count
        const workers = Number(values.workers ?? (pages >= 512 ? Math.min(availableParallelism(), 8) : 1))
        if (!Number.isInteger(workers) || workers < 1 || workers > 16)
          throw new Error('Use between 1 and 16 audit workers.')
        const packageDir = resolve(values.engine ?? repo)
        const engine = await loadEngine(packageDir, mode, values.version)
        const replay = workers > 1
          ? startReplayPool(workers, {
              dir,
              packageDir,
              mode,
              version: engine.version,
              engineSha256: engine.engineSha256,
              weightsSha256: engine.weightsSha256,
            })
          : undefined
        try {
          output(await auditCorpus(db, dir, runId, engine, { replay }))
        }
        finally {
          await replay?.close()
        }
        break
      }
      case 'report':
        output(reportRun(db, runId, Number(values.limit ?? '50')))
        break
      case 'diff':
        output(diffRuns(db, runId, positionals[1]!))
        break
      case 'sample': {
        const folder = outsideRepo(required(values['out-dir'], '--out-dir'))
        const { blind, key } = sampleRun(db, runId, Number(values.size ?? '400'), values.seed)
        if (!blind.length)
          throw new Error('This audit run has no fail or review findings to sample.')
        await mkdir(folder)
        try {
          await writeFile(join(folder, 'blind.jsonl'), `${blind.map(row => JSON.stringify(row)).join('\n')}\n`)
          await writeFile(join(folder, 'private-key.json'), `${JSON.stringify(key, null, 2)}\n`, { mode: 0o600 })
        }
        catch (error) {
          await rm(folder, { recursive: true })
          throw error
        }
        output({ purpose: 'evaluation-only', rows: blind.length, folder })
        break
      }
    }
  }
  finally {
    close()
  }
}

main().catch((error: unknown) => {
  process.stderr.write(`${error instanceof Error ? error.message : String(error)}\n`)
  process.exitCode = 1
})
