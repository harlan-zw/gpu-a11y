#!/usr/bin/env node
import type { DeepWeightDtype } from './deep-manifest.ts'
import type { ElementAuditEntry, PageAuditReport, V4HeadName } from './types.ts'
import { Buffer } from 'node:buffer'
import { readdirSync, readFileSync, realpathSync, statSync } from 'node:fs'
import { extname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { downloadDeepModel } from './deep-manifest.ts'
import { auditHtml } from './index.ts'

export interface CliIo {
  stdout: (line: string) => void
  stderr: (line: string) => void
  readStdin?: () => string
  stdinIsTTY?: boolean
  fetchHtml?: (url: string) => Promise<string>
}

interface ParsedArgs {
  command: 'check' | 'download-deep' | 'help' | 'version'
  targets: string[]
  json: boolean
  sarif: boolean
  ci: boolean
  strict: boolean
  rulesOnly: boolean
  failThreshold?: number
  checks?: V4HeadName[]
  level?: 'a' | 'aa' | 'all'
  dtype?: DeepWeightDtype | 'all'
  dir?: string
  baseUrl?: string
  error?: string
}

const VALID_CHECKS = new Set<V4HeadName>(['accname', 'aria-label', 'aria-description', 'aria-live'])
const HTTP_URL_RE = /^https?:\/\//i

function readPackageVersion(): string {
  try {
    const pkgPath = fileURLToPath(new URL('../package.json', import.meta.url))
    const pkg = JSON.parse(readFileSync(pkgPath, 'utf8')) as { version?: string }
    return pkg.version ?? '0.2.1'
  }
  catch {
    return '0.2.1'
  }
}

const HELP_TEXT = `gpu-a11y: local semantic accessibility auditor (4 ARIA specialists, 1.6 MB lite int8)

Usage:
  gpu-a11y https://example.com [options]
  curl -sL https://example.com | gpu-a11y [options]
  gpu-a11y [check] <file-or-dir...> [options]
  gpu-a11y download-deep [--dtype q8|fp16|all] [--dir <path>] [--base-url <url>]

Options:
  --json               Output machine-readable JSON report
  --sarif              Output SARIF v2.1.0 report for GitHub code scanning
  --ci                 Exit with code 1 when any fail defect is found
  --strict             Also treat low-confidence review items as failures with --ci
  --checks <list>      Comma-separated checks: accname,aria-label,aria-description,aria-live
  --level <a|aa|all>   Filter findings by WCAG conformance level (default: all)
  --threshold <0..1>   Override ML fail threshold (defaults to per-check calibrated thresholds)
  --rules-only         Run deterministic Layer 1 rules without the ML model
  --dtype <kind>       Weight dtype for download-deep: q8 (CPU/WASM), fp16 (WebGPU), or all
  --dir <path>         Target cache directory for download-deep
  --base-url <url>     Override mirror URL for download-deep
  -h, --help           Show help
  -v, --version        Show version
`

function parseArgs(argv: string[]): ParsedArgs {
  let command: ParsedArgs['command'] = 'check'
  const targets: string[] = []
  let json = false
  let sarif = false
  let ci = false
  let strict = false
  let rulesOnly = false
  let failThreshold: number | undefined
  let checks: V4HeadName[] | undefined
  let level: 'a' | 'aa' | 'all' | undefined
  let dtype: DeepWeightDtype | 'all' | undefined
  let dir: string | undefined
  let baseUrl: string | undefined
  let error: string | undefined

  const args = [...argv]
  if (args[0] === 'check') {
    args.shift()
  }
  else if (args[0] === 'download-deep') {
    command = 'download-deep'
    args.shift()
  }

  for (let i = 0; i < args.length; i++) {
    const arg = args[i]
    const eq = arg.startsWith('--') ? arg.indexOf('=') : -1
    const flag = eq === -1 ? arg : arg.slice(0, eq)
    const takeValue = (): string | undefined => {
      const value = eq === -1 ? args[++i] : arg.slice(eq + 1)
      if (!value || (eq === -1 && (value.startsWith('--') || value === '-h' || value === '-v'))) {
        error = `The ${flag} option needs a value.`
        return undefined
      }
      return value
    }

    if (arg === '-h' || arg === '--help') {
      command = 'help'
    }
    else if (arg === '-v' || arg === '--version') {
      command = 'version'
    }
    else if (flag === '--json') {
      json = true
    }
    else if (flag === '--sarif') {
      sarif = true
    }
    else if (flag === '--ci') {
      ci = true
    }
    else if (flag === '--strict') {
      strict = true
    }
    else if (flag === '--rules-only') {
      rulesOnly = true
    }
    else if (flag === '--checks') {
      const raw = takeValue()
      if (!raw)
        break
      const parsedChecks = raw
        .split(',')
        .map(s => s.trim() as V4HeadName)
        .filter(c => VALID_CHECKS.has(c))
      if (parsedChecks.length === 0) {
        error = `Unknown checks: ${raw}. Use accname, aria-label, aria-description, or aria-live.`
        break
      }
      checks = parsedChecks
    }
    else if (flag === '--level') {
      const raw = takeValue()?.toLowerCase()
      if (!raw)
        break
      if (raw !== 'a' && raw !== 'aa' && raw !== 'all') {
        error = `Unknown level: ${raw}. Use a, aa, or all.`
        break
      }
      level = raw
    }
    else if (flag === '--threshold') {
      const raw = takeValue()
      if (!raw)
        break
      const parsed = Number(raw)
      if (!Number.isFinite(parsed) || parsed < 0 || parsed > 1) {
        error = `Invalid threshold: ${raw}. Pass a number between 0 and 1.`
        break
      }
      failThreshold = parsed
    }
    else if (flag === '--dtype') {
      const raw = takeValue()
      if (!raw)
        break
      if (raw !== 'q8' && raw !== 'fp16' && raw !== 'all') {
        error = `Unknown dtype: ${raw}. Use q8, fp16, or all.`
        break
      }
      dtype = raw
    }
    else if (flag === '--dir') {
      const raw = takeValue()
      if (!raw)
        break
      dir = raw
    }
    else if (flag === '--base-url') {
      const raw = takeValue()
      if (!raw)
        break
      baseUrl = raw
    }
    else if (arg.startsWith('-') && arg !== '-') {
      error = `Unknown option: ${flag}. Run gpu-a11y --help to list the options.`
      break
    }
    else {
      targets.push(arg)
    }
  }

  return { command, targets, json, sarif, ci, strict, rulesOnly, failThreshold, checks, level, dtype, dir, baseUrl, error }
}

function collectHtmlFiles(target: string): string[] {
  const full = resolve(target)
  const stat = statSync(full)
  if (stat.isFile())
    return [full]
  const out: string[] = []
  for (const entry of readdirSync(full)) {
    if (entry === 'node_modules' || entry === '.git')
      continue
    const child = join(full, entry)
    const childStat = statSync(child)
    if (childStat.isDirectory()) {
      out.push(...collectHtmlFiles(child))
    }
    else {
      const ext = extname(child).toLowerCase()
      if (ext === '.html' || ext === '.htm')
        out.push(child)
    }
  }
  return out
}

function filterReportByLevel(report: PageAuditReport, level?: 'a' | 'aa' | 'all'): PageAuditReport {
  if (!level || level === 'all')
    return report
  const matches = (entry: ElementAuditEntry): boolean => {
    if (entry.outcome._tag !== 'Flag')
      return false
    const lvl = entry.outcome.wcag?.level
    if (level === 'a')
      return lvl === 'A'
    return lvl === 'A' || lvl === 'AA'
  }
  const findings = report.findings.filter(matches)
  let failed = 0
  let review = 0
  for (const f of findings) {
    if (f.outcome.status === 'fail')
      failed++
    else if (f.outcome.status === 'review')
      review++
  }
  return {
    ...report,
    findings,
    failed,
    review,
    passed: Math.max(0, report.total - failed - review),
  }
}

function toSarif(fileReports: Array<{ file: string, report: PageAuditReport }>): Record<string, unknown> {
  const results: Array<Record<string, unknown>> = []
  const rulesById = new Map<string, Record<string, unknown>>()
  for (const { file, report } of fileReports) {
    for (const finding of report.findings) {
      if (finding.outcome._tag !== 'Flag')
        continue
      const wcag = finding.outcome.wcag
      if (!rulesById.has(finding.outcome.ruleId)) {
        const desc = wcag
          ? (wcag.sc ? `WCAG 2.2 SC ${wcag.sc} ${wcag.title} (Level ${wcag.level})` : wcag.title)
          : finding.outcome.reason
        rulesById.set(finding.outcome.ruleId, {
          id: finding.outcome.ruleId,
          shortDescription: { text: desc },
          ...(wcag?.url ? { helpUri: wcag.url } : {}),
        })
      }
      results.push({
        ruleId: finding.outcome.ruleId,
        level: finding.outcome.status === 'fail' ? 'error' : 'warning',
        message: {
          text: `[${finding.outcome.defect}] "${finding.input.accName}": ${finding.outcome.reason}`,
        },
        locations: [
          {
            physicalLocation: {
              artifactLocation: { uri: file },
              region: { startLine: finding.input.line ?? 1 },
            },
          },
        ],
      })
    }
  }

  return {
    version: '2.1.0',
    $schema: 'https://json.schemastore.org/sarif-2.1.0.json',
    runs: [
      {
        tool: {
          driver: {
            name: 'gpu-a11y',
            informationUri: 'https://github.com/harlan-zw/gpu-a11y',
            rules: [...rulesById.values()],
          },
        },
        results,
      },
    ],
  }
}

function formatFinding(file: string, entry: ElementAuditEntry): string {
  if (entry.outcome._tag !== 'Flag')
    return ''
  const badge = entry.outcome.status === 'fail' ? 'FAIL' : 'REVIEW'
  const pct = Math.round(entry.outcome.confidence * 100)
  const loc = entry.input.line ? `${file}:${entry.input.line}` : file
  const roleLabel = entry.input.role
  const wcag = entry.outcome.wcag
  const specLine = wcag
    ? `\n        Spec: ${wcag.sc ? `WCAG 2.2 SC ${wcag.sc} ${wcag.title} (Level ${wcag.level})` : `${wcag.title} (${wcag.level})`} ${wcag.url}`
    : ''
  return `  ${badge}  ${loc} (${entry.input.selector ?? roleLabel})\n        Spoken as: "${entry.input.accName}" (${roleLabel})\n        ${entry.outcome.defect} [${entry.outcome.source} ${pct}%]: ${entry.outcome.reason}${specLine}`
}

/** Run the async `download-deep` CLI subcommand to pre-warm and SHA-256-verify Tier-2 ONNX weights. */
export async function runDownloadDeepCli(argv: string[], io?: CliIo): Promise<number> {
  const out: CliIo = io ?? {
    stdout: line => process.stdout.write(`${line}\n`),
    stderr: line => process.stderr.write(`${line}\n`),
  }
  const parsed = parseArgs(argv)
  if (parsed.error) {
    out.stderr(`gpu-a11y: ${parsed.error}`)
    return 1
  }
  const res = await downloadDeepModel({
    dtype: parsed.dtype ?? 'q8',
    dir: parsed.dir,
    baseUrl: parsed.baseUrl,
    onProgress: (ev) => {
      if (!parsed.json)
        out.stdout(`  [${ev.status}] ${ev.file}${ev.bytes ? ` (${(ev.bytes / (1024 * 1024)).toFixed(2)} MB)` : ''}`)
    },
  })
  if (res._tag === 'Err') {
    const e = res.error
    const msg = e._tag === 'HashMismatchError'
      ? `SHA-256 mismatch for ${e.file}: expected ${e.expected}, got ${e.actual}`
      : e._tag === 'NetworkError'
        ? `Failed to fetch ${e.url}: ${e.message}`
        : e._tag === 'CacheIoError'
          ? `Cache I/O error at ${e.path}: ${e.message}`
          : `Missing files in ${e.dir}: ${e.missing.join(', ')}`
    out.stderr(`gpu-a11y download-deep: ${msg}`)
    return 1
  }
  if (parsed.json)
    out.stdout(JSON.stringify(res.value, null, 2))
  else
    out.stdout(`gpu-a11y: verified ${res.value.files.length} files in ${res.value.dir} (${res.value.downloaded} downloaded, ${res.value.cached} cached)`)
  return 0
}

/** Run the gpu-a11y CLI programmatically (returns process exit code). */
export function runCli(argv: string[], io?: CliIo): number {
  const out: CliIo = io ?? {
    stdout: line => process.stdout.write(`${line}\n`),
    stderr: line => process.stderr.write(`${line}\n`),
    readStdin: () => readFileSync(0, 'utf8'),
    stdinIsTTY: Boolean(process.stdin.isTTY),
  }

  const parsed = parseArgs(argv)
  if (parsed.error) {
    out.stderr(`gpu-a11y: ${parsed.error}`)
    return 1
  }
  if (parsed.command === 'download-deep') {
    out.stderr('gpu-a11y: download-deep is asynchronous; invoke the CLI binary or runDownloadDeepCli()')
    return 1
  }
  if (parsed.command === 'help') {
    out.stdout(HELP_TEXT.trimEnd())
    return 0
  }
  if (parsed.command === 'version') {
    out.stdout(`gpu-a11y ${readPackageVersion()}`)
    return 0
  }

  const stdinIsTTY = out.stdinIsTTY ?? (out.readStdin ? false : Boolean(process.stdin.isTTY))
  const targets = parsed.targets.length > 0
    ? parsed.targets
    : (!stdinIsTTY ? ['-'] : [])

  if (targets.length === 0) {
    out.stdout(HELP_TEXT.trimEnd())
    return 1
  }

  const fileReports: Array<{ file: string, report: PageAuditReport }> = []
  for (const target of targets) {
    if (target === '-') {
      const html = out.readStdin ? out.readStdin() : ''
      fileReports.push({
        file: 'stdin',
        report: auditHtml(html, {
          mode: parsed.rulesOnly ? 'rules' : 'hybrid',
          failThreshold: parsed.failThreshold,
          checks: parsed.checks,
        }),
      })
      continue
    }

    let files: string[]
    try {
      files = collectHtmlFiles(target)
    }
    catch (err) {
      out.stderr(`gpu-a11y: cannot read "${target}": ${err instanceof Error ? err.message : String(err)}`)
      return 1
    }

    for (const file of files) {
      const html = readFileSync(file, 'utf8')
      fileReports.push({
        file,
        report: auditHtml(html, {
          mode: parsed.rulesOnly ? 'rules' : 'hybrid',
          failThreshold: parsed.failThreshold,
          checks: parsed.checks,
        }),
      })
    }
  }

  return emitReports(parsed, fileReports, out)
}

async function defaultFetchHtml(url: string): Promise<string> {
  const res = await fetch(url, {
    headers: { 'user-agent': `gpu-a11y/${readPackageVersion()}` },
    signal: AbortSignal.timeout(15_000),
  })
  if (!res.ok)
    throw new Error(`HTTP ${res.status} ${res.statusText}`.trim())
  return await res.text()
}

function emitReports(parsed: ParsedArgs, rawReports: Array<{ file: string, report: PageAuditReport }>, out: CliIo): number {
  const fileReports = parsed.level && parsed.level !== 'all'
    ? rawReports.map(r => ({ file: r.file, report: filterReportByLevel(r.report, parsed.level) }))
    : rawReports
  const totalFailed = fileReports.reduce((sum, r) => sum + r.report.failed, 0)
  const totalReview = fileReports.reduce((sum, r) => sum + r.report.review, 0)
  const totalChecked = fileReports.reduce((sum, r) => sum + r.report.total, 0)
  const totalMs = fileReports.reduce((sum, r) => sum + r.report.durationMs, 0)

  if (parsed.json) {
    out.stdout(JSON.stringify({
      files: fileReports,
      summary: {
        files: fileReports.length,
        checked: totalChecked,
        failed: totalFailed,
        review: totalReview,
        durationMs: Number(totalMs.toFixed(3)),
      },
    }, null, 2))
  }
  else if (parsed.sarif) {
    out.stdout(JSON.stringify(toSarif(fileReports), null, 2))
  }
  else {
    for (const { file, report } of fileReports) {
      for (const finding of report.findings)
        out.stdout(formatFinding(file, finding))
    }
    out.stdout(`\ngpu-a11y: checked ${totalChecked} elements across ${fileReports.length} target(s) in ${totalMs.toFixed(2)} ms (${totalFailed} fail, ${totalReview} review)`)
  }

  if (parsed.ci && (totalFailed > 0 || (parsed.strict && totalReview > 0)))
    return 1
  return 0
}

/** Run the gpu-a11y CLI asynchronously, supporting `http://` and `https://` URL targets alongside local files and stdin. */
export async function runCliAsync(argv: string[], io?: CliIo): Promise<number> {
  const out: CliIo = io ?? {
    stdout: line => process.stdout.write(`${line}\n`),
    stderr: line => process.stderr.write(`${line}\n`),
    readStdin: () => readFileSync(0, 'utf8'),
    stdinIsTTY: Boolean(process.stdin.isTTY),
  }

  const parsed = parseArgs(argv)
  if (parsed.error) {
    out.stderr(`gpu-a11y: ${parsed.error}`)
    return 1
  }
  if (parsed.command === 'download-deep')
    return await runDownloadDeepCli(argv, out)
  if (parsed.command === 'help') {
    out.stdout(HELP_TEXT.trimEnd())
    return 0
  }
  if (parsed.command === 'version') {
    out.stdout(`gpu-a11y ${readPackageVersion()}`)
    return 0
  }

  const stdinIsTTY = out.stdinIsTTY ?? (out.readStdin ? false : Boolean(process.stdin.isTTY))
  const targets = parsed.targets.length > 0
    ? parsed.targets
    : (!stdinIsTTY ? ['-'] : [])

  if (targets.length === 0) {
    out.stdout(HELP_TEXT.trimEnd())
    return 1
  }

  const fetchHtml = out.fetchHtml ?? defaultFetchHtml
  const fileReports: Array<{ file: string, report: PageAuditReport }> = []
  for (const target of targets) {
    if (target === '-') {
      const html = out.readStdin ? out.readStdin() : ''
      fileReports.push({
        file: 'stdin',
        report: auditHtml(html, {
          mode: parsed.rulesOnly ? 'rules' : 'hybrid',
          failThreshold: parsed.failThreshold,
          checks: parsed.checks,
        }),
      })
      continue
    }

    if (HTTP_URL_RE.test(target)) {
      let html: string
      try {
        html = await fetchHtml(target)
      }
      catch (err) {
        out.stderr(`gpu-a11y: failed to fetch "${target}": ${err instanceof Error ? err.message : String(err)}`)
        return 1
      }
      fileReports.push({
        file: target,
        report: auditHtml(html, {
          url: target,
          mode: parsed.rulesOnly ? 'rules' : 'hybrid',
          failThreshold: parsed.failThreshold,
          checks: parsed.checks,
        }),
      })
      continue
    }

    let files: string[]
    try {
      files = collectHtmlFiles(target)
    }
    catch (err) {
      out.stderr(`gpu-a11y: cannot read "${target}": ${err instanceof Error ? err.message : String(err)}`)
      return 1
    }

    for (const file of files) {
      const html = readFileSync(file, 'utf8')
      fileReports.push({
        file,
        report: auditHtml(html, {
          mode: parsed.rulesOnly ? 'rules' : 'hybrid',
          failThreshold: parsed.failThreshold,
          checks: parsed.checks,
        }),
      })
    }
  }

  return emitReports(parsed, fileReports, out)
}

function hasUrlTarget(argv: string[]): boolean {
  const parsed = parseArgs(argv)
  return !parsed.error && parsed.command === 'check' && parsed.targets.some(t => HTTP_URL_RE.test(t))
}

async function readStdinAsync(): Promise<string> {
  const chunks: Buffer[] = []
  for await (const chunk of process.stdin)
    chunks.push(typeof chunk === 'string' ? Buffer.from(chunk) : chunk)
  return Buffer.concat(chunks).toString('utf8')
}

function needsStdin(argv: string[], stdinIsTTY: boolean): boolean {
  const parsed = parseArgs(argv)
  if (parsed.error || parsed.command !== 'check')
    return false
  if (parsed.targets.includes('-'))
    return true
  return parsed.targets.length === 0 && !stdinIsTTY
}

function isDirectCliExec(): boolean {
  if (typeof process === 'undefined' || !Array.isArray(process.argv) || !process.argv[1])
    return false
  try {
    return realpathSync(process.argv[1]) === realpathSync(fileURLToPath(import.meta.url))
  }
  catch {
    // Fall back to filename suffix when argv[1] cannot be resolved (for example virtual runners).
    return process.argv[1].endsWith('cli.mjs') || process.argv[1].endsWith('cli.ts')
  }
}

if (isDirectCliExec()) {
  const cliArgs = process.argv.slice(2)
  if (cliArgs[0] === 'download-deep' || hasUrlTarget(cliArgs)) {
    const stdinIsTTY = Boolean(process.stdin.isTTY)
    const run = async (): Promise<number> => {
      const stdinHtml = needsStdin(cliArgs, stdinIsTTY) ? await readStdinAsync() : undefined
      return await runCliAsync(cliArgs, {
        stdout: line => process.stdout.write(`${line}\n`),
        stderr: line => process.stderr.write(`${line}\n`),
        readStdin: stdinHtml !== undefined ? () => stdinHtml : undefined,
        stdinIsTTY: stdinHtml !== undefined ? false : stdinIsTTY,
      })
    }
    run().then((code) => {
      process.exitCode = code
    }).catch((err) => {
      process.stderr.write(`gpu-a11y: ${err instanceof Error ? err.message : String(err)}\n`)
      process.exitCode = 1
    })
  }
  else {
    const stdinIsTTY = Boolean(process.stdin.isTTY)
    if (needsStdin(cliArgs, stdinIsTTY)) {
      readStdinAsync().then((stdinHtml) => {
        process.exitCode = runCli(cliArgs, {
          stdout: line => process.stdout.write(`${line}\n`),
          stderr: line => process.stderr.write(`${line}\n`),
          readStdin: () => stdinHtml,
          stdinIsTTY: false,
        })
      }).catch((err) => {
        process.stderr.write(`gpu-a11y: failed to read stdin: ${err instanceof Error ? err.message : String(err)}\n`)
        process.exitCode = 1
      })
    }
    else {
      process.exitCode = runCli(cliArgs)
    }
  }
}
