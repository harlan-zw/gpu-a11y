import { spawn } from 'node:child_process'
import { fileURLToPath } from 'node:url'
import { describe, expect, it } from 'vitest'
import { runCli, runCliAsync } from '../../src/cli.ts'

const CLI_SRC = fileURLToPath(new URL('../../src/cli.ts', import.meta.url))

describe('gpu-a11y CLI', () => {
  it('audits piped stdin directly without a check subcommand or dash argument', () => {
    const lines: string[] = []
    const errs: string[] = []
    const code = runCli(['--json', '--ci'], {
      stdout: line => lines.push(line),
      stderr: line => errs.push(line),
      readStdin: () => '<button><img src="/search.svg" alt="magnifying glass icon"></button>',
      stdinIsTTY: false,
    })

    expect(code).toBe(1)
    expect(errs).toEqual([])
    const parsed = JSON.parse(lines.join('\n'))
    expect(parsed.summary.failed).toBe(1)
    expect(parsed.files[0].file).toBe('stdin')
    expect(parsed.files[0].report.findings[0].outcome.defect).toBe('visual-not-functional')
  })

  it('prints help and exits 1 when invoked with no targets on an interactive TTY', () => {
    const lines: string[] = []
    const code = runCli([], {
      stdout: line => lines.push(line),
      stderr: () => {},
      stdinIsTTY: true,
    })

    expect(code).toBe(1)
    expect(lines.join('\n')).toContain('curl -sL https://example.com | gpu-a11y')
  })

  it('exits 1 with --ci when stdin HTML has a semantic defect and emits valid JSON', () => {
    const lines: string[] = []
    const errs: string[] = []
    const code = runCli(['check', '-', '--json', '--ci'], {
      stdout: line => lines.push(line),
      stderr: line => errs.push(line),
      readStdin: () => '<button><img src="/search.svg" alt="magnifying glass icon"></button>',
    })

    expect(code).toBe(1)
    expect(errs).toEqual([])
    const parsed = JSON.parse(lines.join('\n'))
    expect(parsed.summary.failed).toBe(1)
    expect(parsed.files[0].report.findings[0].outcome.defect).toBe('visual-not-functional')
  })

  it('exits 0 with --ci on clean HTML and outputs valid SARIF', () => {
    const lines: string[] = []
    const code = runCli(['check', '-', '--sarif', '--ci'], {
      stdout: line => lines.push(line),
      stderr: () => {},
      readStdin: () => '<a href="/"><img src="/logo.svg" alt="Banner Health"></a>',
    })

    expect(code).toBe(0)
    const sarif = JSON.parse(lines.join('\n'))
    expect(sarif.version).toBe('2.1.0')
    expect(sarif.runs[0].results).toEqual([])
  })

  it('supports --flag=value options and fails on unknown flags or invalid thresholds', () => {
    const lines: string[] = []
    const errs: string[] = []
    const ok = runCli(['--checks=accname', '--threshold=0.9', '--json'], {
      stdout: line => lines.push(line),
      stderr: line => errs.push(line),
      readStdin: () => '<a href="/"><img src="/logo.svg" alt="Banner Health"></a>',
      stdinIsTTY: false,
    })
    expect(ok).toBe(0)
    expect(errs).toEqual([])

    const badFlagErrs: string[] = []
    expect(runCli(['--bogus'], { stdout: () => {}, stderr: l => badFlagErrs.push(l), stdinIsTTY: true })).toBe(1)
    expect(badFlagErrs[0]).toContain('Unknown option: --bogus')

    const badThresholdErrs: string[] = []
    expect(runCli(['--threshold=2'], { stdout: () => {}, stderr: l => badThresholdErrs.push(l), stdinIsTTY: true })).toBe(1)
    expect(badThresholdErrs[0]).toContain('Invalid threshold: 2')
  })

  it('reads slow chunked stdin pipes without throwing EAGAIN when invoked as a CLI process', async () => {
    const result = await new Promise<{ code: number | null, stdout: string, stderr: string }>((resolve, reject) => {
      const child = spawn(process.execPath, ['--experimental-strip-types', CLI_SRC, '--json', '--ci'], {
        stdio: ['pipe', 'pipe', 'pipe'],
      })
      let stdout = ''
      let stderr = ''
      child.stdout.on('data', chunk => stdout += chunk.toString())
      child.stderr.on('data', chunk => stderr += chunk.toString())
      child.on('error', reject)
      child.on('close', code => resolve({ code, stdout, stderr }))

      child.stdin.write('<button>')
      setTimeout(() => {
        child.stdin.end('<img src="/search.svg" alt="magnifying glass icon"></button>')
      }, 30)
    })

    expect(result.code).toBe(1)
    expect(result.stderr).toBe('')
    const parsed = JSON.parse(result.stdout)
    expect(parsed.summary.failed).toBe(1)
    expect(parsed.files[0].report.findings[0].outcome.defect).toBe('visual-not-functional')
  })

  it('prints the real package version with --version and audits direct http(s) URLs in runCliAsync', async () => {
    const versionOut: string[] = []
    expect(runCli(['--version'], { stdout: l => versionOut.push(l), stderr: () => {} })).toBe(0)
    expect(versionOut[0]).toMatch(/^gpu-a11y \d+\.\d+\.\d+/)
    expect(versionOut[0]).not.toContain('0.0.0')

    const lines: string[] = []
    const errs: string[] = []
    const code = await runCliAsync(['https://example.com/docs', '--json', '--ci'], {
      stdout: l => lines.push(l),
      stderr: l => errs.push(l),
      fetchHtml: async () => '<a href="/">Home</a><a href="https://example.com/">Home</a>',
    })
    expect(code).toBe(0)
    expect(errs).toEqual([])
    const parsed = JSON.parse(lines.join('\n'))
    expect(parsed.files[0].file).toBe('https://example.com/docs')
    expect(parsed.summary.failed).toBe(0)
  })

  it('filters findings by --level a and emits W3C helpUri in SARIF output', () => {
    const html = `
      <button aria-label="copy button">Copy</button>
      <a href="/docs" aria-label="Open navigation">Menu</a>
    `
    const allLines: string[] = []
    expect(runCli(['--json'], { stdout: l => allLines.push(l), stderr: () => {}, readStdin: () => html, stdinIsTTY: false })).toBe(0)
    const allParsed = JSON.parse(allLines.join('\n'))
    expect(allParsed.summary.failed).toBeGreaterThanOrEqual(2)

    const levelALines: string[] = []
    expect(runCli(['--level', 'a', '--sarif', '--ci'], { stdout: l => levelALines.push(l), stderr: () => {}, readStdin: () => html, stdinIsTTY: false })).toBe(1)
    const sarif = JSON.parse(levelALines.join('\n'))
    expect(sarif.runs[0].results.map((r: { ruleId: string }) => r.ruleId)).toEqual(['gpu-a11y/label-in-name'])
    expect(sarif.runs[0].tool.driver.rules[0].helpUri).toBe('https://www.w3.org/WAI/WCAG22/Understanding/label-in-name.html')
  })
})
