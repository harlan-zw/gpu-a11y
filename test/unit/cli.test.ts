import { describe, expect, it } from 'vitest'
import { runCli } from '../../src/cli.ts'

describe('gpu-a11y CLI', () => {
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
})
