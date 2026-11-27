import type { HeadSample, ModelMeta, V4HeadName } from '../../src/types.ts'
import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { describe, expect, it } from 'vitest'
import {
  auditAccName,
  auditAriaDescription,
  auditAriaLabel,
  auditAriaLive,
  createCpuModel,
  createWebGpuModel,
  isWebGpuSupported,
  loadDefaultModelSync,
  sha256Hex,
} from '../../src/index.ts'

const WEIGHTS_DIR = resolve(import.meta.dirname, '../../weights')

interface ParityCase {
  head: V4HeadName
  role: string
  primaryText: string
  secondaryText?: string
  context?: HeadSample['context']
  logits: number[]
}

describe('gpu-a11y v8 multi-head ColBERT core & int8 parity', () => {
  it('matches PyTorch int8-dequantized fixtures within 1e-4 across all 32 cases (4 heads)', () => {
    const loaded = loadDefaultModelSync()
    expect(loaded._tag).toBe('Ok')
    if (loaded._tag !== 'Ok')
      return

    const fixtures = JSON.parse(readFileSync(resolve(WEIGHTS_DIR, 'parity_v8.json'), 'utf8')) as ParityCase[]
    expect(fixtures.length).toBe(32)

    let maxLogitDiff = 0
    for (const row of fixtures) {
      const pred = loaded.value.predictHead(row.head, {
        role: row.role,
        primaryText: row.primaryText,
        secondaryText: row.secondaryText,
        context: row.context,
      })
      for (let i = 0; i < row.logits.length; i++)
        maxLogitDiff = Math.max(maxLogitDiff, Math.abs(pred.logits[i] - row.logits[i]))
    }

    expect(maxLogitDiff).toBeLessThan(1e-4)
  })

  it('rejects tampered v8 weight bytes with ChecksumMismatch', () => {
    const meta = JSON.parse(readFileSync(resolve(WEIGHTS_DIR, 'meta_v8.json'), 'utf8')) as ModelMeta
    const raw = new Uint8Array(readFileSync(resolve(WEIGHTS_DIR, 'gpu_a11y_v8_int8.bin')))
    expect(sha256Hex(raw)).toBe(meta.sha256)

    const corrupted = raw.slice()
    corrupted[0] ^= 0xFF
    const res = createCpuModel(meta, corrupted)
    expect(res._tag).toBe('Err')
    if (res._tag === 'Err')
      expect(res.error.code).toBe('ChecksumMismatch')
  })

  it('flags semantic defects in Head 0 (accname) while passing brand traps and short action buttons', () => {
    const iconBtn = auditAccName({
      role: 'img',
      accName: 'magnifying glass icon',
      context: { interactive: true, urlHint: '/icons/search.svg' },
    })
    expect(iconBtn._tag).toBe('Flag')
    expect(iconBtn.status).toBe('fail')
    expect(iconBtn.defect).toBe('visual-not-functional')

    const filename = auditAccName({
      role: 'img',
      accName: 'IMG_20250912_184502.jpg',
    })
    expect(filename._tag).toBe('Flag')
    expect(filename.defect).toBe('filename-or-code')

    const redundant = auditAccName({
      role: 'img',
      accName: 'Quarterly revenue chart',
      context: { adjacentVisibleTextNoSelf: 'Quarterly revenue chart' },
    })
    expect(redundant._tag).toBe('Flag')
    expect(redundant.defect).toBe('redundant-with-context')

    const cleanCases: Array<Parameters<typeof auditAccName>[0]> = [
      { role: 'img', accName: 'Banner Health', context: { interactive: true, urlHint: '/' } },
      { role: 'img', accName: 'ClickUp', context: { interactive: true, urlHint: '/' } },
      { role: 'img', accName: 'Iconify', context: { interactive: true, urlHint: '/' } },
      { role: 'button', accName: 'sRGB', context: { interactive: true } },
      { role: 'button', accName: 'Open site', context: { interactive: true } },
      { role: 'button', accName: 'Retry connection', context: { interactive: true } },
      { role: 'button', accName: 'Delete invoice', context: { interactive: true, urlHint: '/icons/delete.svg' } },
      { role: 'link', accName: 'annual-report-2026.pdf', context: { interactive: true, isDownload: true, urlHint: '/files/annual-report-2026.pdf' } },
    ]

    for (const sample of cleanCases) {
      const outcome = auditAccName(sample)
      expect(outcome.status, `Expected "${sample.accName}" to pass`).toBe('pass')
    }
  })

  it('audits aria-label, aria-description, and aria-live through dedicated heads', () => {
    // Head 1: aria-label
    const tableEcho = auditAriaLabel({ role: 'table', ariaLabel: 'Activity log table' })
    expect(tableEcho.status).not.toBe('pass')
    expect(tableEcho.defect).toBe('role-echo-in-label')
    const modalGeneric = auditAriaLabel({ role: 'dialog', ariaLabel: 'Modal' })
    expect(modalGeneric.status).toBe('fail')
    expect(modalGeneric.defect).toBe('meaningless-landmark-or-dialog')
    const phContradiction = auditAriaLabel({ role: 'input', ariaLabel: 'Search', placeholderOrHeading: 'Enter your email address' })
    expect(phContradiction.status).toBe('fail')
    expect(phContradiction.defect).toBe('label-placeholder-contradiction')
    expect(auditAriaLabel({ role: 'button', ariaLabel: 'Open navigation' }).status).toBe('pass')
    expect(auditAriaLabel({ role: 'input', ariaLabel: 'Email address', placeholderOrHeading: 'you@example.com' }).status).toBe('pass')

    // Head 2: aria-description
    const vagueErr = auditAriaDescription({ description: 'Invalid input', fieldLabel: 'Email address' })
    expect(vagueErr.status).toBe('fail')
    const echoDesc = auditAriaDescription({ description: 'Enter your email address', fieldLabel: 'Email address' })
    expect(echoDesc.status).toBe('fail')
    expect(auditAriaDescription({ description: 'Must be at least 12 characters with one number and one symbol.', fieldLabel: 'Password' }).status).toBe('pass')
    expect(auditAriaDescription({ description: 'BCP-47, e.g. en-US', fieldLabel: 'Default locale' }).status).not.toBe('fail')

    // Head 3: aria-live
    const alertAbuse = auditAriaLive({ text: 'Copied to clipboard', politeness: 'assertive', role: 'alert' })
    expect(alertAbuse.status).toBe('fail')
    expect(alertAbuse.defect).toBe('assertive-abuse')
    expect(auditAriaLive({ text: 'Payment failed: your card was declined.', politeness: 'assertive', role: 'alert' }).status).toBe('pass')
    expect(auditAriaLive({ text: 'Copied to clipboard', politeness: 'polite', role: 'status' }).status).toBe('pass')
  })

  it('reports WebGpuUnavailable cleanly when navigator.gpu is absent', async () => {
    expect(isWebGpuSupported()).toBe(false)
    const meta = JSON.parse(readFileSync(resolve(WEIGHTS_DIR, 'meta_v8.json'), 'utf8')) as ModelMeta
    const raw = new Uint8Array(readFileSync(resolve(WEIGHTS_DIR, 'gpu_a11y_v8_int8.bin')))
    const res = await createWebGpuModel(meta, raw)
    expect(res._tag).toBe('Err')
    if (res._tag === 'Err')
      expect(res.error.code).toBe('WebGpuUnavailable')
  })
})
