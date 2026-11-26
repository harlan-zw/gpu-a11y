import type { ModelMeta, NormalizedAccNameInput } from '../../src/types.ts'
import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { describe, expect, it } from 'vitest'
import {
  auditAccName,
  createCpuModel,
  createWebGpuModel,
  isWebGpuSupported,
  loadDefaultModelSync,
  sha256Hex,
} from '../../src/index.ts'

const WEIGHTS_DIR = resolve(import.meta.dirname, '../../weights')

interface ParityCase {
  sample: {
    id: string
    role: NormalizedAccNameInput['role']
    accName: string
    context: NormalizedAccNameInput['context']
  }
  logits: number[]
  probs: number[]
  failProb: number
}

describe('gpu-a11y core & int8 parity', () => {
  it('matches PyTorch int8-dequantized fixtures within 1e-3 across all 12 parity cases', () => {
    const loaded = loadDefaultModelSync()
    expect(loaded._tag).toBe('Ok')
    if (loaded._tag !== 'Ok')
      return

    const fixtures = JSON.parse(readFileSync(resolve(WEIGHTS_DIR, 'parity_fixture.json'), 'utf8')) as ParityCase[]
    expect(fixtures.length).toBeGreaterThan(0)

    let maxLogitDiff = 0
    let maxProbDiff = 0
    for (const row of fixtures) {
      const pred = loaded.value.predict({
        role: row.sample.role,
        accName: row.sample.accName,
        context: row.sample.context,
      })
      for (let i = 0; i < row.logits.length; i++) {
        maxLogitDiff = Math.max(maxLogitDiff, Math.abs(pred.logits[i] - row.logits[i]))
        maxProbDiff = Math.max(maxProbDiff, Math.abs(pred.probs[i] - row.probs[i]))
      }
    }

    expect(maxLogitDiff).toBeLessThan(1e-3)
    expect(maxProbDiff).toBeLessThan(1e-3)
  })

  it('rejects tampered weight bytes with ChecksumMismatch', () => {
    const meta = JSON.parse(readFileSync(resolve(WEIGHTS_DIR, 'meta.json'), 'utf8')) as ModelMeta
    const raw = new Uint8Array(readFileSync(resolve(WEIGHTS_DIR, 'model2vec_mlp_int8.bin')))
    expect(sha256Hex(raw)).toBe(meta.sha256)

    const corrupted = raw.slice()
    corrupted[0] ^= 0xFF
    const res = createCpuModel(meta, corrupted)
    expect(res._tag).toBe('Err')
    if (res._tag === 'Err')
      expect(res.error.code).toBe('ChecksumMismatch')
  })

  it('flags semantic defects that pass axe-core', () => {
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
  })

  it('passes brand traps, action labels on icon paths, and download filenames', () => {
    const cleanCases: Array<Parameters<typeof auditAccName>[0]> = [
      { role: 'img', accName: 'Banner Health', context: { interactive: true, urlHint: '/' } },
      { role: 'img', accName: 'ClickUp', context: { interactive: true, urlHint: '/' } },
      { role: 'img', accName: 'Iconify', context: { interactive: true, urlHint: '/' } },
      { role: 'button', accName: 'sRGB', context: { interactive: true } },
      { role: 'button', accName: 'Delete invoice', context: { interactive: true, urlHint: '/icons/delete.svg' } },
      { role: 'link', accName: 'annual-report-2026.pdf', context: { interactive: true, isDownload: true, urlHint: '/files/annual-report-2026.pdf' } },
    ]

    for (const sample of cleanCases) {
      const outcome = auditAccName(sample)
      expect(outcome.status, `Expected "${sample.accName}" to pass`).toBe('pass')
    }
  })

  it('reports WebGpuUnavailable cleanly when navigator.gpu is absent', async () => {
    expect(isWebGpuSupported()).toBe(false)
    const meta = JSON.parse(readFileSync(resolve(WEIGHTS_DIR, 'meta.json'), 'utf8')) as ModelMeta
    const raw = new Uint8Array(readFileSync(resolve(WEIGHTS_DIR, 'model2vec_mlp_int8.bin')))
    const res = await createWebGpuModel(meta, raw)
    expect(res._tag).toBe('Err')
    if (res._tag === 'Err')
      expect(res.error.code).toBe('WebGpuUnavailable')
  })
})
