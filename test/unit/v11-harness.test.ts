import { describe, expect, it, vi } from 'vitest'
import { createUnifiedAuditor } from '../../src/deep.ts'
import {
  DEFAULT_V11_CALIBRATION,
  isEnglishText,
  logitsToV11Outcome,
  parseV11Calibration,
  serializeAccNameForV11,
  serializeAriaDescriptionForV11,
  serializeAriaLabelForV11,
  serializeAriaLiveForV11,
  serializeForV11,
  V11_CLASSES,
} from '../../src/v11.ts'

function logitsWithPeak(classIndex: number, peak = 4.0, base = -2.0): Float32Array {
  const arr = new Float32Array(V11_CLASSES.length).fill(base)
  arr[classIndex] = peak
  return arr
}

describe('v11 unified model harness', () => {
  it('serializes accname inputs with split [ADJ] and deduplicated [ENC]', () => {
    const prompt = serializeAccNameForV11({
      role: 'link',
      accName: 'Learn more',
      context: {
        interactive: true,
        visibleLabel: 'Learn more',
        adjacentVisibleTextNoSelf: 'Explore edge caching on Cloudflare Workers',
        enclosingText: 'Learn more Explore edge caching on Cloudflare Workers',
        urlHint: '/docs/caching',
        duplicateCount: 25,
        isDownload: true,
        isDisclosure: true,
      },
    })
    expect(prompt).toBe(
      '[TASK] accname [ROLE] link [INT] 1 [NAME] Learn more [VIS] Learn more [ADJ] Explore edge caching on Cloudflare Workers [URL] /docs/caching [DUP] 20 [DL] 1 [DISC] 1',
    )
    expect(prompt).not.toContain('[ENC]')

    const distinctEnc = serializeAccNameForV11({
      role: 'button',
      accName: 'Close',
      context: {
        interactive: true,
        adjacentVisibleTextNoSelf: 'Settings',
        enclosingText: 'Billing dialog header',
        urlHint: '/should-omit-on-button',
      },
    })
    expect(distinctEnc).toContain('[ENC] Billing dialog header')
    expect(distinctEnc).not.toContain('[URL]')
  })

  it('serializes aria-label, aria-description, and aria-live prompts canonically', () => {
    expect(serializeAriaLabelForV11({
      role: 'NAV',
      ariaLabel: 'Main   navigation',
      placeholderOrHeading: 'Site menu',
    })).toBe('[TASK] aria-label [ROLE] nav [LABEL] Main navigation [PH] Site menu')

    expect(serializeAriaDescriptionForV11({
      fieldLabel: 'Email address',
      description: 'Enter your email address here',
    })).toBe('[TASK] aria-description [FIELD] Email address [DESC] Enter your email address here')

    expect(serializeAriaLiveForV11({
      role: 'alert',
      politeness: 'assertive',
      text: 'Copied to clipboard',
    })).toBe('[TASK] aria-live [ROLE] alert [POL] assertive [TEXT] Copied to clipboard')

    expect(serializeForV11({
      head: 'aria-live',
      input: { politeness: 'polite', text: 'Done' },
    })).toBe('[TASK] aria-live [ROLE] status [POL] polite [TEXT] Done')
  })

  it('detects English Latin-script strings vs non-English scripts', () => {
    expect(isEnglishText('Learn more → pricing')).toBe(true)
    expect(isEnglishText('Café menu — 2026')).toBe(true)
    expect(isEnglishText('詳しくはこちら')).toBe(false)
    expect(isEnglishText('Перейти на главную')).toBe(false)
  })

  it('maps 15-class logits to calibrated WCAG-annotated AuditOutcomes', () => {
    const labelInNameIdx = V11_CLASSES.indexOf('label-in-name-mismatch')
    const res = logitsToV11Outcome(
      'accname',
      logitsWithPeak(labelInNameIdx, 5.0),
      { temperature: 1.5, failThreshold: 0.65, reviewThreshold: 0.45 },
    )
    expect(res.outcome._tag).toBe('Flag')
    if (res.outcome._tag === 'Flag') {
      expect(res.outcome.status).toBe('fail')
      expect(res.outcome.defect).toBe('label-in-name-mismatch')
      expect(res.outcome.source).toBe('model')
      expect(res.outcome.wcag?.sc).toBe('2.5.3')
    }

    const okRes = logitsToV11Outcome(
      'aria-live',
      logitsWithPeak(0, 5.0),
      { temperature: 1.4, failThreshold: 0.65, reviewThreshold: 0.45 },
    )
    expect(okRes.outcome._tag).toBe('Pass')
    expect(okRes.outcome.defect).toBe('ok')
  })

  it('runs zero-rules single-batch inference across all 4 tasks by default', async () => {
    const scorer = vi.fn(async (texts: readonly string[]) => texts.map((text) => {
      if (text.includes('IMG_1234.jpg'))
        return { logits: logitsWithPeak(V11_CLASSES.indexOf('filename-or-code'), 5.0) }
      if (text.includes('[TASK] aria-label'))
        return { logits: logitsWithPeak(V11_CLASSES.indexOf('role-echo-in-label'), 5.0) }
      if (text.includes('[TASK] aria-description'))
        return { logits: logitsWithPeak(V11_CLASSES.indexOf('paraphrased-label-echo'), 5.0) }
      if (text.includes('[TASK] aria-live'))
        return { logits: logitsWithPeak(V11_CLASSES.indexOf('assertive-abuse'), 5.0) }
      return { logits: logitsWithPeak(0, 5.0) }
    }))

    const auditor = await createUnifiedAuditor({ scorer })
    const report = await auditor.auditBatch({
      accNames: [
        { role: 'img', accName: 'IMG_1234.jpg', context: { adjacentVisibleTextNoSelf: '', urlHint: '', interactive: false, duplicateCount: 1 } },
        { role: 'link', accName: '詳しくはこちら', context: { adjacentVisibleTextNoSelf: '', urlHint: '/ja', interactive: true, duplicateCount: 1 } },
      ],
      ariaLabels: [{ role: 'nav', ariaLabel: 'Main navigation' }],
      ariaDescriptions: [{ fieldLabel: 'Email', description: 'Enter your email here' }],
      ariaLives: [{ role: 'alert', politeness: 'assertive', text: 'Copied to clipboard' }],
    })

    // Zero rules fired: even IMG_1234.jpg went to the model in ONE unified batch (non-English skipped).
    expect(scorer).toHaveBeenCalledTimes(1)
    expect(scorer.mock.calls[0][0]).toHaveLength(4)
    expect(report.total).toBe(5)
    expect(report.failed).toBe(4)
    expect(report.passed).toBe(1)
    expect(report.findings.every(f => f.outcome._tag === 'Flag' && f.outcome.source === 'model')).toBe(true)
    expect(report.findings.map(f => f.outcome.defect)).toEqual([
      'filename-or-code',
      'role-echo-in-label',
      'paraphrased-label-echo',
      'assertive-abuse',
    ])
  })

  it('short-circuits deterministic rules in hybrid mode before invoking the model', async () => {
    const scorer = vi.fn(async (texts: readonly string[]) => texts.map(() => ({ logits: logitsWithPeak(0, 5.0) })))
    const auditor = await createUnifiedAuditor({ mode: 'hybrid', scorer })
    const report = await auditor.auditBatch({
      accNames: [
        { role: 'img', accName: 'IMG_1234.jpg', context: { adjacentVisibleTextNoSelf: '', urlHint: '', interactive: false, duplicateCount: 1 } },
        { role: 'img', accName: 'Team standing by whiteboard', context: { adjacentVisibleTextNoSelf: '', urlHint: '', interactive: false, duplicateCount: 1 } },
      ],
      ariaLabels: [],
      ariaDescriptions: [],
      ariaLives: [],
    })

    expect(scorer).toHaveBeenCalledTimes(1)
    expect(scorer.mock.calls[0][0]).toHaveLength(1)
    expect(report.failed).toBe(1)
    expect(report.findings[0].outcome._tag === 'Flag' && report.findings[0].outcome.source).toBe('rule')
  })

  it('parses v11 calibration metadata safely with fallback defaults', () => {
    expect(parseV11Calibration(null)).toEqual(DEFAULT_V11_CALIBRATION)
    const parsed = parseV11Calibration({
      calibration: {
        'accname': { temperature: 1.85, failThreshold: 0.72, reviewThreshold: 0.54 },
        'aria-live': { temperature: 1.25 },
      },
    })
    expect(parsed.accname).toEqual({ temperature: 1.85, failThreshold: 0.72, reviewThreshold: 0.54 })
    expect(parsed['aria-live'].temperature).toBe(1.25)
    expect(parsed['aria-live'].failThreshold).toBe(DEFAULT_V11_CALIBRATION['aria-live'].failThreshold)
  })
})
