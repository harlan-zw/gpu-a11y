import { describe, expect, it } from 'vitest'
import { createAxeSpec } from '../../src/axe.ts'
import { auditHtml, loadDefaultModelSync } from '../../src/index.ts'

describe('auditHtml & axe adapter', () => {
  it('keeps descriptive document link text that includes a filename', () => {
    const report = auditHtml(`
      <title>Hosting guides</title>
      <a href="/move-app-to-azure.pdf">Download PDF move-app-to-azure.pdf</a>
    `)
    const entry = report.entries.find(entry => entry.input.accName === 'Download PDF move-app-to-azure.pdf')
    expect(entry?.outcome.status).toBe('pass')
  })

  it('flags a bare filename as a link name', () => {
    const report = auditHtml(`
      <title>Hosting guides</title>
      <a href="/files/8235.pdf">8235.pdf</a>
    `, { mode: 'rules' })
    expect(report.findings.find(entry => entry.input.accName === '8235.pdf')?.outcome).toMatchObject({
      status: 'fail',
      ruleId: 'gpu-a11y/filename',
    })
  })

  it('keeps a named PDF link when related text supports its purpose', () => {
    const html = `
      <title>Hosting guides</title>
      <p>Host your application in the Oracle Cloud with Django and containers.
        <a id="matching" href="/hosting-django-on-oracle.pdf?download=1">Download PDF hosting-django-on-oracle.pdf</a>
      </p>
      <p>Host your application in the Oracle Cloud with Django and containers.
        <a id="mismatched" href="/download-1024.pdf">Download PDF hosting-django-on-oracle.pdf</a>
      </p>
    `
    const report = auditHtml(html)
    expect(report.entries.find(entry => entry.input.selector === 'a#matching')?.outcome.status).toBe('pass')
    expect(report.findings.find(entry => entry.input.selector === 'a#mismatched')?.outcome.defect).toBe('filename-or-code')
    expect(auditHtml(html, { mode: 'model' }).findings.find(entry => entry.input.selector === 'a#matching')?.outcome.defect).toBe('filename-or-code')
  })

  it('catches semantic defects in HTML while keeping valid brand links and decorative images clean', () => {
    const html = `
      <header>
        <a href="/"><img src="/logo.svg" alt="Banner Health"></a>
        <img src="/divider.svg" alt="">
        <button aria-label="Delete invoice"><img src="/icons/delete.svg" alt=""></button>
      </header>
      <main>
        <button id="search-btn"><img src="/icons/search.svg" alt="magnifying glass icon"></button>
        <figure>
          <img src="/chart.png" alt="Quarterly revenue growth">
          <figcaption>Quarterly revenue growth</figcaption>
        </figure>
        <a href="/blog/a">Learn more</a>
        <a href="/blog/b">Learn more</a>
        <a href="/blog/c">Learn more</a>
      </main>
    `

    const report = auditHtml(html)
    expect(report.backend).toBe('cpu')
    expect(report.failed).toBeGreaterThanOrEqual(3)

    const defects = report.findings
      .filter(f => f.outcome.status === 'fail')
      .map(f => f.outcome.defect)

    expect(defects).toContain('visual-not-functional')
    expect(defects).toContain('redundant-with-context')
    expect(defects).toContain('ambiguous-in-context')

    const logoEntry = report.entries.find(e => e.input.accName === 'Banner Health')
    expect(logoEntry?.outcome.status).toBe('pass')

    const deleteEntry = report.entries.find(e => e.input.accName === 'Delete invoice')
    expect(deleteEntry?.outcome.status).toBe('pass')
  })

  it('evaluates nodes through the axe-core check adapter', () => {
    const loaded = loadDefaultModelSync()
    expect(loaded._tag).toBe('Ok')
    if (loaded._tag !== 'Ok')
      return

    const spec = createAxeSpec({ model: loaded.value })
    const check = spec.checks[0]

    const badImg = {
      tagName: 'IMG',
      textContent: '',
      parentElement: null,
      getAttribute: (name: string) => name === 'alt' ? 'IMG_9921.jpg' : null,
      hasAttribute: (name: string) => name === 'alt',
      closest: () => null,
      querySelector: () => null,
      querySelectorAll: () => [],
    }

    const goodImg = {
      tagName: 'IMG',
      textContent: '',
      parentElement: null,
      getAttribute: (name: string) => name === 'alt' ? 'Banner Health' : null,
      hasAttribute: (name: string) => name === 'alt',
      closest: () => null,
      querySelector: () => null,
      querySelectorAll: () => [],
    }

    expect(check.evaluate(badImg)).toBe(false)
    expect(check.evaluate(goodImg)).toBe(true)
  })
})
