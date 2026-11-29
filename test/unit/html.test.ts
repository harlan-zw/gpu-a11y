import { describe, expect, it } from 'vitest'
import { createAxeSpec } from '../../src/axe.ts'
import { auditHtml, loadDefaultModelSync } from '../../src/index.ts'

describe('auditHtml & axe adapter', () => {
  it('uses a heading for links in the same bounded section', () => {
    const report = auditHtml(`
      <article><h2>Workshop cancellation policy</h2><p>Check the notice period before booking.</p>
        <a id="scoped" href="/workshops/cancellations">Learn more</a>
      </article>
      <article><a id="separate" href="/workshops/books">Learn more</a></article>
      <article><h2>Training workshops</h2><a id="competing" href="/book">Learn more</a><a href="/refunds">Read more</a></article>
      <article><h2 style="display: none">Workshop cancellation policy</h2><a id="hidden" href="/workshops/cancellations">Learn more</a></article>
      <div><div><h2>Workshop cancellation policy</h2></div><div><a id="unrelated" href="/travel-insurance">Learn more</a></div></div>
    `)
    const status = (id: string) => report.entries.find(entry => entry.input.selector === `a#${id}`)?.outcome.status
    expect(status('scoped')).toBe('pass')
    expect(status('separate')).toBe('fail')
    expect(status('competing')).toBe('fail')
    expect(status('hidden')).toBe('fail')
    expect(status('unrelated')).toBe('fail')
  })

  it('uses a descriptive nearby link only for the exact same destination', () => {
    const report = auditHtml(`
      <article>
        <a href="/sessions?year=2028#planning">Conference planning sessions</a>
        <a id="same" href="/sessions?year=2028#planning">Read more</a>
        <a id="fragment" href="/sessions?year=2028#speakers">Read more</a>
        <a id="query" href="/sessions?year=2029#planning">Read more</a>
        <a id="mismatch" href="/sessions?year=2028#planning" aria-label="Read more">Register for a session</a>
      </article>
      <footer><a id="footer" href="/sessions?year=2028#planning">Read more</a></footer>
    `)
    const outcome = (id: string) => report.entries.find(entry => entry.input.selector === `a#${id}`)?.outcome
    expect(outcome('same')?.status).toBe('pass')
    expect(outcome('fragment')?.status).toBe('fail')
    expect(outcome('query')?.status).toBe('fail')
    expect(outcome('footer')?.status).toBe('fail')
    expect(outcome('mismatch')).toMatchObject({ ruleId: 'gpu-a11y/label-in-name' })
  })

  it('recognizes a generic label with a trailing arrow', () => {
    const report = auditHtml('<main><a href="/guide">Learn more →</a></main>', { mode: 'rules' })
    expect(report.findings.find(entry => entry.input.role === 'link')?.outcome).toMatchObject({ ruleId: 'gpu-a11y/generic-interactive' })
  })

  it('rejects a welcome heading and a heading that contains the audited link', () => {
    const result = auditHtml(`
      <section><h2>Welcome to Lakeview</h2><a href="/medical-appointment">Learn more</a></section>
      <section><h2>Workshop listings <a href="/schedule">More</a></h2></section>
    `, { mode: 'rules' })
    expect(result.findings.filter(entry => entry.input.role === 'link').map(entry => entry.input.accName)).toEqual(['Learn more', 'More'])
  })

  it('accepts a descriptive same-destination link whose name starts with a year', () => {
    const result = auditHtml(`
      <article><a href="/schedule">2028 conference schedule</a><a href="/schedule">Read more</a></article>
    `, { mode: 'rules' })
    expect(result.entries.find(entry => entry.input.accName === 'Read more')?.outcome.status).toBe('pass')
  })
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
