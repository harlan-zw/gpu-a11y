import { describe, expect, it } from 'vitest'
import { createAxeSpec } from '../../src/axe.ts'
import { auditAccName, auditHtml, extractAllFromHtml, loadDefaultModelSync } from '../../src/index.ts'

describe('auditHtml & axe adapter', () => {
  it('keeps descriptive link labels with filenames clear while still flagging raw filenames and image filenames', () => {
    const report = auditHtml(`
      <a id="descriptive" href="/files/report.pdf">Download annual report.pdf</a>
      <a id="raw-link" href="/files/report.pdf">report-2026.pdf</a>
      <a id="download-attr" href="/files/report.pdf" download>report-2026.pdf</a>
      <img id="raw-img" src="/hero.png" alt="Banner hero.png">
    `, { mode: 'rules' })
    const outcome = (selector: string) => report.entries.find(e => e.input.selector === selector)?.outcome
    expect(outcome('a#descriptive')?.status).toBe('pass')
    expect(outcome('a#raw-link')).toMatchObject({ status: 'fail', ruleId: 'gpu-a11y/filename' })
    expect(outcome('a#download-attr')?.status).toBe('pass')
    expect(outcome('img#raw-img')).toMatchObject({ status: 'fail', ruleId: 'gpu-a11y/filename' })
  })

  it('ignores SVG and template title elements when extracting document pageTitle', () => {
    const batch = extractAllFromHtml(`
      <html>
        <body>
          <svg><title>Logo icon</title></svg>
          <template><title>Template title</title></template>
          <a href="/about">About us</a>
        </body>
      </html>
    `)
    expect(batch.pageTitle).toBeUndefined()

    const withHead = extractAllFromHtml(`
      <html>
        <head><title>Pricing plans</title></head>
        <body><svg><title>Checkmark</title></svg></body>
      </html>
    `)
    expect(withHead.pageTitle).toBe('Pricing plans')
  })

  it('parses oversized HTML tags (>16 KB attributes) linearly without corrupting following DOM', () => {
    const bigPayload = 'x'.repeat(20_000)
    const html = `
      <div data-state="${bigPayload}">
        <a id="ok" href="/docs/guide">Read documentation</a>
        <a id="bad" href="/other">Click here</a>
      </div>
    `
    const report = auditHtml(html, { mode: 'rules' })
    const ok = report.entries.find(e => e.input.selector === 'a#ok')
    const bad = report.entries.find(e => e.input.selector === 'a#bad')
    expect(ok?.outcome.status).toBe('pass')
    expect(bad?.outcome).toMatchObject({ status: 'fail', ruleId: 'gpu-a11y/generic-interactive' })
  })

  it('resolves generic and repeated links from scoped cards, same-destination peers, and enclosing passages', () => {
    const report = auditHtml(`
      <article>
        <h2>Solar demonstration</h2>
        <a id="card-heading" href="/projects/solar-demo">Read more</a>
      </article>
      <article>
        <a href="/projects/wind-demo">Wind demonstration</a>
        <a id="same-dest" href="/projects/wind-demo">Read more</a>
      </article>
      <p>Review our <a id="passage-link" href="/privacy-policy">privacy policy here</a>.</p>
      <p>For the winter bus timetable, <a id="opaque-passage" href="/r/25">click here</a>.</p>
      <article><a id="unexplained-1" href="/records/1">Read more</a></article>
      <article><a id="unexplained-2" href="/records/2">Read more</a></article>
    `)
    const outcome = (selector: string) => report.entries.find(e => e.input.selector === selector)?.outcome
    expect(outcome('a#card-heading')?.status).toBe('pass')
    expect(outcome('a#same-dest')?.status).toBe('pass')
    expect(outcome('a#passage-link')?.status).toBe('pass')
    expect(outcome('a#opaque-passage')?.status).toBe('pass')
    expect(outcome('a#unexplained-1')).toMatchObject({ status: 'fail', ruleId: 'gpu-a11y/generic-interactive' })
    expect(outcome('a#unexplained-2')).toMatchObject({ status: 'fail', ruleId: 'gpu-a11y/generic-interactive' })
  })

  it('keeps link-href contradictions ahead of duplicate checks and preserves auditHtml/auditAccName parity', () => {
    const report = auditHtml(`
      <a id="terms" href="/terms-of-service">Privacy</a>
      <a id="privacy" href="/privacy-policy">Privacy</a>
      <a id="dup1" href="/records/1">View report</a>
      <a id="dup2" href="/records/2">View report</a>
      <a id="dup3" href="/records/3">View report</a>
    `, { mode: 'rules' })
    expect(report.entries.find(e => e.input.selector === 'a#terms')?.outcome).toMatchObject({
      status: 'fail',
      ruleId: 'gpu-a11y/link-href-contradiction',
    })
    expect(report.entries.find(e => e.input.selector === 'a#dup1')?.outcome).toMatchObject({
      status: 'fail',
      ruleId: 'gpu-a11y/duplicate-interactive',
    })
    expect(auditAccName({ role: 'link', accName: 'View report', context: { urlHint: '/records/1', duplicateCount: 3 } }, { mode: 'rules' }))
      .toMatchObject({ status: 'fail', ruleId: 'gpu-a11y/duplicate-interactive' })
  })

  it('keeps unscoped generic action links from borrowing purpose outside semantic cards', () => {
    const report = auditHtml(`
      <div><a href="/boats">River boats</a><a id="unscoped" href="/boats">View</a></div>
      <div><a href="/lakes">Inland lakes</a><a href="/lakes">View</a></div>
      <article><a href="/parks">National parks</a><a id="scoped" href="/parks">View</a></article>
    `, { mode: 'rules' })
    const status = (selector: string) => report.entries.find(e => e.input.selector === selector)?.outcome.status
    expect(status('a#unscoped')).toBe('fail')
    expect(status('a#scoped')).toBe('pass')
  })

  it('strips zero-width characters in live regions, decodes numeric entities, and ignores non-status interactive live elements', () => {
    const html = `
      <span aria-live="polite">\u200C</span>
      <button type="submit" aria-live="assertive">Submit</button>
      <div role="alert"><button>close</button></div>
      <div role="alert">Something went wrong. Please try again later.</div>
      <a id="entity-link" href="/bio">Oprah&#x27;s Guide &#039;26</a>
      <span id="country-lbl">Country/region</span>
      <button aria-describedby="country-lbl">Australia | AUD $</button>
    `
    const batch = extractAllFromHtml(html)
    expect(batch.accNames.find(a => a.selector === 'a#entity-link')?.accName).toBe('Oprah\'s Guide \'26')
    expect(batch.ariaDescriptions).toEqual([])
    expect(batch.ariaLives).toHaveLength(1)
    expect(batch.ariaLives[0]?.text).toBe('Something went wrong. Please try again later.')

    const report = auditHtml(html)
    expect(report.findings.filter(f => f.head === 'aria-live' || f.head === 'aria-description')).toEqual([])
  })

  it('scopes repeated button counts by dialog/form boundaries and climbs empty wrapper divs for button context', () => {
    const html = `
      <dialog><h2>Shipping info</h2><div class="btn-wrap"><button id="c1">Close</button></div></dialog>
      <dialog><h2>Sizing chart</h2><div class="btn-wrap"><button id="c2">Close</button></div></dialog>
      <dialog><h2>Returns policy</h2><div class="btn-wrap"><button id="c3">Close</button></div></dialog>
      <main>
        <div class="row"><button id="dup1">Edit</button></div>
        <div class="row"><button id="dup2">Edit</button></div>
        <div class="row"><button id="dup3">Edit</button></div>
      </main>
    `
    const batch = extractAllFromHtml(html)
    const c1 = batch.accNames.find(a => a.selector === 'button#c1')
    const dup1 = batch.accNames.find(a => a.selector === 'button#dup1')
    expect(c1?.context.duplicateCount).toBe(1)
    expect(c1?.context.adjacentVisibleTextNoSelf).toContain('Shipping info')
    expect(dup1?.context.duplicateCount).toBe(3)

    const report = auditHtml(html)
    expect(report.entries.find(e => e.input.selector === 'button#c1')?.outcome.status).toBe('pass')
    expect(report.entries.find(e => e.input.selector === 'button#dup1')?.outcome.status).toBe('fail')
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

  it('skips Tailwind desktop-hidden spans in visibleLabel and deduplicates trailing-slash or same-origin links', () => {
    const html = `
      <a id="md-link" href="/docs/intro.md" aria-label="View as Markdown">
        <span class="sm:hidden">Markdown</span>
        <span class="hidden sm:inline">View as Markdown</span>
      </a>
      <button id="date-btn" aria-label="Date range: Last 28 days vs prev">
        <span>Last 28 days</span>
        <span class="hidden whitespace-nowrap">28d</span>
        <span> vs prev</span>
      </button>
      <a id="g1" href="https://gscdump.com/">gscdump</a>
      <a id="g2" href="https://gscdump.com">gscdump</a>
      <a id="h1" href="/">Nuxt SEO</a>
      <a id="h2" href="https://nuxtseo.com">Nuxt SEO</a>
    `
    const batch = extractAllFromHtml(html, { url: 'https://nuxtseo.com/docs/intro' })
    expect(batch.accNames.find(a => a.selector === 'a#md-link')?.context.visibleLabel).toBe('View as Markdown')
    expect(batch.accNames.find(a => a.selector === 'button#date-btn')?.context.visibleLabel).toBe('Last 28 days vs prev')
    expect(batch.accNames.find(a => a.selector === 'a#g1')?.context.duplicateCount).toBe(1)
    expect(batch.accNames.find(a => a.selector === 'a#h1')?.context.duplicateCount).toBe(1)

    const report = auditHtml(html, { url: 'https://nuxtseo.com/docs/intro' })
    expect(report.failed).toBe(0)
  })

  it('attaches W3C WCAG metadata, catches chart placeholders and bare stat links, and exempts nav More disclosures and localhost links', () => {
    const html = `
      <nav><button aria-expanded="false">More</button></nav>
      <p>Open <a href="http://localhost:3000">http://localhost:3000</a> in your browser.</p>
      <svg role="img" aria-label="Chart visualization"></svg>
      <a href="https://github.com/nuxt/devtools">3.3K</a>
      <button aria-label="copy button">Copy</button>
      <a href="https://vercel.com"><img src="/vercel.svg" alt="Vercel logo"><span>Vercel</span></a>
    `
    const report = auditHtml(html, { url: 'https://nuxt.com/modules' })
    const byRule = new Map(report.findings.map(f => [f.outcome._tag === 'Flag' ? f.outcome.ruleId : '', f.outcome]))

    // Exempted patterns do not fire.
    expect(byRule.has('gpu-a11y/generic-interactive')).toBe(false)
    expect(byRule.has('gpu-a11y/filename')).toBe(false)

    // Caught patterns carry accurate W3C WCAG / WAI-ARIA metadata.
    const chart = byRule.get('gpu-a11y/generic-alt')
    expect(chart?._tag === 'Flag' && chart.wcag?.sc).toBe('1.1.1')
    expect(chart?._tag === 'Flag' && chart.wcag?.level).toBe('A')

    const stat = byRule.get('gpu-a11y/bare-stat-link')
    expect(stat?._tag === 'Flag' && stat.wcag?.sc).toBe('2.4.4')
    expect(stat?._tag === 'Flag' && stat.wcag?.level).toBe('A')

    const roleEcho = byRule.get('gpu-a11y/aria-label-role-echo')
    expect(roleEcho?._tag === 'Flag' && roleEcho.wcag?.level).toBe('best-practice')
    expect(roleEcho?._tag === 'Flag' && roleEcho.wcag?.url).toContain('w3.org/WAI/ARIA/apg')

    const logoRedundant = byRule.get('gpu-a11y/exact-redundant')
    expect(logoRedundant?._tag === 'Flag' && logoRedundant.wcag?.level).toBe('best-practice')
  })
})
