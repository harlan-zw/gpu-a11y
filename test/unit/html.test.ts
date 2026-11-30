import { describe, expect, it } from 'vitest'
import { createAxeSpec } from '../../src/axe.ts'
import { auditAccName, auditHtml, loadDefaultModelSync } from '../../src/index.ts'

describe('auditHtml & axe adapter', () => {
  it('flags a cart count beside an unrelated wishlist link', () => {
    const result = auditHtml('<nav><div><a href="/wishlist">Wishlist</a><a href="/checkout/cart">0</a></div></nav>')
    expect(result.findings.map(entry => entry.outcome)).toMatchObject([
      { status: 'fail', ruleId: 'gpu-a11y/cart-count', defect: 'ambiguous-in-context' },
    ])
  })

  it('keeps long header attributes out of cart context and link findings', () => {
    const styleData = 'cart > '.repeat(90_000)
    const report = auditHtml(`
      <nav><div><a id="count" href="/cart">0</a></div>
        <header data-settings='${styleData}
          <a id="attribute-link" href="/cart">1</a>'>Shop supplies</header>
      </nav>
    `, { mode: 'rules' })

    const links = report.entries.filter(({ input }) => input.role === 'link')
    expect(links.map(({ input, outcome }) => [input.selector, outcome.status]))
      .toEqual([['a#count', 'fail']])
    expect(links[0]?.outcome).toMatchObject({ ruleId: 'gpu-a11y/cart-count' })
  })

  it('keeps a cart label that follows a long attribute', () => {
    const styleData = 'x'.repeat(32_000)
    const report = auditHtml(`<a href="/cart" data-settings="${styleData}" aria-label="Shopping cart (0)">0</a>`, { mode: 'rules' })

    expect(report.entries.find(({ input }) => input.role === 'link')?.input.accName).toBe('Shopping cart (0)')
    expect(report.findings).toEqual([])
  })

  it('keeps normal recovery when an unquoted attribute contains a stray quote', () => {
    const html = `<div data-label=it's>Menu</div><a href="/cart" aria-label="Shopping cart (0)">0</a>`
    const report = auditHtml(html, { mode: 'rules' })

    expect(report.entries.find(({ input }) => input.role === 'link')?.input.accName).toBe('Shopping cart (0)')
  })

  it('only reports a floating cart count when its source wrapper is active', () => {
    const html = `
      <div id="floatingCart" class="floating-cart hidden"><a id="hidden-count" href="/cart">0</a></div>
      <header data-settings='${'cart > '.repeat(90_000)}'>Shop supplies</header>
      <nav><div><a id="count" href="/cart">0</a></div></nav>
    `
    const report = auditHtml(html, { mode: 'rules' })
    const cartWarnings = report.findings.filter(({ outcome }) => outcome._tag === 'Flag' && outcome.ruleId === 'gpu-a11y/cart-count')

    expect(cartWarnings.map(({ input }) => input.selector)).toEqual(['a#count'])
  })

  it.each([
    '<a href="/cart" title="View your cart">0</a>',
    '<a href="/cart" aria-describedby="cart-label">0</a><p id="cart-label">View shopping bag</p>',
    '<div><div><div><a href="/cart">0</a></div></div><div>My Cart</div></div>',
    '<a href="/basket" aria-controls="bag">0</a><div id="bag" hidden>Shopping bag</div>',
    '<a href="/cart" aria-label="Shopping cart, 0 items">0</a>',
    '<a href="/cs/cart">0</a>',
    '<nav style="display: none"><a href="/cart">0</a></nav>',
    '<a href="/comments/page/3">3</a>',
  ])('leaves supported cart labels and other number links clear (%s)', (html) => {
    const result = auditHtml(html, { mode: 'rules' })
    expect(result.findings.some(({ outcome }) => outcome._tag === 'Flag' && outcome.ruleId === 'gpu-a11y/cart-count')).toBe(false)
  })

  it.each([
    { count: '0', label: '', neighbor: '', expected: ['a#count'] },
    { count: '0', label: '<span>My cart</span>', neighbor: '', expected: [] },
    { count: '<span style="display:none">0</span>', label: '', neighbor: '', expected: [] },
    { count: '0', label: '', neighbor: '<div><span>My cart</span></div>', expected: [] },
    {
      count: '0',
      label: '',
      neighbor: '<div><div><div><header><h2>Shopping cart</h2><button>Close cart</button></header></div></div></div>',
      expected: ['a#count'],
    },
  ])('uses the cart link’s own wrapper when the surrounding menu is large ($count $label $neighbor)', ({ count, label, neighbor, expected }) => {
    const menu = '<li><a href="/supplies">Shop supplies</a></li>'.repeat(40)
    const report = auditHtml(`<nav><ul>${menu}<li><a id="count" href="/cart">${count}</a>${label}</li>${neighbor ? `<li>${neighbor}</li>` : ''}</ul></nav>`, { mode: 'rules' })
    const cartWarnings = report.findings
      .filter(({ outcome }) => outcome._tag === 'Flag' && outcome.ruleId === 'gpu-a11y/cart-count')
      .map(({ input }) => input.selector)

    expect(cartWarnings).toEqual(expected)
  })

  it('keeps repeated category names with matching destinations clear', () => {
    const result = auditHtml(`
      <nav aria-label="Weekend gear">
        <a href="/women/hiking-shoes">Shoes</a><a href="/men/trail-shoes">Shoes</a>
        <a href="/women/bj%C3%B6rn-borg">Björn Borg</a>
        <a href="/men/bjorn-borg">Björn Borg</a>
        <a href="/kids/bjorn-borg">Björn Borg</a>
      </nav>
    `)
    expect(result.findings.filter(entry => entry.input.role === 'link')).toEqual([])
  })

  it('uses a repeated link’s own card, while leaving unresolved repetitions for review', () => {
    const result = auditHtml(`
      <article><h2>Solar demonstration</h2><a id="explained" href="/projects/solar-demo">View report</a></article>
      <article><a id="unknown" href="/records/7">View report</a></article>
      <article><a href="/records/8">View report</a></article>
      <a id="photos" href="/projects/solar/photos">Photos</a><a href="/projects/wind/photos">Photos</a>
      <a id="generic" href="/one">Read more</a><a href="/two">Read more</a>
    `, { mode: 'rules' })
    const outcome = (id: string) => result.entries.find(entry => entry.input.selector === `a#${id}`)?.outcome
    expect(outcome('explained')?.status).toBe('pass')
    expect(outcome('unknown')).toMatchObject({ status: 'review', ruleId: 'gpu-a11y/duplicate-interactive' })
    expect(outcome('photos')?.status).toBe('review')
    expect(outcome('generic')).toMatchObject({ status: 'fail', ruleId: 'gpu-a11y/generic-interactive' })
  })

  it('keeps an explicit destination contradiction when a short label repeats', () => {
    const result = auditHtml('<a id="terms" href="/terms-of-service">Privacy</a><a href="/privacy-policy">Privacy</a>', { mode: 'rules' })
    expect(result.entries.find(entry => entry.input.selector === 'a#terms')?.outcome).toMatchObject({
      status: 'fail',
      ruleId: 'gpu-a11y/link-href-contradiction',
    })
  })

  it('keeps unscoped action links from borrowing purpose from nearby links', () => {
    const result = auditHtml(`
      <div><a href="/boats">River boats</a><a id="view" href="/boats">View</a></div>
      <div><a href="/lakes">Inland lakes</a><a href="/lakes">View</a></div>
      <article><a href="/parks">National parks</a><a id="scoped-view" href="/parks">View</a></article>
    `)
    const status = (id: string) => result.entries.find(entry => entry.input.selector === `a#${id}`)?.outcome.status
    expect(status('view')).toBe('fail')
    expect(status('scoped-view')).toBe('pass')
  })

  it.each(['Clickable link', 'Social Icon'])('fails repeated links labeled %s when their targets stay unclear', (label) => {
    const result = auditHtml(`
      <div><a href="/people/rowan">Rowan Ellis</a><a id="unscoped" href="/people/rowan">${label}</a></div>
      <div><a href="/people/lee">Lee Kim</a><a href="/people/lee">${label}</a></div>
      <article><a href="/people/lee">Lee Kim</a><a id="explained" href="/people/lee">${label}</a></article>
    `)
    const outcome = (id: string) => result.entries.find(entry => entry.input.selector === `a#${id}`)?.outcome
    expect(outcome('unscoped')).toMatchObject({ status: 'fail', ruleId: 'gpu-a11y/duplicate-interactive' })
    expect(outcome('explained')?.status).toBe('pass')
  })

  it('keeps profile links in menus with named triggers available for review', () => {
    const result = auditHtml(`
      <div><a href="/member/1">Rowan Ellis</a><ul><li><a id="profile" href="/member/1">View Profile</a></li></ul></div>
      <div><a href="/member/2">Lee Kim</a><ul><li><a href="/member/2">View Profile</a></li></ul></div>
      <div><a href="/member/3">Sam Chen</a><ul><li><a href="/member/3">View Profile</a></li></ul></div>
    `, { mode: 'rules' })
    expect(result.entries.find(entry => entry.input.selector === 'a#profile')?.outcome.status).toBe('review')
  })

  it('fails repeated unqualified names for distinct regional versions', () => {
    const result = auditHtml(`
      <nav aria-label="Choose your language">
        <a id="regional" href="/en-CA/">English</a><a href="/en-AU/">English</a>
        <a id="named" href="/en-GB/">English (United Kingdom)</a>
      </nav>
      <nav aria-label="Help articles">
        <a id="article" href="/en-GB/help">English</a><a href="/en-CA/help">English</a>
      </nav>
    `, { mode: 'rules' })
    const outcome = (id: string) => result.entries.find(entry => entry.input.selector === `a#${id}`)?.outcome
    expect(outcome('regional')).toMatchObject({ status: 'fail', ruleId: 'gpu-a11y/duplicate-interactive' })
    expect(outcome('named')?.status).toBe('pass')
    expect(outcome('article')?.status).toBe('review')
  })

  it('keeps a repeated product collection label from borrowing an individual product name', () => {
    const result = auditHtml(`
      <article><a href="/products/oak-table">Oak table</a><a id="product" href="/products/oak-table">Similar Products</a></article>
      <article><a href="/products/pine-table">Pine table</a><a href="/products/pine-table">Similar Products</a></article>
      <a id="collection" href="/collections/similar-products">Similar Products</a>
    `)
    const status = (id: string) => result.entries.find(entry => entry.input.selector === `a#${id}`)?.outcome.status
    expect(status('product')).toBe('fail')
    expect(status('collection')).toBe('pass')
  })

  it('retains the duplicate failure for inputs that only supply a repeat count', () => {
    expect(auditAccName({ role: 'link', accName: 'View report', context: { urlHint: '/records/7', duplicateCount: 3 } }, { mode: 'rules' }))
      .toMatchObject({ status: 'fail', ruleId: 'gpu-a11y/duplicate-interactive' })
  })

  it('resolves generic links from the sentence enclosing the actual link', () => {
    const report = auditHtml(`
      <p>For the winter bus timetable, <a id="schedule" href="/r/25">click here</a>.
        For more information, <a id="unspecified" href="/r/26">click here</a>.</p>
      <p><a id="after" href="/r/31">Learn more</a> about applying for a fishing permit.</p>
      <p>Our company recently won several awards. <a id="unrelated" href="/contact">Learn more</a>.</p>
    `)
    const status = (id: string) => report.entries.find(entry => entry.input.selector === `a#${id}`)?.outcome.status
    expect(status('schedule')).toBe('pass')
    expect(status('after')).toBe('pass')
    expect(status('unspecified')).toBe('fail')
    expect(status('unrelated')).toBe('fail')
  })

  it('keeps warnings for competing actions and contradictory targets in a paragraph', () => {
    const report = auditHtml(`
      <p>For our account privacy policy, <a href="/account/terms-of-service">click here</a>.</p>
      <p>For our mortgage eligibility and pricing information, <a href="/mortgages">learn more</a> or <a href="/pricing">click here</a>.</p>
    `, { mode: 'rules' })
    expect(report.findings.filter(entry => entry.input.role === 'link')).toHaveLength(3)
  })

  it('isolates an explicitly introduced action from the preceding control', () => {
    const report = auditHtml(`
      <p>You can contact <a id="support" href="/customer-service">here</a>, or log in to download your payslips <a id="login" href="/login">here</a>.</p>
      <p>For our warranty policy, visit <a id="warranty" href="/help/warranties">here</a>.</p>
      <ul><li><div>Apply for a housing scholarship.</div><a id="outside" href="/scholarships">Learn more</a></li></ul>
      <p><span style="display:none">Apply for a housing scholarship</span><a id="hidden" href="/scholarships">Learn more</a></p>
    `, { mode: 'rules' })
    const outcome = (id: string) => report.entries.find(entry => entry.input.selector === `a#${id}`)?.outcome.status
    expect(outcome('support')).toBe('fail')
    expect(outcome('login')).toBe('pass')
    expect(outcome('warranty')).toBe('pass')
    expect(outcome('outside')).toBe('fail')
    expect(outcome('hidden')).toBe('fail')
  })

  it('uses the enclosing list item and excludes sibling and nested items', () => {
    const report = auditHtml(`
      <ul>
        <li>Download the hiking permit application <a id="permit" href="/forms/hiking-permit.pdf">here</a>.</li>
        <li><ul><li>Read the cancellation policy</li></ul><a id="nested" href="/cancellations">Learn more</a></li>
        <li>Workshop refunds</li>
        <li><a id="sibling" href="/refunds">Learn more</a></li>
      </ul>
    `)
    const status = (id: string) => report.entries.find(entry => entry.input.selector === `a#${id}`)?.outcome.status
    expect(status('permit')).toBe('pass')
    expect(status('nested')).toBe('fail')
    expect(status('sibling')).toBe('fail')
  })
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

  it('uses the one heading in a card through nested wrappers', () => {
    const result = auditHtml(`
      <article>
        <div><header><div><h2>Winter bus timetable</h2></div></header></div>
        <div><div><div><a id="bus" href="/entry/102">Read more</a></div></div></div>
      </article>
      <article><div><h2>Housing assistance grants</h2></div>
        <a id="other" href="/tax/brackets">Read more</a>
      </article>
      <article><div><div><h2>Working with tour guides</h2></div></div>
        <a id="shared-word" href="/dining/with-friends">Read more</a>
      </article>
    `, { mode: 'rules' })
    const outcome = (id: string) => result.entries.find(entry => entry.input.selector === `a#${id}`)?.outcome.status
    expect(outcome('bus')).toBe('pass')
    expect(outcome('other')).toBe('fail')
    expect(outcome('shared-word')).toBe('fail')
  })

  it('keeps a card link clear when a link around its heading names the same destination', () => {
    const result = auditHtml(`
      <article>
        <a href="/trees/102"><h2>Double crimson hawthorn</h2></a>
        <div><a id="same" href="/trees/102">Learn more</a></div>
        <div><a id="other" href="/trees/103">Learn more</a></div>
      </article>
    `, { mode: 'rules' })
    const outcome = (id: string) => result.entries.find(entry => entry.input.selector === `a#${id}`)?.outcome.status
    expect(outcome('same')).toBe('pass')
    expect(outcome('other')).toBe('fail')
  })

  it('keeps a generic topic when the entire heading matches the destination slug', () => {
    const result = auditHtml(`
      <article><div><h2>About Us</h2></div><p><a id="about" href="/pages/about-us">Read more</a></p></article>
      <article><div><h2>About Us</h2></div><p><a id="service" href="/pages/about-refunds">Read more</a></p></article>
    `, { mode: 'rules' })
    const outcome = (id: string) => result.entries.find(entry => entry.input.selector === `a#${id}`)?.outcome.status
    expect(outcome('about')).toBe('pass')
    expect(outcome('service')).toBe('fail')
  })

  it('keeps repeated cards separate and requires a specific heading', () => {
    const result = auditHtml(`
      <div>
        <div><div><h2>Local bird migration</h2></div><div><a id="birds" href="/story/301">Read more</a></div></div>
        <div><div><h2>Waterfront trail access</h2></div><div><a id="trail" href="/story/302">Read more</a></div></div>
        <div><a id="orphan" href="/story/303">Read more</a></div>
      </div>
      <section><h2>Ready to learn more?</h2><a id="vague" href="/entry/104">Learn more</a></section>
    `, { mode: 'rules' })
    const outcome = (id: string) => result.entries.find(entry => entry.input.selector === `a#${id}`)?.outcome.status
    expect(outcome('birds')).toBe('pass')
    expect(outcome('trail')).toBe('pass')
    expect(outcome('orphan')).toBe('fail')
    expect(outcome('vague')).toBe('fail')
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
