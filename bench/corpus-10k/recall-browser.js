/* eslint-disable e18e/prefer-static-regex, unicorn/prefer-dom-node-text-content, antfu/no-top-level-await, no-console -- dev-browser serializes browser callbacks and reads one JSON line. Rendered text is required. */
/* global browser, origin, pageIds, axeSource, laneCount */
const marker = 'data-gpu-a11y-recall-id'
const results = []
let next = 0

function inventory(marker) {
  const rows = {}
  const hidden = new WeakMap()
  function excluded(el) {
    if (!el)
      return false
    if (!hidden.has(el)) {
      hidden.set(el, el.inert || el.getAttribute('aria-hidden')?.toLowerCase() === 'true'
      || getComputedStyle(el).display === 'none' || excluded(el.parentElement))
    }
    return hidden.get(el)
  }
  const clean = (text, size = 250) => String(text ?? '').replace(/\s+/g, ' ').trim().slice(0, size)
  const textOf = el => clean(el?.innerText ?? el?.textContent)
  const path = (raw) => {
    if (!raw)
      return ''
    try {
      const url = new URL(raw, 'https://snapshot.invalid/')
      return /^https?:$/.test(url.protocol) ? clean(url.pathname) : url.protocol
    }
    catch { return '' }
  }
  function family(el, tag, role) {
    if (role === 'link')
      return 'link'
    if (['button', 'menuitem', 'tab'].includes(role))
      return 'button'
    if (['textbox', 'searchbox', 'combobox', 'listbox', 'spinbutton', 'slider', 'checkbox', 'radio', 'switch'].includes(role))
      return 'field'
    if (role === 'heading')
      return 'heading'
    if (role === 'img')
      return 'image'
    if (['status', 'alert', 'log', 'timer', 'marquee'].includes(role))
      return 'status'
    if (['a', 'area'].includes(tag) && el.hasAttribute('href'))
      return 'link'
    if (tag === 'input') {
      if (el.type === 'hidden')
        return ''
      return ['submit', 'reset', 'button', 'image'].includes(el.type) ? 'button' : 'field'
    }
    if (['button', 'summary'].includes(tag))
      return 'button'
    if (['select', 'textarea'].includes(tag))
      return 'field'
    if (/^h[1-6]$/.test(tag))
      return 'heading'
    if (tag === 'img')
      return 'image'
    if (['polite', 'assertive'].includes(el.getAttribute('aria-live')))
      return 'status'
    if (el.hasAttribute('aria-describedby') || el.hasAttribute('aria-description'))
      return 'description'
    return ''
  }
  let index = 0
  const headings = new WeakMap()
  for (const el of document.querySelectorAll(`[${marker}]`)) el.removeAttribute(marker)
  for (const el of document.querySelectorAll('a[href],area[href],input,button,summary,textarea,select,img,h1,h2,h3,h4,h5,h6,[role],[aria-live],[aria-description],[aria-describedby]')) {
    const tag = el.localName
    const kind = family(el, tag, el.getAttribute('role')?.trim().toLowerCase().split(/\s+/)[0])
    if (!kind || excluded(el) || ['collapse', 'hidden'].includes(getComputedStyle(el).visibility))
      continue
    if (tag !== 'area' && !el.checkVisibility({ contentVisibilityAuto: false }) && getComputedStyle(el).display !== 'contents')
      continue
    const id = String(++index)
    el.setAttribute(marker, id)
    const associated = []
    function add(source, text) {
      if (text && !associated.some(row => row.source === source && row.text === text))
        associated.push({ source, text })
    }
    for (const key of ['aria-labelledby', 'aria-describedby', 'aria-controls', 'aria-errormessage']) {
      for (const ref of (el.getAttribute(key) ?? '').split(/\s+/).filter(Boolean))
        add(key, textOf(document.getElementById(ref)))
    }
    for (const label of el.labels ?? []) add('label', textOf(label))
    for (const key of ['aria-label', 'aria-description', 'alt', 'title']) add(key, clean(el.getAttribute(key)))
    add('legend', textOf(el.closest('fieldset')?.querySelector(':scope > legend')))
    const container = el.closest('section,article,form,aside,nav,main,[role=group],[role=region],[role=dialog]')
    if (container && !headings.has(container))
      headings.set(container, textOf(container.querySelector('h1,h2,h3,h4,h5,h6,[role=heading]')))
    const attributes = {}
    for (const key of ['role', 'type', 'alt', 'title', 'placeholder', 'aria-label', 'aria-description', 'aria-live', 'aria-expanded', 'aria-haspopup']) {
      if (el.hasAttribute(key))
        attributes[key] = clean(el.getAttribute(key))
    }
    rows[id] = {
      family: kind,
      tag,
      associated,
      attributes,
      visible: tag === 'textarea' || tag === 'select' ? '' : textOf(el),
      nearby: clean([el.previousElementSibling, el.nextElementSibling].map(textOf).filter(Boolean).join(' | ')),
      heading: headings.get(container) ?? '',
      target: path(el.getAttribute('href') || el.getAttribute('src')),
    }
  }
  return rows
}

async function audit(marker) {
  const output = await window.axe.run(document, { elementRef: true })
  const mapped = rows => rows.map(row => ({
    rule: row.id,
    nodes: row.nodes.map(node => node.element?.getAttribute(marker)).filter(Boolean),
  }))
  return { version: output.testEngine.version, violations: mapped(output.violations), incomplete: mapped(output.incomplete) }
}

function attributes(dom) {
  const attrs = {}
  const allowed = [marker, 'id', 'role', 'href', 'src', 'name', 'autocomplete', 'placeholder', 'lang', 'download', 'alt', 'type', 'title']
  const nodes = dom.documents[0].nodes
  for (let index = 0; index < nodes.nodeName.length; index++) {
    if (nodes.nodeType[index] !== 1)
      continue
    const pairs = nodes.attributes[index] ?? []
    const row = {}
    for (let i = 0; i < pairs.length; i += 2) {
      const key = dom.strings[pairs[i]]
      if (!allowed.includes(key) && !key.startsWith('aria-'))
        continue
      row[key] = dom.strings[pairs[i + 1]]
    }
    attrs[nodes.backendNodeId[index]] = { tag: dom.strings[nodes.nodeName[index]].toLowerCase(), attrs: row }
  }
  return attrs
}

async function capture(page, cdp, transport, id) {
  const html = await transport.evaluate(async (url) => {
    const response = await fetch(url)
    if (!response.ok)
      throw new Error(`Snapshot HTTP ${response.status}`)
    return response.text()
  }, `${origin}/page/${id}`)
  const sanitized = await page.evaluate((source) => {
    const parsed = new DOMParser().parseFromString(source, 'text/html')
    for (const node of parsed.querySelectorAll('script,meta[http-equiv],base,iframe,frame,object,embed,link[rel~=dns-prefetch],link[rel~=preconnect]')) node.remove()
    const policy = parsed.createElement('meta')
    policy.httpEquiv = 'Content-Security-Policy'
    policy.content = 'default-src \'none\'; style-src \'unsafe-inline\'; img-src data:; base-uri \'none\'; form-action \'none\''
    parsed.head.prepend(policy)
    return (parsed.doctype ? '<!doctype html>' : '') + parsed.documentElement.outerHTML
  }, html)
  await page.setContent(sanitized, { waitUntil: 'domcontentloaded', timeout: 13000 })
  if (page.url() !== 'about:blank')
    throw new Error('Render tab navigated')
  const evidence = await page.evaluate(inventory, marker)
  const ax = await cdp.send('Accessibility.getFullAXTree')
  const version = await cdp.send('Browser.getVersion')
  const dom = await cdp.send('DOMSnapshot.captureSnapshot', { computedStyles: [] })
  await page.evaluate(`${axeSource}\n;void 0`)
  const axe = await page.evaluate(audit, marker)
  const status = await transport.evaluate(async (args) => {
    const response = await fetch(args.url, { method: 'POST', body: JSON.stringify(args.payload) })
    return response.status
  }, { url: `${origin}/result/${id}`, payload: { offline: true, chromium: version.product, evidence, nodes: ax.nodes, attrs: attributes(dom), axe } })
  if (status !== 204)
    throw new Error(`Result HTTP ${status}`)
}

async function lane() {
  let transport
  try {
    transport = await browser.newPage()
    await transport.goto(`${origin}/probe`)
    while (next < pageIds.length) {
      const id = pageIds[next++]
      let page
      try {
        page = await browser.newPage()
        await page.setViewportSize({ width: 1365, height: 900 })
        const cdp = await page.context().newCDPSession(page)
        await cdp.send('Network.enable')
        await cdp.send('Network.emulateNetworkConditions', { offline: true, latency: 0, downloadThroughput: 0, uploadThroughput: 0 })
        const blocked = await page.evaluate(async url => fetch(url, { mode: 'no-cors' }).then(() => false, () => true), `${origin}/probe`)
        if (!blocked)
          throw new Error('Render tab reached the transport')
        await capture(page, cdp, transport, id)
        results.push({ id, ok: true })
      }
      catch (error) { results.push({ id, error: String(error) }) }
      finally {
        if (page)
          await page.close()
      }
    }
  }
  finally {
    if (transport)
      await transport.close()
  }
}

const workers = []
for (let index = 0; index < laneCount; index++) workers.push(lane())
await Promise.allSettled(workers).then((lanes) => {
  const failure = lanes.find(lane => lane.status === 'rejected')
  for (const id of pageIds) {
    if (!results.some(row => row.id === id))
      results.push({ id, error: String(failure?.reason ?? 'Missing capture') })
  }
})
console.log(JSON.stringify(results))
