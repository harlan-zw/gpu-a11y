import { describe, expect, it } from 'vitest'
import { auditPageLang, detectProseLanguage, normalizePrimaryLang } from '../src/checks/page-lang.ts'
import { extractFromAxTreeNodes } from '../src/chrome.ts'
import { serializeAccNameForDeep } from '../src/deep.ts'
import { extractV8RuleFeatures, extractV9RuleFeatures, extractV10RuleFeatures, tokenizeUrlV8 } from '../src/features-v4.ts'
import { extractAllFromHtml } from '../src/html.ts'
import { auditAccName, auditAriaLabel, auditAriaLive, auditHtml, auditPageTitle, auditRules, loadDefaultModelSync } from '../src/index.ts'

describe('v8 WCAG 3.1.1 page-lang mismatch check', () => {
  const EN_PROSE = 'Welcome to our documentation portal. This guide explains how to configure your project, manage your account settings, and deploy your application with confidence across multiple environments.'
  const FR_PROSE = 'Bienvenue sur notre portail de documentation. Ce guide explique comment configurer votre projet, gérer les paramètres de votre compte et déployer votre application avec confiance dans tous les environnements.'
  const ES_PROSE = 'Bienvenido a nuestro portal de documentación. Esta guía explica cómo configurar su proyecto, administrar la configuración de su cuenta y desplegar su aplicación con confianza para todos los usuarios.'
  const DE_PROSE = 'Willkommen auf unserem Dokumentationsportal. Diese Anleitung erklärt, wie Sie Ihr Projekt konfigurieren, Ihre Kontoeinstellungen verwalten und Ihre Anwendung für alle Benutzer bereitstellen können.'
  const JA_PROSE = 'ドキュメントポータルへようこそ。このガイドでは、プロジェクトの設定方法、アカウント設定の管理方法、および複数の環境にわたってアプリケーションを安全にデプロイする手順を詳しく説明します。'
  const AR_PROSE = 'مرحبًا بكم في بوابة التوثيق الخاصة بنا. يشرح هذا الدليل كيفية إعداد مشروعك وإدارة إعدادات حسابك ونشر تطبيقك بثقة عبر بيئات متعددة بسهولة وأمان.'

  it('normalizes BCP-47 language subtags', () => {
    expect(normalizePrimaryLang('en-US')).toBe('en')
    expect(normalizePrimaryLang('zh_Hans_CN')).toBe('zh')
    expect(normalizePrimaryLang(undefined)).toBe('')
  })

  it('detects Latin and non-Latin languages accurately', () => {
    expect(detectProseLanguage(EN_PROSE)?.lang).toBe('en')
    expect(detectProseLanguage(FR_PROSE)?.lang).toBe('fr')
    expect(detectProseLanguage(ES_PROSE)?.lang).toBe('es')
    expect(detectProseLanguage(DE_PROSE)?.lang).toBe('de')
    expect(detectProseLanguage(JA_PROSE)?.lang).toBe('ja')
    expect(detectProseLanguage(AR_PROSE)?.lang).toBe('ar')
  })

  it('passes matching language or short snippets without false positives', () => {
    expect(auditPageLang('en-US', EN_PROSE)._tag).toBe('Pass')
    expect(auditPageLang('fr-FR', FR_PROSE)._tag).toBe('Pass')
    expect(auditPageLang('ja', JA_PROSE)._tag).toBe('Pass')
    expect(auditPageLang('en', 'Bienvenue')._tag).toBe('Pass')
    expect(auditPageLang(undefined, FR_PROSE)._tag).toBe('Pass')
  })

  it('flags clear <html lang> vs body prose mismatches in auditHtml', () => {
    const html = `<!doctype html><html lang="en"><head><title>Guide utilisateur</title></head><body><main><p>${FR_PROSE}</p></main></body></html>`
    const report = auditHtml(html, { mode: 'rules' })
    const langFinding = report.findings.find(f => f.outcome._tag === 'Flag' && f.outcome.ruleId === 'gpu-a11y/page-lang-mismatch')
    expect(langFinding).toBeDefined()
    expect(langFinding?.outcome.status).toBe('fail')

    const matchingHtml = `<!doctype html><html lang="fr"><head><title>Guide utilisateur</title></head><body><main><p>${FR_PROSE}</p></main></body></html>`
    const cleanReport = auditHtml(matchingHtml, { mode: 'rules' })
    expect(cleanReport.findings.some(f => f.outcome._tag === 'Flag' && f.outcome.ruleId === 'gpu-a11y/page-lang-mismatch')).toBe(false)
  })
})

describe('v8 WCAG 3.3.1/3.3.3 [aria-invalid="true"] inline form error extraction', () => {
  it('extracts adjacent inline error text for aria-invalid inputs without aria-describedby', () => {
    const html = `
      <form>
        <label for="email">Work email</label>
        <input id="email" type="email" aria-invalid="true">
        <span class="field-error">Invalid input</span>
      </form>
    `
    const batch = extractAllFromHtml(html)
    expect(batch.ariaDescriptions).toHaveLength(1)
    expect(batch.ariaDescriptions[0]).toMatchObject({
      fieldLabel: 'Work email',
      description: 'Invalid input',
    })
  })

  it('extracts adjacent alert error for invalid AXTree inputs in Chrome CDP', () => {
    const batch = extractFromAxTreeNodes([
      { nodeId: '1', role: { value: 'RootWebArea' }, name: { value: 'Checkout' }, childIds: ['2'] },
      { nodeId: '2', role: { value: 'generic' }, childIds: ['3', '4'] },
      {
        nodeId: '3',
        parentId: '2',
        role: { value: 'textbox' },
        name: { value: 'Card number' },
        properties: [{ name: 'invalid', value: { value: 'true' } }],
      },
      {
        nodeId: '4',
        parentId: '2',
        role: { value: 'alert' },
        name: { value: 'Error' },
      },
    ])
    expect(batch.ariaDescriptions).toHaveLength(1)
    expect(batch.ariaDescriptions[0]).toMatchObject({
      fieldLabel: 'Card number',
      description: 'Error',
    })
  })
})

describe('v8 safe <a> href-slug vs link-text contradiction rule', () => {
  it('flags unambiguous legal/auth and social host contradictions', () => {
    const res1 = auditRules({ role: 'link', accName: 'Terms of Service', context: { urlHint: '/privacy-policy' } })
    expect(res1._tag).toBe('Flag')
    if (res1._tag === 'Flag')
      expect(res1.ruleId).toBe('gpu-a11y/link-href-contradiction')

    const res2 = auditRules({ role: 'link', accName: 'LinkedIn', context: { urlHint: 'https://twitter.com/acme' } })
    expect(res2._tag).toBe('Flag')
    if (res2._tag === 'Flag')
      expect(res2.ruleId).toBe('gpu-a11y/link-href-contradiction')

    const res3 = auditRules({ role: 'link', accName: 'Sign in', context: { urlHint: 'https://example.com/pricing' } })
    expect(res3._tag).toBe('Flag')
  })

  it('passes matching destinations, opaque IDs, share intents, and social legal subpages', () => {
    expect(auditRules({ role: 'link', accName: 'Privacy Policy', context: { urlHint: '/privacy-policy' } })._tag).toBe('Pass')
    expect(auditRules({ role: 'link', accName: 'Privacy Policy', context: { urlHint: 'https://github.com/acme/repo/blob/main/privacy' } })._tag).toBe('Pass')
    expect(auditRules({ role: 'link', accName: 'Share on LinkedIn', context: { urlHint: 'https://twitter.com/intent/tweet?url=https://linkedin.com' } })._tag).toBe('Pass')
    expect(auditRules({ role: 'link', accName: 'Terms of Service', context: { urlHint: '/doc/84a9f0c2' } })._tag).toBe('Pass')
  })
})

describe('v8 deep serializer & v8-lite feature helpers', () => {
  it('omits [URL] on button elements in serializeAccNameForDeep', () => {
    const btnPrompt = serializeAccNameForDeep({
      role: 'button',
      accName: 'Close',
      context: { urlHint: 'https://example.com/modal', interactive: true },
    })
    expect(btnPrompt).not.toContain('[URL]')

    const linkPrompt = serializeAccNameForDeep({
      role: 'link',
      accName: 'Pricing',
      context: { urlHint: '/pricing', interactive: true },
    })
    expect(linkPrompt).toContain('[URL] /pricing')
  })

  it('extracts 32 v8 rule features and clean URL tokens', () => {
    expect(tokenizeUrlV8('https://cdn.example.com/assets/hero-pricing-2026.png')).toEqual(['example', 'hero', 'pricing', '2026'])
    const rf = extractV8RuleFeatures({
      role: 'input',
      primaryText: 'Billing ZIP code',
      context: { fieldsetLegend: 'Billing address', tableHeaders: 'Column A', urlHint: 'zip' },
    })
    expect(rf.length).toBe(32)
    expect(rf[28]).toBe(1) // hasLegend
    expect(rf[29]).toBeCloseTo(1 / 3, 5) // legendOverlap ("billing" in 3 primary tokens)
    expect(rf[30]).toBe(1) // hasTableHeaders
    expect(rf[31]).toBe(0) // isImgWithUrl
  })
})

describe('v8.1 real-web precision & duplicate-input fixes', () => {
  it('handles numeric counter badges, ampersands, and parenthesized visible labels in WCAG 2.5.3', () => {
    expect(auditRules({ role: 'button', accName: 'Open notifications inbox', context: { visibleLabel: '4' } })._tag).toBe('Pass')
    expect(auditRules({ role: 'link', accName: 'Shopping Cart', context: { visibleLabel: '35' } })._tag).toBe('Pass')
    expect(auditRules({ role: 'button', accName: '2962 Likes. Like', context: { visibleLabel: '2,962' } })._tag).toBe('Pass')
    expect(auditRules({ role: 'link', accName: 'Billing and Invoicing', context: { visibleLabel: 'Billing & Invoicing' } })._tag).toBe('Pass')
    expect(auditRules({ role: 'button', accName: 'full details of Registered Nurse (RN) - Part Time', context: { visibleLabel: 'Registered Nurse (RN) - Part Time' } })._tag).toBe('Pass')
    // 4-digit year spelled out still fails WCAG 2.5.3 (W3C ACT 2ee8b8:fail:14)
    expect(auditRules({ role: 'button', accName: 'two zero two three', context: { visibleLabel: '2023' } })._tag).toBe('Flag')
  })

  it('skips long nav-bar brand coincidences and keyboard-help menu buttons', () => {
    const longNav = 'Skip to content Categories Search for anything Business Try Udemy Business Teach on Udemy Learn more My learning Cart Notifications Account Settings Help Center Browse courses across development, business, design, and marketing.'
    expect(auditRules({ role: 'img', accName: 'Udemy', context: { adjacentVisibleTextNoSelf: longNav } })._tag).toBe('Pass')
    expect(auditRules({ role: 'button', accName: 'Earn a Degree menu. Goals section. Press the right arrow key to expand submenu' })._tag).toBe('Pass')
  })

  it('flags repeated short <input> labels without fieldset legend but passes grouped inputs', () => {
    const badForm = `
      <form>
        <label for="ship-name">Name:</label><input id="ship-name" name="ship_name" type="text">
        <label for="bill-name">Name:</label><input id="bill-name" name="bill_name" type="text">
      </form>
    `
    const badRep = auditHtml(badForm, { mode: 'rules' })
    expect(badRep.findings.some(f => f.outcome._tag === 'Flag' && f.outcome.ruleId === 'gpu-a11y/duplicate-input-label')).toBe(true)

    const goodForm = `
      <form>
        <fieldset><legend>Shipping</legend><label for="ship-name">Name:</label><input id="ship-name" name="ship_name" type="text"></fieldset>
        <fieldset><legend>Billing</legend><label for="bill-name">Name:</label><input id="bill-name" name="bill_name" type="text"></fieldset>
      </form>
    `
    const goodRep = auditHtml(goodForm, { mode: 'rules' })
    expect(goodRep.findings.some(f => f.outcome._tag === 'Flag' && f.outcome.ruleId === 'gpu-a11y/duplicate-input-label')).toBe(false)
  })
})

describe('v8.2 live-site Chrome CDP and rule precision fixes', () => {
  it('allows JS framework brand names in page titles while flagging raw filenames', () => {
    expect(auditPageTitle('Vue.js - The Progressive JavaScript Framework | Vue.js')._tag).toBe('Pass')
    expect(auditPageTitle('Next.js by Vercel - The React Framework')._tag).toBe('Pass')
    expect(auditPageTitle('index.html')._tag).toBe('Flag')
    expect(auditPageTitle('bundle.js')._tag).toBe('Flag')
  })

  it('handles X social links, keyboard shortcut hints, compact badges, doubled hover spans, and user handles', () => {
    expect(auditRules({ role: 'link', accName: 'GitHub on X', context: { urlHint: 'https://x.com/github' } })._tag).toBe('Pass')
    expect(auditRules({ role: 'button', accName: 'Search', context: { visibleLabel: 'Search Ctrl K' } })._tag).toBe('Pass')
    expect(auditRules({ role: 'link', accName: 'Nuxt on GitHub', context: { visibleLabel: '61.1K' } })._tag).toBe('Pass')
    expect(auditRules({ role: 'link', accName: 'Sign in', context: { visibleLabel: 'Sign in Sign in' } })._tag).toBe('Pass')
    expect(auditRules({ role: 'link', accName: 'dr_red_dog', context: { urlHint: 'user?id=dr_red_dog' } })._tag).toBe('Pass')
    expect(auditAriaLabel({ role: 'input', ariaLabel: 'Search the Wayback Machine', placeholderOrHeading: 'Enter URL or keywords' })._tag).toBe('Pass')
  })

  it('canonicalizes relative vs absolute hrefs, skips HTML title tooltips, and uses StaticText for visibleLabel in Chrome CDP', () => {
    const domAttrs = new Map([
      [10, { tag: 'a', href: '/pricing', selector: 'a.nav' }],
      [11, { tag: 'a', href: 'https://example.com/pricing', selector: 'a.footer' }],
      [12, { tag: 'a', href: '/wiki/Usability', hasAriaDescAttr: false, selector: 'a.wiki' }],
      [13, { tag: 'input', hasAriaDescAttr: true, selector: 'input#email' }],
    ])
    const batch = extractFromAxTreeNodes([
      { nodeId: '1', role: { value: 'RootWebArea' }, name: { value: 'Home' }, childIds: ['2', '3', '4', '5', '6'] },
      { nodeId: '2', parentId: '1', role: { value: 'link' }, name: { value: 'Pricing' }, backendDOMNodeId: 10 },
      { nodeId: '3', parentId: '1', role: { value: 'link' }, name: { value: 'Pricing' }, backendDOMNodeId: 11 },
      {
        nodeId: '4',
        parentId: '1',
        role: { value: 'link' },
        name: { value: 'usability' },
        description: { value: 'Usability' },
        backendDOMNodeId: 12,
      },
      {
        nodeId: '5',
        parentId: '1',
        role: { value: 'textbox' },
        name: { value: 'Email' },
        description: { value: 'Invalid input' },
        backendDOMNodeId: 13,
      },
      {
        nodeId: '6',
        parentId: '1',
        role: { value: 'link' },
        name: {
          value: 'Stripe homepage',
          sources: [
            { attribute: 'aria-label', value: { value: 'Stripe homepage' } },
            { type: 'contents', value: { value: 'Stripe logo' } },
          ],
        },
        childIds: ['7'],
      },
      { nodeId: '7', parentId: '6', role: { value: 'image' }, name: { value: 'Stripe logo' } },
    ], domAttrs, 'https://example.com/docs')

    // Relative /pricing and absolute https://example.com/pricing collapse to duplicateCount=1.
    const pricingLinks = batch.accNames.filter(a => a.accName === 'Pricing')
    expect(pricingLinks).toHaveLength(2)
    expect(pricingLinks.every(a => a.context.duplicateCount === 1)).toBe(true)

    // HTML title tooltip on <a> without aria-describedby is skipped; input with aria-describedby is kept.
    expect(batch.ariaDescriptions).toHaveLength(1)
    expect(batch.ariaDescriptions[0].fieldLabel).toBe('Email')

    // Link containing only <svg>/<img alt="Stripe logo"> has no visible text label -> visibleLabel is undefined.
    const stripeLink = batch.accNames.find(a => a.accName === 'Stripe homepage')
    expect(stripeLink?.context.visibleLabel).toBeUndefined()
  })

  it('handles M2 real-web precision and recall fixes across rules, aria-label, and aria-live', () => {
    // Card headline prefix and trailing count badges pass WCAG 2.5.3 Label in Name.
    expect(auditRules({ role: 'link', accName: 'Blade Runner 2099 Review', context: { visibleLabel: 'Blade Runner 2099 Review 4h ago - Review' } })._tag).toBe('Pass')
    expect(auditRules({ role: 'button', accName: '0 items in MY CART', context: { visibleLabel: 'MY CART 0' } })._tag).toBe('Pass')

    // Short brand logos next to long case-study copy are not redundant captions.
    expect(auditRules({ role: 'img', accName: 'Figma', context: { adjacentVisibleTextNoSelf: 'Figma streamlines development and strengthens security across engineering teams.' } })._tag).toBe('Pass')
    expect(auditRules({ role: 'img', accName: 'Evan You', context: { adjacentVisibleTextNoSelf: 'Evan You' } })._tag).toBe('Flag')

    // Leaked HTML tags, broken template slots, uppercase snake_case, and boilerplate image prefixes fail.
    expect(auditRules({ role: 'img', accName: '<em>Hexed</em>' })._tag).toBe('Flag')
    expect(auditRules({ role: 'img', accName: 'Infinity Pool, MOVIE on , , Horror' })._tag).toBe('Flag')
    expect(auditRules({ role: 'img', accName: 'partnerName logo' })._tag).toBe('Flag')
    expect(auditRules({ role: 'input', accName: 'Logon_LogoutURLOriginal_Reg_href_InputField' })._tag).toBe('Flag')
    expect(auditRules({ role: 'img', accName: 'Image for \'Skeletons\'' })._tag).toBe('Flag')
    expect(auditRules({ role: 'img', accName: 'This contains an image of: 6 Best Exercises' })._tag).toBe('Flag')
    expect(auditRules({ role: 'link', accName: 'image unavailable Breaking news story' })._tag).toBe('Flag')

    // Leaked URLs/code IDs in aria-label and symbol-prefixed context-free aria-live fail.
    expect(auditAriaLabel({ role: 'link', ariaLabel: 'Privacy Policy http://example.com/privacy.html' })._tag).toBe('Flag')
    expect(auditAriaLabel({ role: 'link', ariaLabel: 'Link to ui_helpCenter' })._tag).toBe('Flag')
    expect(auditAriaLive({ text: '× Error', politeness: 'assertive', role: 'alert' })._tag).toBe('Flag')
    expect(auditAriaLive({ text: 'reload', politeness: 'polite', role: 'status' })._tag).toBe('Flag')
  })

  it('parses malformed unclosed HTML tags in linear time without backtracking hangs', () => {
    const malformed = `<div ${'data-attr="val" '.repeat(80)} data-unclosed="abc <a href="/ok">Pricing</a>`
    const t0 = performance.now()
    const batch = extractAllFromHtml(malformed)
    expect(performance.now() - t0).toBeLessThan(100)
    expect(batch).toBeDefined()
  })
})

describe('v9 7-class accname model and 40-dim arbiter features', () => {
  it('extracts 40 v9 rule features with entity decoding, comma-badge exemptions, and uppercase snake_case detection', () => {
    const codeRf = extractV9RuleFeatures({
      role: 'heading',
      primaryText: 'TPL_SIDE_BAR',
    })
    expect(codeRf.length).toBe(40)
    expect(codeRf[32]).toBe(1) // softCodeId matches UPPER_SNAKE

    const badgeRf = extractV9RuleFeatures({
      role: 'button',
      primaryText: '2338 Likes. Like',
      context: { visibleLabel: '2,338' },
    })
    expect(badgeRf[33]).toBe(0) // comma-formatted numeric badge is not a label-in-name mismatch

    const entityRf = extractV9RuleFeatures({
      role: 'button',
      primaryText: 'Submit',
      context: { visibleLabel: '&gt;&gt; ** Submit ** &lt;&lt;' },
    })
    expect(entityRf[33]).toBe(0) // HTML entities decoded cleanly
  })

  it('predicts filename-or-code and ambiguous-in-context standalone in model-only mode without deterministic rules', () => {
    const loaded = loadDefaultModelSync()
    expect(loaded._tag).toBe('Ok')
    if (loaded._tag !== 'Ok')
      return
    expect(loaded.value.meta.format).toBe('m2v-colbert-film-int8-v10')
    expect(loaded.value.meta.heads.accname.classes).toContain('filename-or-code')
    expect(loaded.value.meta.heads.accname.classes).toContain('ambiguous-in-context')

    const fileRes = auditAccName({ role: 'img', accName: 'IMG_4821.jpg' }, { mode: 'model' })
    expect(fileRes._tag).toBe('Flag')
    if (fileRes._tag === 'Flag') {
      expect(fileRes.source).toBe('model')
      expect(fileRes.defect).toBe('filename-or-code')
    }

    const ambRes = auditAccName({ role: 'link', accName: 'Read more', context: { urlHint: '/blog/post-1', interactive: true, duplicateCount: 4 } }, { mode: 'model' })
    expect(ambRes._tag).toBe('Flag')
    if (ambRes._tag === 'Flag') {
      expect(ambRes.source).toBe('model')
      expect(ambRes.defect).toBe('ambiguous-in-context')
    }

    const linRes = auditAccName({ role: 'button', accName: 'Close dialog', context: { visibleLabel: 'Submit', interactive: true } }, { mode: 'model' })
    expect(linRes._tag).toBe('Flag')
    if (linRes._tag === 'Flag') {
      expect(linRes.source).toBe('model')
      expect(linRes.defect).toBe('ambiguous-in-context')
    }

    const cleanRes = auditAccName({ role: 'link', accName: 'Pricing', context: { urlHint: '/pricing', interactive: true } }, { mode: 'model' })
    expect(cleanRes._tag).toBe('Pass')
  })

  it('handles developer-docs precision patterns without losing UI code-id or template-leak recall', () => {
    // JS/Vue composable and hook API names pass on links/buttons/headings, while UI leaks & img code-ids still fail.
    expect(auditRules({ role: 'link', accName: 'useHead', context: { urlHint: '/docs/use-head' } })._tag).toBe('Pass')
    expect(auditRules({ role: 'link', accName: 'defineHeadPlugin', context: { urlHint: '/docs/plugins' } })._tag).toBe('Pass')
    expect(auditRules({ role: 'button', accName: 'onLoaded' })._tag).toBe('Pass')
    expect(auditRules({ role: 'button', accName: 'closeModalBtn' })._tag).toBe('Flag')
    expect(auditRules({ role: 'img', accName: 'useHead' })._tag).toBe('Flag')

    // Prose HTML tag mentions on links/headings pass, while wrapped markup still fails.
    expect(auditRules({ role: 'link', accName: '1. <img> Tags: The Early Days' })._tag).toBe('Pass')
    expect(auditRules({ role: 'link', accName: '<em>Hexed</em>' })._tag).toBe('Flag')

    // <kbd> and .sr-only children are excluded from static visibleLabel in HTML extraction.
    const batch = extractAllFromHtml(`
      <button aria-label="Search...">Search... <kbd>⌘</kbd><kbd>Ctrl</kbd><kbd>k</kbd></button>
      <a href="/md" aria-label="View as Markdown"><span class="sr-only">Markdown</span> View as Markdown</a>
    `)
    expect(batch.accNames[0].context.visibleLabel).toBe('Search...')
    expect(batch.accNames[1].context.visibleLabel).toBe('View as Markdown')
    expect(auditRules(batch.accNames[0])._tag).toBe('Pass')
    expect(auditRules(batch.accNames[1])._tag).toBe('Pass')

    // Trailing slash shortcut key passes WCAG 2.5.3.
    expect(auditRules({ role: 'button', accName: 'Search documentation', context: { visibleLabel: 'Search documentation /' } })._tag).toBe('Pass')

    // Single-sentence lightbox action labels pass verbose-button, while multi-sentence card buttons still fail.
    expect(auditRules({ role: 'button', accName: 'Enlarge image: Worktree diagram showing four agents, shared package files and private task state' })._tag).toBe('Pass')
    expect(auditRules({ role: 'button', accName: '/brag Latent Spaces Prompt: /brag: make a short launch video for this project. Save the final video file locally.' })._tag).toBe('Flag')

    // Descriptive screenshot aria-label mentioning an example URL passes, while short leaked URLs still fail.
    expect(auditAriaLabel({ role: 'link', ariaLabel: 'Open full-size screenshot: Add custom connector dialog with the name gscdump and the URL https://gscdump.com/mcp' })._tag).toBe('Pass')
    expect(auditAriaLabel({ role: 'link', ariaLabel: 'Privacy Policy http://example.com/privacy.html' })._tag).toBe('Flag')
  })

  it('aligns v10 rule features with rules.ts exemptions and passes common real-web aria-labels', () => {
    // Prose PDF mention on a link does not set filename feature; whole-link filename does.
    const prosePdf = extractV10RuleFeatures({ role: 'link', primaryText: 'Download annual report.pdf', context: { urlHint: '/report.pdf' } })
    expect(prosePdf[13]).toBe(0)
    expect(prosePdf[37]).toBe(0)
    const barePdf = extractV10RuleFeatures({ role: 'link', primaryText: 'report_2026.pdf', context: { urlHint: '/report_2026.pdf' } })
    expect(barePdf[13]).toBe(1)
    expect(barePdf[37]).toBe(1)

    // Docs API symbols are exempted from code-id feature; UI suffixes still trigger it.
    const docsApi = extractV10RuleFeatures({ role: 'link', primaryText: 'useSuspenseQuery', context: { urlHint: '/docs/api' } })
    expect(docsApi[14]).toBe(0)
    expect(docsApi[32]).toBe(0)
    const uiCode = extractV10RuleFeatures({ role: 'button', primaryText: 'closeModalBtn' })
    expect(uiCode[14]).toBe(1)
    expect(uiCode[32]).toBe(1)

    // Standard chrome buttons are exempted from softDuplicateInteractive; nav "Top Menu" is not a role echo.
    const dupClose = extractV10RuleFeatures({ role: 'button', primaryText: 'Close', context: { duplicateCount: 6 } })
    expect(dupClose[35]).toBe(0)
    const navMenu = extractV10RuleFeatures({ role: 'nav', primaryText: 'Top Menu' })
    expect(navMenu[27]).toBe(0)

    // Common real-web aria-labels pass without role-substring or landmark false positives.
    expect(auditAriaLabel({ role: 'a', ariaLabel: 'LinkedIn' })._tag).toBe('Pass')
    expect(auditAriaLabel({ role: 'button', ariaLabel: 'Submit' })._tag).toBe('Pass')
    expect(auditAriaLabel({ role: 'dialog', ariaLabel: 'Sidebar Menu' })._tag).toBe('Pass')
    expect(auditAriaLabel({ role: 'nav', ariaLabel: 'Primary menu' })._tag).toBe('Pass')
  })
})
