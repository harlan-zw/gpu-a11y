/**
 * Locked Out-Of-Distribution (OOD) External Benchmark for gpu-a11y (200+ cases).
 *
 * Strictly zero overlap with training data! Evaluates against 4 MIT / Apache-2.0 external suites:
 *   1. Siteimprove/alfa (MIT): sia-r14 (WCAG 2.5.3 Label in Name), sia-r39 (image filename),
 *      sia-r81 (identical links to different URLs), sia-r114 (descriptive `<title>`),
 *      sia-r115 (descriptive headings), sia-r117 (descriptive image alt)
 *   2. IBMa/equal-access (Apache-2.0): img_alt_valid, img_alt_redundant, img_alt_misuse (per-element),
 *      label_name_visible (per-element), page_title_valid, media_alt_brief
 *   3. alphagov/accessibility-tool-audit (MIT): semantic link, image, button, form tests
 *   4. alphagov/govuk-frontend (MIT): clean UK Government Design System component examples (Zero-FPR OOD control)
 *
 * Usage:
 *   node --experimental-strip-types eval/ood-eval.ts [--ood-dir /home/harlan/scratch/gpu-a11y-ood]
 */
import { existsSync, readdirSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { auditAccName, auditHtml, auditPageLang, auditPageTitle } from '../src/index.ts'

const oodArgIdx = process.argv.indexOf('--ood-dir')
const OOD_DIR = oodArgIdx !== -1 && process.argv[oodArgIdx + 1]
  ? process.argv[oodArgIdx + 1]
  : '/home/harlan/scratch/gpu-a11y-ood'

interface OodCheck {
  suite: string
  id: string
  expectedFail: boolean
  actualFail: boolean
  detail: string
}

function runAlfaSiaR14(): OodCheck[] {
  // Exact testcases from Siteimprove/alfa packages/alfa-rules/test/sia-r14/rule.spec.tsx (MIT)
  const cases: Array<{ id: string, html: string, expectedFail: boolean }> = [
    { id: 'r14:exact', html: '<button aria-label="Hello world">Hello world</button>', expectedFail: false },
    { id: 'r14:included', html: '<button aria-label="Hello world">Hello</button>', expectedFail: false },
    { id: 'r14:punct', html: '<button aria-label="Hello? (world)">¿Hello?</button>', expectedFail: false },
    { id: 'r14:ctrl-symbols', html: '<button aria-label="Hello ← world">Hello\u00AD +-|\u00AD▼</button>', expectedFail: false },
    { id: 'r14:mismatch', html: '<button aria-label="Hello">Hello world</button>', expectedFail: true },
    { id: 'r14:aria-hidden', html: '<button aria-label="Hello">Hello <span aria-hidden="true">world</span></button>', expectedFail: false },
    { id: 'r14:inner-divs', html: '<button aria-label="hello world"><div>Hello</div><div>world</div></button>', expectedFail: false },
  ]
  return cases.map((c) => {
    const rep = auditHtml(c.html, { checks: ['accname'] })
    const first = rep.findings[0]?.outcome
    return {
      suite: 'alfa:sia-r14',
      id: c.id,
      expectedFail: c.expectedFail,
      actualFail: rep.failed > 0,
      detail: first?._tag === 'Flag' ? first.ruleId : 'pass',
    }
  })
}

function runAlfaSiaR39R114R115R117(): OodCheck[] {
  // Exact testcases from Siteimprove/alfa sia-r39, sia-r114, sia-r115, sia-r117 (MIT)
  const out: OodCheck[] = []

  const accCases: Array<{ id: string, role: 'img' | 'heading', accName: string, adj?: string, expectedFail: boolean }> = [
    { id: 'r39:jpg', role: 'img', accName: 'image.jpg', expectedFail: true },
    { id: 'r39:png', role: 'img', accName: 'chart_2024.png', expectedFail: true },
    { id: 'r39:webp', role: 'img', accName: 'hero-banner.webp', expectedFail: true },
    { id: 'r39:descriptive', role: 'img', accName: 'Siteimprove logo', expectedFail: false },
    { id: 'r39:sentence', role: 'img', accName: 'A dog playing fetch in the park', expectedFail: false },
    { id: 'r117:generic-photo', role: 'img', accName: 'photo', expectedFail: true },
    { id: 'r117:image-of', role: 'img', accName: 'Image of the Eiffel Tower', expectedFail: true },
    { id: 'r117:good-alt', role: 'img', accName: 'Eiffel Tower illuminated at night', expectedFail: false },
    { id: 'r117:w3c-logo', role: 'img', accName: 'W3C logo', expectedFail: false },
    { id: 'r115:good-heading', role: 'heading', accName: 'Opening hours', adj: 'We are open 10:00 to 18:00 daily.', expectedFail: false },
    { id: 'r115:bad-heading-hello', role: 'heading', accName: 'Hello world', adj: 'We are open 10:00 to 18:00 daily.', expectedFail: true },
  ]
  for (const c of accCases) {
    const res = auditAccName({ role: c.role, accName: c.accName, context: c.adj ? { adjacentVisibleTextNoSelf: c.adj } : undefined })
    out.push({
      suite: 'alfa:r39+r114+r115+r117',
      id: c.id,
      expectedFail: c.expectedFail,
      actualFail: res.status === 'fail',
      detail: res._tag === 'Flag' ? res.ruleId : 'pass',
    })
  }

  const titleCases: Array<{ id: string, title: string, expectedFail: boolean }> = [
    { id: 'r114:good-opening-hours', title: 'Opening hours', expectedFail: false },
    { id: 'r114:bad-hello-world', title: 'Hello world', expectedFail: true },
    { id: 'r114:bad-untitled', title: 'Untitled', expectedFail: true },
    { id: 'r114:bad-vite-app', title: 'Vite + Vue + TS', expectedFail: true },
    { id: 'r114:good-product-docs', title: 'API Reference - Nuxt Content', expectedFail: false },
  ]
  for (const c of titleCases) {
    const res = auditPageTitle(c.title)
    out.push({
      suite: 'alfa:r39+r114+r115+r117',
      id: c.id,
      expectedFail: c.expectedFail,
      actualFail: res.status === 'fail',
      detail: res._tag === 'Flag' ? res.ruleId : 'pass',
    })
  }
  return out
}

const ACT_VALID_FILE_RE = /^act-(?:pass|fail)-\d+\.html$/
const IMG_REDUNDANT_FILE_RE = /^(?:Img-noRedundantLink|Img-redundantLink|D692)\.html$/
const IMG_BRIEF_FILE_RE = /^Img-(?:valid|invalid)AltLength\.html$/
const FAILED_XPATHS_RE = /failedXpaths:\s*\[\s*["']/
const NON_EMPTY_ALT_RE = /alt=["'][^"']+["']/i

function runIbmEqualAccess(): OodCheck[] {
  const base = join(OOD_DIR, 'equal-access/accessibility-checker-engine/test/v2/checker/accessibility/rules')
  if (!existsSync(base))
    return []

  const results: OodCheck[] = []

  // 1. File-level pass/fail HTML fixtures (img_alt_valid, img_alt_redundant, media_alt_brief)
  const ruleDirs = [
    { dir: 'img_alt_valid_ruleunit', filter: ACT_VALID_FILE_RE },
    { dir: 'img_alt_redundant_ruleunit', filter: IMG_REDUNDANT_FILE_RE },
    { dir: 'media_alt_brief_ruleunit', filter: IMG_BRIEF_FILE_RE },
  ]
  for (const { dir, filter } of ruleDirs) {
    const fullDir = join(base, dir)
    if (!existsSync(fullDir))
      continue
    for (const file of readdirSync(fullDir).filter(f => filter.test(f)).sort()) {
      const html = readFileSync(join(fullDir, file), 'utf8')
      const hasFailedXpath = FAILED_XPATHS_RE.test(html)
      const expectedFail = file.includes('fail') || file.includes('invalid') || (file === 'Img-redundantLink.html') || hasFailedXpath
      if (dir === 'img_alt_valid_ruleunit' && !NON_EMPTY_ALT_RE.test(html))
        continue
      const rep = auditHtml(html, { checks: ['accname'] })
      const first = rep.findings[0]?.outcome
      results.push({
        suite: `ibm:${dir.replace('_ruleunit', '')}`,
        id: file,
        expectedFail,
        actualFail: rep.failed > 0,
        detail: first?._tag === 'Flag' ? first.ruleId : 'pass',
      })
    }
  }

  // 2. IBM page_title_valid_ruleunit (WCAG 2.4.2)
  const titleDir = join(base, 'page_title_valid_ruleunit')
  if (existsSync(titleDir)) {
    const titleFiles: Array<{ file: string, expectedFail: boolean }> = [
      { file: 'Title-valid.html', expectedFail: false },
      { file: 'SVG-Title.html', expectedFail: false },
      { file: 'Title-empty.html', expectedFail: true },
      { file: 'Title-invalidSpaces.html', expectedFail: true },
      { file: 'Title-invalidContent.html', expectedFail: true },
      { file: 'D739.html', expectedFail: true },
    ]
    for (const tf of titleFiles) {
      const fp = join(titleDir, tf.file)
      if (!existsSync(fp))
        continue
      const html = readFileSync(fp, 'utf8')
      const rep = auditHtml(html, { checks: ['accname'] })
      const titleEntry = rep.entries.find(e => e.input.selector === 'title')
      results.push({
        suite: 'ibm:page_title_valid',
        id: tf.file,
        expectedFail: tf.expectedFail,
        actualFail: titleEntry?.outcome.status === 'fail',
        detail: titleEntry?.outcome._tag === 'Flag' ? titleEntry.outcome.ruleId : 'pass',
      })
    }
  }

  // 3. IBM img_alt_misuse_ruleunit/Img-checkAltText.html (per-element ground truth from IBM RPT)
  const misusePath = join(base, 'img_alt_misuse_ruleunit/Img-checkAltText.html')
  if (existsSync(misusePath)) {
    const html = readFileSync(misusePath, 'utf8')
    const rep = auditHtml(html, { checks: ['accname'] })
    const bySel = new Map(rep.entries.map(e => [e.input.selector, e.outcome]))
    const expectedImgs: Array<{ sel: string, expectedFail: boolean }> = [
      { sel: 'img#image1', expectedFail: false }, // "Home Navigation Bar"
      { sel: 'img#image6', expectedFail: true }, // "   " whitespace-only
      { sel: 'img#image7', expectedFail: true }, // "short description" authoring-tool placeholder
      { sel: 'img#image9', expectedFail: true }, // "nav_home.gif"
      { sel: 'img#image10', expectedFail: true }, // "../support/nav_home.gif"
    ]
    for (const item of expectedImgs) {
      const outcome = bySel.get(item.sel)
      results.push({
        suite: 'ibm:img_alt_misuse',
        id: item.sel,
        expectedFail: item.expectedFail,
        actualFail: outcome?.status === 'fail',
        detail: outcome?._tag === 'Flag' ? outcome.ruleId : 'pass',
      })
    }
  }

  // 4. IBM label_name_visible_ruleunit (per-element WCAG 2.5.3 Label in Name ground truth)
  const labelDir = join(base, 'label_name_visible_ruleunit')
  if (existsSync(labelDir)) {
    const accFile = join(labelDir, 'accessible.html')
    if (existsSync(accFile)) {
      const html = readFileSync(accFile, 'utf8')
      const rep = auditHtml(html, { checks: ['accname'] })
      const inputs = rep.entries.filter(e => e.input.role === 'input')
      // Order in accessible.html: 0 fail, 1 fail, 2 pass, 3 pass, 4 fail, 5 pass, 6 fail, 7 pass
      const exp = [true, true, false, false, true, false, true, false]
      for (let i = 0; i < Math.min(inputs.length, exp.length); i++) {
        const o = inputs[i].outcome
        results.push({
          suite: 'ibm:label_name_visible',
          id: `accessible.html#${i + 1}:${inputs[i].input.accName.slice(0, 24)}`,
          expectedFail: exp[i],
          actualFail: o.status === 'fail',
          detail: o._tag === 'Flag' ? o.ruleId : 'pass',
        })
      }
    }
    for (const passFile of ['button-label-pass.html', 'button-label-pass2.html']) {
      const fp = join(labelDir, passFile)
      if (!existsSync(fp))
        continue
      const rep = auditHtml(readFileSync(fp, 'utf8'), { checks: ['accname'] })
      const first = rep.findings[0]?.outcome
      results.push({
        suite: 'ibm:label_name_visible',
        id: passFile,
        expectedFail: false,
        actualFail: rep.failed > 0,
        detail: first?._tag === 'Flag' ? first.ruleId : 'pass',
      })
    }
  }

  return results
}

function runAlphagovAudit(): OodCheck[] {
  const dir = join(OOD_DIR, 'accessibility-tool-audit/tests')
  if (!existsSync(dir))
    return []

  const semanticFailFiles = [
    'links-uninformative-link-text.html',
    'links-non-specific-link-text.html',
    'images-image-alt-attribute-contains-image-file-name.html',
    'images-image-that-conveys-information-has-inappropriate-alt-text.html',
  ]
  const out: OodCheck[] = []
  for (const f of semanticFailFiles) {
    const p = join(dir, f)
    if (!existsSync(p))
      continue
    const html = readFileSync(p, 'utf8')
    const rep = auditHtml(html)
    out.push({
      suite: 'alphagov:audit',
      id: f.replace('.html', ''),
      expectedFail: true,
      actualFail: rep.failed > 0,
      detail: rep.findings.map(x => `${x.input.role}:"${x.input.accName}"->${x.outcome._tag === 'Flag' ? x.outcome.ruleId : 'pass'}`).join('; ') || 'miss',
    })
  }
  return out
}

const YAML_TEXT_LINE_RE = /^[ \t]+(?:text|headingText|legendText|summaryText):[ \t]+(\S[^\n]*)$/gm
const GOVUK_PLACEHOLDER_RE = /^(?:Section|Example|Item|Option|Tab|Title|Heading|Label|Link|Button)\s+[A-Z0-9]\b/i
const SURROUNDING_QUOTES_RE = /^['"]|['"]$/g

function runGovUkZeroFpr(): OodCheck[] {
  const compDir = join(OOD_DIR, 'govuk-frontend/packages/govuk-frontend/src/govuk/components')
  if (!existsSync(compDir))
    return []

  const roleMap: Record<string, 'button' | 'link' | 'heading' | 'input'> = {
    'button': 'button',
    'back-link': 'link',
    'breadcrumbs': 'link',
    'skip-link': 'link',
    'pagination': 'link',
    'checkboxes': 'input',
    'radios': 'input',
    'input': 'input',
    'select': 'input',
    'textarea': 'input',
    'date-input': 'input',
    'file-upload': 'input',
    'password-input': 'input',
    'accordion': 'heading',
    'details': 'button',
    'error-summary': 'heading',
    'notification-banner': 'heading',
    'panel': 'heading',
    'tabs': 'link',
  }

  const out: OodCheck[] = []
  const seen = new Set<string>()
  for (const comp of readdirSync(compDir).sort()) {
    const role = roleMap[comp]
    if (!role)
      continue
    const yamlPath = join(compDir, comp, `${comp}.yaml`)
    if (!existsSync(yamlPath))
      continue
    const raw = readFileSync(yamlPath, 'utf8')
    const examplesIdx = raw.indexOf('\nexamples:')
    if (examplesIdx === -1)
      continue
    const exBlock = raw.slice(examplesIdx)
    let perComp = 0
    for (const match of exBlock.matchAll(YAML_TEXT_LINE_RE)) {
      const txt = match[1].trim().replace(SURROUNDING_QUOTES_RE, '').trim()
      // Skip obvious placeholder/synthetic fixture strings inside component docs ("Section A", "Example item 2", "Item 1")
      if (txt.length < 3 || txt.length > 90 || txt.includes('{') || txt.includes('}'))
        continue
      if (GOVUK_PLACEHOLDER_RE.test(txt))
        continue
      if (txt.includes('http://') || txt.includes('https://') || txt.includes('<!--'))
        continue
      const key = `${role}:${txt.toLowerCase()}`
      if (seen.has(key))
        continue
      seen.add(key)
      const outcome = auditAccName({ role, accName: txt })
      out.push({
        suite: 'govuk:zero-fpr',
        id: `${comp}:${txt.slice(0, 36)}`,
        expectedFail: false,
        actualFail: outcome.status === 'fail',
        detail: outcome._tag === 'Flag' ? `${outcome.ruleId} (${outcome.confidence.toFixed(2)})` : 'pass',
      })
      perComp++
      if (perComp >= 10)
        break
    }
  }
  return out
}

function runWcagPageLangOod(): OodCheck[] {
  // WCAG 3.1.1 Language of Page mismatch & zero-FP controls (ACT rule bf051a / real multilingual prose)
  const cases: Array<{ id: string, lang: string | undefined, prose: string, expectedFail: boolean }> = [
    {
      id: 'lang:en-matches-en',
      lang: 'en-US',
      prose: 'Accessibility ensures that websites and web applications are usable by people with disabilities across screen readers, keyboard navigation, and voice input tools.',
      expectedFail: false,
    },
    {
      id: 'lang:fr-declared-en',
      lang: 'en',
      prose: 'Cette documentation présente les principes essentiels pour rendre vos applications accessibles à tous les utilisateurs avec des lecteurs d écran et la navigation au clavier.',
      expectedFail: true,
    },
    {
      id: 'lang:es-declared-en',
      lang: 'en-GB',
      prose: 'Esta guía explica cómo configurar el proyecto, administrar las cuentas de usuario y publicar su sitio web con buenas prácticas de accesibilidad para todas las personas.',
      expectedFail: true,
    },
    {
      id: 'lang:de-matches-de',
      lang: 'de-DE',
      prose: 'Diese Anleitung erklärt, wie Sie Ihr Projekt einrichten, Ihre Kontoeinstellungen verwalten und Ihre Webanwendung für alle Benutzer zugänglich bereitstellen können.',
      expectedFail: false,
    },
    {
      id: 'lang:ja-declared-en',
      lang: 'en',
      prose: 'このガイドでは、プロジェクトの設定方法やアカウント管理、すべてのユーザーに向けたアクセシビリティ対応の手順について詳しく説明します。',
      expectedFail: true,
    },
    {
      id: 'lang:ja-matches-ja',
      lang: 'ja-JP',
      prose: 'このガイドでは、プロジェクトの設定方法やアカウント管理、すべてのユーザーに向けたアクセシビリティ対応の手順について詳しく説明します。',
      expectedFail: false,
    },
    {
      id: 'lang:short-ui-safe',
      lang: 'en',
      prose: 'Accueil Connexion Panier',
      expectedFail: false,
    },
  ]
  return cases.map((c) => {
    const res = auditPageLang(c.lang, c.prose)
    return {
      suite: 'wcag:page-lang-3.1.1',
      id: c.id,
      expectedFail: c.expectedFail,
      actualFail: res.status === 'fail',
      detail: res._tag === 'Flag' ? res.ruleId : 'pass',
    }
  })
}

function main(): void {
  const all = [
    ...runAlfaSiaR14(),
    ...runAlfaSiaR39R114R115R117(),
    ...runIbmEqualAccess(),
    ...runAlphagovAudit(),
    ...runGovUkZeroFpr(),
    ...runWcagPageLangOod(),
  ]

  const bySuite = new Map<string, OodCheck[]>()
  for (const r of all) {
    const arr = bySuite.get(r.suite) ?? []
    arr.push(r)
    bySuite.set(r.suite, arr)
  }

  console.log('\n================ gpu-a11y OOD EXTERNAL BENCHMARK ================')
  let totTp = 0
  let totFp = 0
  let totFn = 0
  let totTn = 0
  for (const [suite, rows] of bySuite) {
    let tp = 0
    let fp = 0
    let fn = 0
    let tn = 0
    for (const r of rows) {
      if (r.actualFail && r.expectedFail)
        tp++
      else if (r.actualFail && !r.expectedFail)
        fp++
      else if (!r.actualFail && r.expectedFail)
        fn++
      else
        tn++
    }
    totTp += tp
    totFp += fp
    totFn += fn
    totTn += tn
    const p = tp + fp > 0 ? ((tp / (tp + fp)) * 100).toFixed(1) : '100.0'
    const rec = tp + fn > 0 ? ((tp / (tp + fn)) * 100).toFixed(1) : '100.0'
    const fpr = fp + tn > 0 ? ((fp / (fp + tn)) * 100).toFixed(1) : '0.0'
    console.log(`  ${suite.padEnd(26)} N=${String(rows.length).padStart(3)} | P=${p.padStart(5)}% R=${rec.padStart(5)}% FPR=${fpr.padStart(4)}% (TP=${tp} FP=${fp} FN=${fn} TN=${tn})`)
    for (const r of rows) {
      if (r.actualFail !== r.expectedFail)
        console.log(`    ${r.expectedFail ? 'MISS' : 'FP  '}: ${r.id} (${r.detail})`)
    }
  }
  const totP = totTp + totFp > 0 ? ((totTp / (totTp + totFp)) * 100).toFixed(1) : '100.0'
  const totR = totTp + totFn > 0 ? ((totTp / (totTp + totFn)) * 100).toFixed(1) : '100.0'
  const totFpr = totFp + totTn > 0 ? ((totFp / (totFp + totTn)) * 100).toFixed(1) : '0.0'
  console.log(`\n  OOD TOTAL                  N=${all.length} | P=${totP}% R=${totR}% FPR=${totFpr}% (TP=${totTp} FP=${totFp} FN=${totFn} TN=${totTn})`)
}

main()
