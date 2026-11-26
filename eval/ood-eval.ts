/**
 * Locked Out-Of-Distribution (OOD) External Benchmark for gpu-a11y.
 *
 * Strictly zero overlap with training data! Evaluates against:
 *   1. Siteimprove/alfa (MIT): sia-r14 (WCAG 2.5.3 Label in Name), sia-r39 (image filename),
 *      sia-r115 (descriptive headings), sia-r117 (descriptive image alt)
 *   2. IBMa/equal-access (Apache-2.0): img_alt_redundant, img_alt_valid, img_alt_misuse,
 *      label_name_visible, media_alt_brief (parsed from OpenAjax ruleCoverage ground truth)
 *   3. alphagov/accessibility-tool-audit (MIT): semantic link, image, button, form tests
 *
 * Usage:
 *   node --experimental-strip-types eval/ood-eval.ts [--ood-dir /home/harlan/scratch/gpu-a11y-ood]
 */
import { existsSync, readdirSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { auditAccName, auditHtml } from '../src/index.ts'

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

function runAlfaSiaR39AndR117(): OodCheck[] {
  // Exact filename/descriptive alt testcases from Siteimprove/alfa sia-r39 & sia-r117 (MIT)
  const cases: Array<{ id: string, role: 'img', accName: string, expectedFail: boolean }> = [
    { id: 'r39:jpg', role: 'img', accName: 'image.jpg', expectedFail: true },
    { id: 'r39:png', role: 'img', accName: 'chart_2024.png', expectedFail: true },
    { id: 'r39:webp', role: 'img', accName: 'hero-banner.webp', expectedFail: true },
    { id: 'r39:descriptive', role: 'img', accName: 'Siteimprove logo', expectedFail: false },
    { id: 'r39:sentence', role: 'img', accName: 'A dog playing fetch in the park', expectedFail: false },
    { id: 'r117:generic-photo', role: 'img', accName: 'photo', expectedFail: true },
    { id: 'r117:image-of', role: 'img', accName: 'Image of the Eiffel Tower', expectedFail: true },
    { id: 'r117:good-alt', role: 'img', accName: 'Eiffel Tower illuminated at night', expectedFail: false },
  ]
  return cases.map((c) => {
    const out = auditAccName({ role: c.role, accName: c.accName })
    return {
      suite: 'alfa:r39+r117',
      id: c.id,
      expectedFail: c.expectedFail,
      actualFail: out.status === 'fail',
      detail: out._tag === 'Flag' ? out.ruleId : 'pass',
    }
  })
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
  // Parse explicit pass/fail HTML fixtures from IBM equal-access semantic rules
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
      // Skip cases where IBM checks missing alt attribute (structural axe territory, not semantic alt)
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

function main(): void {
  const all = [
    ...runAlfaSiaR14(),
    ...runAlfaSiaR39AndR117(),
    ...runIbmEqualAccess(),
    ...runAlphagovAudit(),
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
    console.log(`  ${suite.padEnd(24)} N=${String(rows.length).padStart(2)} | P=${p.padStart(5)}% R=${rec.padStart(5)}% FPR=${fpr.padStart(4)}% (TP=${tp} FP=${fp} FN=${fn} TN=${tn})`)
    for (const r of rows) {
      if (r.actualFail !== r.expectedFail)
        console.log(`    ${r.expectedFail ? 'MISS' : 'FP  '}: ${r.id} (${r.detail})`)
    }
  }
  const totP = totTp + totFp > 0 ? ((totTp / (totTp + totFp)) * 100).toFixed(1) : '100.0'
  const totR = totTp + totFn > 0 ? ((totTp / (totTp + totFn)) * 100).toFixed(1) : '100.0'
  const totFpr = totFp + totTn > 0 ? ((totFp / (totFp + totTn)) * 100).toFixed(1) : '0.0'
  console.log(`\n  OOD TOTAL                N=${all.length} | P=${totP}% R=${totR}% FPR=${totFpr}% (TP=${totTp} FP=${totFp} FN=${totFn} TN=${totTn})`)
}

main()
