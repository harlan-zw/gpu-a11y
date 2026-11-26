/**
 * Runs actual gpu-a11y (`dist/index.mjs`: Layer 1 rules + bundled v6-lite neural net)
 * across every row of `eval_real_web_30k.jsonl` (all 5 checks: accname, aria-label,
 * aria-description, aria-live, page-title).
 *
 * Usage:
 *   node run_lite_30k.mjs /content/eval_real_web_30k.jsonl /content/v6_lite_preds.jsonl
 */
import { createReadStream, createWriteStream, existsSync } from 'node:fs'
import { createInterface } from 'node:readline'

const distUrl = existsSync(new URL('./dist/index.mjs', import.meta.url))
  ? './dist/index.mjs'
  : '../../dist/index.mjs'

const {
  auditAccName,
  auditAriaDescription,
  auditAriaLabel,
  auditAriaLive,
  auditPageTitle,
} = await import(distUrl)

const inPath = process.argv[2]
const outPath = process.argv[3]
if (!inPath || !outPath) {
  console.error('Usage: node run_lite_30k.mjs <input.jsonl> <output.jsonl>')
  process.exit(1)
}

const rl = createInterface({ input: createReadStream(inPath, 'utf8'), crlfDelay: Infinity })
const out = createWriteStream(outPath, 'utf8')
const counts = {}
const flagged = {}
let total = 0
const t0 = performance.now()

for await (const line of rl) {
  if (!line.trim())
    continue
  const row = JSON.parse(line)
  const head = row.head
  counts[head] = (counts[head] || 0) + 1
  total++

  let outcome
  if (head === 'accname') {
    outcome = auditAccName({
      role: row.role,
      accName: row.accName,
      context: row.context || {},
    })
  }
  else if (head === 'aria-label') {
    outcome = auditAriaLabel({
      role: row.role,
      ariaLabel: row.ariaLabel,
      placeholderOrHeading: row.placeholderOrHeading || '',
    })
  }
  else if (head === 'aria-description') {
    outcome = auditAriaDescription({
      description: row.description,
      fieldLabel: row.fieldLabel,
    })
  }
  else if (head === 'aria-live') {
    outcome = auditAriaLive({
      text: row.text,
      politeness: row.politeness,
      role: row.role,
    })
  }
  else if (head === 'page-title') {
    outcome = auditPageTitle(row.accName)
  }
  else {
    continue
  }

  const isFlag = outcome._tag === 'Flag'
  if (isFlag)
    flagged[head] = (flagged[head] || 0) + 1

  out.write(`${JSON.stringify({
    idx: total - 1,
    head,
    status: outcome.status,
    flag: isFlag,
    source: outcome.source,
    ruleId: isFlag ? outcome.ruleId : null,
    severity: isFlag ? outcome.severity : null,
    confidence: Number(outcome.confidence.toFixed(4)),
    reason: isFlag ? outcome.reason : null,
  })}\n`)
}

out.end()
const ms = performance.now() - t0
console.log(JSON.stringify({ total, elapsedMs: Math.round(ms), perElMs: Number((ms / Math.max(1, total)).toFixed(3)), counts, flagged }, null, 2))
