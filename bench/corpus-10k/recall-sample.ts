import type { CdpAxNode } from '../../src/chrome.ts'
import type { ElementAuditEntry as AuditEntry, SemanticModel } from '../../src/types.ts'
import type { RecallCase, RecallDefect, RecallFamily, RecallFinding } from './recall-score.ts'
import type { Snapshot } from './store.ts'
import { auditExtractedBatch } from '../../src/auditor.ts'
import { hasCartPopup } from '../../src/cart-count.ts'
import { extractFromAxTreeNodes } from '../../src/chrome.ts'
import { sha256 } from './targets.ts'

export const RECALL_MARKER = 'data-gpu-a11y-recall-id'
export const RECALL_FAMILIES = ['link', 'button', 'field', 'heading', 'image', 'description', 'status'] as const satisfies readonly RecallFamily[]

export interface RecallPage extends Snapshot {
  weight: number
}

export interface RecallObservation {
  family: RecallFamily
  tag: string
  visible: string
  associated: { source: string, text: string }[]
  heading: string
  nearby: string
  target: string
  attributes: Record<string, string>
}

interface AxeRule {
  rule: string
  nodes: string[]
}

export interface RecallCapture {
  offline: true
  chromium: string
  evidence: Record<string, RecallObservation>
  nodes: CdpAxNode[]
  attrs: Record<string, { tag: string, attrs: Record<string, string> }>
  axe: { version: string, violations: AxeRule[], incomplete: AxeRule[] }
}

interface ElementSample {
  id: string
  marker: string
  page: RecallPage
  observation: RecallObservation
  weight: number
}

export interface RecallBlindRow extends RecallObservation {
  id: string
  stack: string
  accessibleName: string | null
  accessibleDescription: string | null
  accessibleRole: string | null
}

const DEFAULT_HTML_HEAD = 'accname'
const HEAD_FOR_FAMILY: Partial<Record<RecallFamily, AuditEntry['head']>> = { description: 'aria-description', status: 'aria-live' }
const CONTRADICTION_RULES = new Set(['gpu-a11y/label-in-name', 'gpu-a11y/input-slot-mismatch', 'gpu-a11y/link-href-contradiction', 'gpu-a11y/aria-label-contradiction'])
const AX_TEXT = new Set(['statictext', 'inlinetextbox', 'linebreak', 'listmarker'])
const NAME_AXE_RULES = new Set([
  'area-alt',
  'aria-command-name',
  'aria-input-field-name',
  'aria-meter-name',
  'aria-progressbar-name',
  'aria-toggle-field-name',
  'button-name',
  'empty-heading',
  'input-button-name',
  'input-image-alt',
  'label',
  'link-name',
  'select-name',
  'svg-img-alt',
])

function quotas<K>(groups: ReadonlyMap<K, readonly unknown[]>, size: number, minimum: number): Map<K, number> {
  if (size < groups.size)
    throw new Error('The sample needs at least one row per nonempty stratum.')
  const initial = Math.min(minimum, Math.floor(size / groups.size))
  const result = new Map(Array.from(groups, ([key, group]) => [key, Math.min(initial, group.length)]))
  let remaining = size - [...result.values()].reduce((sum, value) => sum + value, 0)
  while (remaining > 0) {
    let best: { key: K, ratio: number } | undefined
    for (const [key, group] of groups) {
      const count = result.get(key)!
      if (count < group.length && (!best || count / group.length < best.ratio))
        best = { key, ratio: count / group.length }
    }
    if (!best)
      throw new Error('The inventory has fewer eligible rows than requested.')
    result.set(best.key, result.get(best.key)! + 1)
    remaining--
  }
  return result
}

function rank(seed: string, value: string): string {
  return sha256(`${seed}\0${value}`)
}

export function selectRecallPages(snapshots: readonly Snapshot[], excluded: ReadonlySet<string>, count: number, seed: string): RecallPage[] {
  const perSite = new Map<string, { snapshot: Snapshot, rank: string }>()
  for (const snapshot of snapshots) {
    if (excluded.has(snapshot.site))
      continue
    const score = rank(seed, `page:${snapshot.site}:${snapshot.id}`)
    const previous = perSite.get(snapshot.site)
    if (!previous || score < previous.rank)
      perSite.set(snapshot.site, { snapshot, rank: score })
  }
  const groups = new Map<string, Snapshot[]>()
  for (const { snapshot } of perSite.values()) {
    const list = groups.get(snapshot.stack)
    if (list)
      list.push(snapshot)
    else
      groups.set(snapshot.stack, [snapshot])
  }
  const allocation = quotas(groups, count, 3)
  return [...groups].flatMap(([stack, group]) => {
    const take = allocation.get(stack)!
    if (!take)
      return []
    return group.map(snapshot => ({ snapshot, key: rank(seed, `site:${snapshot.site}`) }))
      .sort((left, right) => left.key.localeCompare(right.key))
      .slice(0, take)
      .map(({ snapshot }) => ({ ...snapshot, weight: group.length / take }))
  }).sort((left, right) => left.id - right.id)
}

export function selectRecallElements(
  pages: readonly { page: RecallPage, evidence: RecallCapture['evidence'] }[],
  size: number,
  seed: string,
): ElementSample[] {
  const groups = new Map<RecallFamily, ElementSample[]>()
  for (const { page, evidence } of pages) {
    for (const [marker, observation] of Object.entries(evidence)) {
      const id = rank(seed, `element:${page.site}:${page.id}:${marker}`).slice(0, 24)
      const group = groups.get(observation.family)
      const row = { id, marker, page, observation, weight: page.weight }
      if (group)
        group.push(row)
      else
        groups.set(observation.family, [row])
    }
  }
  const allocation = quotas(groups, size, 30)
  return [...groups].flatMap(([family, group]) => {
    const take = allocation.get(family)!
    return group.sort((left, right) => left.id.localeCompare(right.id))
      .slice(0, take)
      .map(row => ({ ...row, weight: row.weight * group.length / take }))
  }).sort((left, right) => left.id.localeCompare(right.id))
}

function axeDefect(rule: string, family: RecallFamily): RecallDefect | undefined {
  if (NAME_AXE_RULES.has(rule) || (rule === 'image-alt' && family === 'image'))
    return 'missing-name'
  if (rule === 'label-content-name-mismatch')
    return 'label-mismatch'
  if (rule === 'identical-links-same-purpose' && family === 'link')
    return 'unclear-purpose'
  return undefined
}

function semanticDefect(entry: AuditEntry, family: RecallFamily): RecallDefect | undefined {
  if (entry.outcome._tag !== 'Flag')
    return undefined
  if (CONTRADICTION_RULES.has(entry.outcome.ruleId) || entry.outcome.defect === 'label-placeholder-contradiction')
    return 'label-mismatch'
  if (entry.head === 'aria-label')
    return undefined
  switch (family) {
    case 'link':
    case 'button':
    case 'field':
      return 'unclear-purpose'
    case 'heading':
      return 'unclear-heading'
    case 'image':
      return 'bad-alt'
    case 'description':
      return 'unclear-description'
    case 'status':
      return 'unclear-status'
  }
}

export function evaluateRecallPage(
  samples: readonly ElementSample[],
  capture: RecallCapture,
  model: SemanticModel,
): { blind: RecallBlindRow[], cases: RecallCase[] } {
  if (!samples.length)
    return { blind: [], cases: [] }
  type DomAttrs = NonNullable<Parameters<typeof extractFromAxTreeNodes>[1]>
  const byBackendId = new Map<number, DomAttrs extends ReadonlyMap<number, infer Entry> ? Entry : never>()
  const markers = new Map<number, string>()
  for (const [backendId, { tag, attrs }] of Object.entries(capture.attrs)) {
    const marker = attrs[RECALL_MARKER]
    const id = Number(backendId)
    if (marker)
      markers.set(id, marker)
    byBackendId.set(id, {
      tag,
      href: attrs.href,
      src: attrs.src,
      name: attrs.name,
      id: attrs.id,
      autocomplete: attrs.autocomplete,
      placeholder: attrs.placeholder,
      lang: attrs.lang,
      isDownload: Object.hasOwn(attrs, 'download'),
      hasAriaDescAttr: ['aria-describedby', 'aria-description', 'aria-errormessage'].some(attr => Boolean(attrs[attr])),
      cartPopup: hasCartPopup(attrs['aria-controls'], attrs['aria-haspopup']),
      selector: marker,
    })
  }
  const accessible = new Map<string, CdpAxNode>()
  for (const node of capture.nodes) {
    const marker = node.backendDOMNodeId === undefined ? undefined : markers.get(node.backendDOMNodeId)
    if (marker && !node.ignored && !AX_TEXT.has((node.role?.value ?? '').toLowerCase()) && !accessible.has(marker))
      accessible.set(marker, node)
  }
  const audit = auditExtractedBatch(extractFromAxTreeNodes(capture.nodes, byBackendId, samples[0]!.page.url), model)
  const entries = new Map<string, AuditEntry[]>()
  for (const entry of audit.entries) {
    const marker = entry.input.selector
    if (!marker)
      continue
    const group = entries.get(marker)
    if (group)
      group.push(entry)
    else
      entries.set(marker, [entry])
  }
  const axeEntries = new Map<string, { rule: string, status: RecallFinding['status'] }[]>()
  for (const [status, rules] of [['fail', capture.axe.violations], ['review', capture.axe.incomplete]] as const) {
    for (const { rule, nodes } of rules) {
      for (const marker of nodes) {
        const group = axeEntries.get(marker)
        if (group)
          group.push({ rule, status })
        else
          axeEntries.set(marker, [{ rule, status }])
      }
    }
  }

  const blind: RecallBlindRow[] = []
  const cases: RecallCase[] = []
  for (const { id, marker, page, observation, weight } of samples) {
    const node = accessible.get(marker)
    blind.push({
      id,
      stack: page.stack,
      ...observation,
      accessibleName: node ? node.name?.value ?? '' : null,
      accessibleDescription: node?.description?.value ?? null,
      accessibleRole: node?.role?.value ?? null,
    })
    const eligibleHead = HEAD_FOR_FAMILY[observation.family] ?? DEFAULT_HTML_HEAD
    const matching = entries.get(marker)?.filter(entry => (entry.head ?? DEFAULT_HTML_HEAD) === eligibleHead
      || (eligibleHead === DEFAULT_HTML_HEAD && entry.head === 'aria-label' && ['link', 'button', 'field'].includes(observation.family))) ?? []
    const findings = matching.flatMap((entry): RecallFinding[] => {
      const defect = semanticDefect(entry, observation.family)
      return defect && entry.outcome._tag === 'Flag' ? [{ defect, status: entry.outcome.status }] : []
    })
    const axe = (axeEntries.get(marker) ?? []).flatMap(({ rule, status }): RecallFinding[] => {
      const defect = axeDefect(rule, observation.family)
      return defect ? [{ defect, status }] : []
    })
    cases.push({ id, site: page.site, family: observation.family, weight, v9: { extracted: matching.length > 0, findings }, axe })
  }
  return { blind, cases }
}
