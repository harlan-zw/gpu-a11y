import type { RecallCapture, RecallObservation } from '../../bench/corpus-10k/recall-sample.ts'
import type { Snapshot } from '../../bench/corpus-10k/store.ts'
import { describe, expect, it } from 'vitest'
import { evaluateRecallPage, RECALL_MARKER, selectRecallElements, selectRecallPages } from '../../bench/corpus-10k/recall-sample.ts'
import { loadDefaultModelSync } from '../../src/node-loader.ts'

function snapshot(id: number, site: string): Snapshot {
  return { id, site, url: `https://${site}/`, stack: 'Static/Other', lang: 'en', hash: 'fixture', content_type: 'text/html' }
}

describe('page-first recall sampling', () => {
  it('selects one page per fresh site and respects the exclusion list', () => {
    const records = [snapshot(1, 'example.test'), snapshot(2, 'example.test'), snapshot(3, 'another.test')]
    const chosen = selectRecallPages(records, new Set(['another.test']), 1, 'fixture')
    expect(chosen.map(page => page.site)).toEqual(['example.test'])
  })

  it('retains a named pass and a skipped empty link in the same audit', () => {
    const observation: RecallObservation = { family: 'link', tag: 'a', visible: '', associated: [], heading: '', nearby: '', target: '/library', attributes: {} }
    const capture: RecallCapture = {
      offline: true,
      chromium: 'fixture',
      evidence: { 1: { ...observation, visible: 'Library' }, 2: observation, 3: { ...observation, visible: 'Privacy policy' } },
      attrs: {
        2: { tag: 'a', attrs: { [RECALL_MARKER]: '1', href: '/library' } },
        3: { tag: 'a', attrs: { [RECALL_MARKER]: '2', href: '/archive' } },
        4: { tag: 'a', attrs: { [RECALL_MARKER]: '3', href: '/terms-of-service' } },
      },
      nodes: [
        { nodeId: '1', role: { value: 'RootWebArea' }, childIds: ['2', '3', '4'] },
        { nodeId: '2', parentId: '1', role: { value: 'link' }, name: { value: 'Library' }, backendDOMNodeId: 2 },
        { nodeId: '3', parentId: '1', role: { value: 'link' }, name: { value: '' }, backendDOMNodeId: 3 },
        { nodeId: '4', parentId: '1', role: { value: 'link' }, name: { value: 'Privacy policy' }, backendDOMNodeId: 4 },
      ],
      axe: { version: 'fixture', violations: [{ rule: 'link-name', nodes: ['2'] }], incomplete: [] },
    }
    const page = { ...snapshot(1, 'example.test'), weight: 1 }
    const selected = selectRecallElements([{ page, evidence: capture.evidence }], 3, 'fixture')
    const model = loadDefaultModelSync()
    if (model._tag === 'Err')
      throw new Error(model.error.message)
    const { blind, cases } = evaluateRecallPage(selected, capture, model.value)
    const named = blind.find(row => row.accessibleName === 'Library')!
    const empty = blind.find(row => row.accessibleName === '')!
    const contradictsTarget = blind.find(row => row.accessibleName === 'Privacy policy')!
    expect(cases.find(row => row.id === named.id)?.v9).toEqual({ extracted: true, findings: [] })
    expect(cases.find(row => row.id === empty.id)).toMatchObject({
      v9: { extracted: false, findings: [] },
      axe: [{ status: 'fail', defect: 'missing-name' }],
    })
    expect(cases.find(row => row.id === contradictsTarget.id)?.v9.findings).toEqual([{ status: 'fail', defect: 'label-mismatch' }])
  })
})
