import type { RecallCase, RecallLabel } from '../../bench/corpus-10k/recall-score.ts'
import { expect, it } from 'vitest'
import { parseRecallLabels, scoreRecall } from '../../bench/corpus-10k/recall-score.ts'

const missed: RecallCase = { id: 'a', site: 'a.example', family: 'link', weight: 3, v9: { extracted: false, findings: [] }, axe: [] }
const label: RecallLabel = { id: 'a', grade: 'fail', defect: 'unclear-purpose' }

it('scores omitted elements and matches the specific defect at each reporting level', () => {
  const second: RecallCase = {
    ...missed,
    id: 'b',
    weight: 1,
    v9: { extracted: true, findings: [{ defect: 'missing-name', status: 'fail' }, { defect: 'unclear-purpose', status: 'review' }] },
    axe: [{ defect: 'missing-name', status: 'fail' }],
  }
  const { totals, families } = scoreRecall([missed, second], [label, { ...label, id: 'b' }])
  expect(totals.extractionCoverage).toBe(0.25)
  expect(totals.fail.endToEndRecall).toBe(0)
  expect(totals.includeReview).toMatchObject({ endToEndRecall: 0.25, judgmentRecall: 1, incremental: 1 })
  expect(families.link).toEqual(totals)
  expect(families.status.fail.endToEndRecall).toBeNull()
})

it('excludes unknown grades from recall and counts them explicitly', () => {
  const { totals } = scoreRecall([missed], [{ id: 'a', grade: 'unknown' }])
  expect(totals).toMatchObject({ unknown: 1, extractionCoverage: null, fail: { endToEndRecall: null, judgmentRecall: null } })
})

it.each([
  '{"id":"a","grade":"fail"}',
  '{"id":"a","grade":"pass","defect":"missing-name"}',
  '{"id":"a","grade":"fail","defect":"other"}',
  '{"id":"a","grade":"pass"}\n{"id":"a","grade":"unknown"}',
])('rejects invalid label input %s', (input) => {
  expect(() => parseRecallLabels(input)).toThrow()
})

it('parses newline-delimited reviewer grades', () => {
  expect(parseRecallLabels(JSON.stringify(label))).toEqual([label])
})

it.each([
  { cases: [missed], labels: [] },
  { cases: [], labels: [label] },
  { cases: [missed, missed], labels: [label] },
  { cases: [missed], labels: [label, label] },
  { cases: [{ ...missed, weight: 0 }], labels: [label] },
])('rejects incomplete or invalid score inputs', ({ cases, labels }) => {
  expect(() => scoreRecall(cases, labels)).toThrow()
})
