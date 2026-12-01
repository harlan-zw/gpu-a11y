import type { DatabaseSync } from 'node:sqlite'
import type { Finding } from './audit.ts'
import { readRun } from './audit.ts'
import { all, get } from './store.ts'

interface ClusterKey {
  rule_id: string
  defect: string
  source: 'rule' | 'model'
  role: string
  normalized_pattern: string
}

interface Cluster extends ClusterKey {
  hits: number
  sites: number
  pages: number
  layout_repeats: number
  sites_with_layout_repeats: number
}

interface Stack {
  stack: string
  sites: number
  pages: number
  elements: number
  sites_with_findings: number
  pages_with_findings: number
  rule_hits: number
  model_hits: number
}

const clusterFields = 'rule_id, defect, source, role, normalized_pattern'

interface HitRates {
  page_hit_rate: number
  site_hit_rate: number
}

interface Report {
  run: ReturnType<typeof readRun>
  summary: { sites_audited: number, findings: number, fails: number, reviews: number }
  stacks: (Stack & HitRates)[]
  clusters: (Cluster & {
    cross_site: boolean
    hits_after_layout_dedup: number
    stacks: ({ stack: string, hits: number, sites: number, pages: number } & HitRates)[]
  })[]
}

export function reportRun(db: DatabaseSync, runId: string, limit = 50): Report {
  const run = readRun(db, runId)
  if (!Number.isInteger(limit) || limit < 1)
    throw new Error('Choose a positive cluster limit.')

  const summary = get<{ sites_audited: number, findings: number, fails: number, reviews: number }>(db, `
    SELECT (SELECT count(DISTINCT p.site) FROM audit_pages a JOIN pages p ON p.id = a.page_id WHERE a.run_id = ?) AS sites_audited,
           count(*) AS findings, count(*) FILTER (WHERE status = 'fail') AS fails,
           count(*) FILTER (WHERE status = 'review') AS reviews
    FROM findings WHERE run_id = ?
  `, runId, runId)!
  const stacks = all<Stack>(db, `
    WITH coverage AS (
      SELECT p.stack, count(DISTINCT p.site) AS sites, count(*) AS pages, sum(a.elements) AS elements
      FROM audit_pages a JOIN pages p ON p.id = a.page_id WHERE a.run_id = ? GROUP BY p.stack
    ), flagged AS (
      SELECT stack, count(DISTINCT site) AS sites_with_findings, count(DISTINCT page_id) AS pages_with_findings,
             count(*) FILTER (WHERE source = 'rule') AS rule_hits,
             count(*) FILTER (WHERE source = 'model') AS model_hits
      FROM findings WHERE run_id = ? GROUP BY stack
    )
    SELECT c.*, coalesce(f.sites_with_findings, 0) AS sites_with_findings,
           coalesce(f.pages_with_findings, 0) AS pages_with_findings,
           coalesce(f.rule_hits, 0) AS rule_hits, coalesce(f.model_hits, 0) AS model_hits
    FROM coverage c LEFT JOIN flagged f USING(stack) ORDER BY pages DESC, stack
  `, runId, runId).map(stack => ({
    ...stack,
    page_hit_rate: stack.pages_with_findings / stack.pages,
    site_hit_rate: stack.sites_with_findings / stack.sites,
  }))

  const clusters = all<Cluster>(db, `
    WITH flagged AS (
      SELECT ${clusterFields}, site, page_id, selector FROM findings WHERE run_id = ?
    ), per_page AS (
      SELECT ${clusterFields}, site, page_id, selector, count(*) AS hits
      FROM flagged GROUP BY ${clusterFields}, site, page_id, selector
    ), per_location AS (
      SELECT ${clusterFields}, site, selector,
             CASE WHEN selector = '' THEN 0 ELSE sum(hits) - max(hits) END AS repeats
      FROM per_page GROUP BY ${clusterFields}, site, selector
    ), per_site AS (
      SELECT ${clusterFields}, site, sum(repeats) AS repeats FROM per_location GROUP BY ${clusterFields}, site
    ), layout AS (
      SELECT ${clusterFields}, sum(repeats) AS layout_repeats,
             count(*) FILTER (WHERE repeats > 0) AS sites_with_layout_repeats
      FROM per_site GROUP BY ${clusterFields}
    ), totals AS (
      SELECT ${clusterFields}, count(*) AS hits, count(DISTINCT site) AS sites, count(DISTINCT page_id) AS pages
      FROM flagged GROUP BY ${clusterFields}
    ), ranked AS (
      SELECT totals.*, layout.layout_repeats, layout.sites_with_layout_repeats,
             row_number() OVER (
               PARTITION BY source, (sites > 1) ORDER BY sites DESC, hits DESC, ${clusterFields}
             ) AS rank
      FROM totals JOIN layout USING(${clusterFields})
    )
    SELECT ${clusterFields}, hits, sites, pages, layout_repeats, sites_with_layout_repeats FROM ranked
    WHERE rank <= ? ORDER BY sites DESC, hits DESC, ${clusterFields}
  `, runId, limit)
  const breakdown = db.prepare(`
    SELECT stack, count(*) AS hits, count(DISTINCT site) AS sites, count(DISTINCT page_id) AS pages
    FROM findings WHERE run_id = ? AND rule_id = ? AND defect = ? AND source = ? AND role = ? AND normalized_pattern = ?
    GROUP BY stack ORDER BY pages DESC, stack
  `)
  const coverage = new Map(stacks.map(stack => [stack.stack, stack]))
  return {
    run,
    summary,
    stacks,
    clusters: clusters.map(cluster => ({
      ...cluster,
      cross_site: cluster.sites > 1,
      hits_after_layout_dedup: cluster.hits - cluster.layout_repeats,
      stacks: (breakdown.all(runId, cluster.rule_id, cluster.defect, cluster.source, cluster.role, cluster.normalized_pattern) as
        { stack: string, hits: number, sites: number, pages: number }[]).map(stack => ({
        ...stack,
        page_hit_rate: stack.pages / coverage.get(stack.stack)!.pages,
        site_hit_rate: stack.sites / coverage.get(stack.stack)!.sites,
      })),
    })),
  }
}

const diffColumns = [
  'page_id',
  'identity',
  'site',
  'url',
  'stack',
  'head',
  'role',
  'rule_id',
  'defect',
  'source',
  'confidence',
  'status',
  'acc_name',
  'visible_label',
  'adjacent_text',
  'url_hint',
  'selector',
] as const
type DiffFinding = Pick<Finding, typeof diffColumns[number]>

interface Delta {
  key: string
  before: number
  after: number
  delta: number
  fail_delta: number
  review_delta: number
}

function deltas(db: DatabaseSync, before: string, after: string, field: 'rule_id' | 'head'): Delta[] {
  return all<Delta>(db, `
    SELECT ${field} AS key, count(*) FILTER (WHERE side = 0) AS before,
           count(*) FILTER (WHERE side = 1) AS after, sum(CASE WHEN side = 1 THEN 1 ELSE -1 END) AS delta,
           sum(CASE WHEN status = 'fail' THEN CASE WHEN side = 1 THEN 1 ELSE -1 END ELSE 0 END) AS fail_delta,
           sum(CASE WHEN status = 'review' THEN CASE WHEN side = 1 THEN 1 ELSE -1 END ELSE 0 END) AS review_delta
    FROM (
      SELECT ${field}, status, 0 AS side FROM findings WHERE run_id = ?
      UNION ALL
      SELECT ${field}, status, 1 AS side FROM findings WHERE run_id = ?
    ) GROUP BY ${field} ORDER BY abs(delta) DESC, key
  `, before, after)
}

type Changed = DiffFinding & { previous_status: string, previous_confidence: number }

interface Diff {
  before: ReturnType<typeof readRun>
  after: ReturnType<typeof readRun>
  added: DiffFinding[]
  removed: DiffFinding[]
  changed: Changed[]
  by_rule: Delta[]
  by_head: Delta[]
}

export function diffRuns(db: DatabaseSync, runA: string, runB: string): Diff {
  const before = readRun(db, runA)
  const after = readRun(db, runB)
  if (before.corpus_sha256 !== after.corpus_sha256 || before.pages_audited !== after.pages_audited)
    throw new Error('Both runs must use the same cached HTML corpus.')
  const missing = (left: string, right: string): DiffFinding[] => all<DiffFinding>(db, `
    SELECT ${diffColumns.map(column => `a.${column}`).join(', ')}
    FROM findings a
    WHERE a.run_id = ? AND NOT EXISTS (
      SELECT 1 FROM findings b WHERE b.run_id = ? AND b.page_id = a.page_id AND b.identity = a.identity
    )
    ORDER BY a.site, a.url, a.identity
  `, left, right)
  const changed = all<Changed>(db, `
    SELECT ${diffColumns.map(column => `b.${column}`).join(', ')},
           a.status AS previous_status, a.confidence AS previous_confidence
    FROM findings a JOIN findings b ON b.page_id = a.page_id AND b.identity = a.identity
    WHERE a.run_id = ? AND b.run_id = ? AND (a.status != b.status OR abs(a.confidence - b.confidence) > 0.000001)
    ORDER BY b.site, b.url, b.identity
  `, runA, runB)
  return {
    before,
    after,
    added: missing(runB, runA),
    removed: missing(runA, runB),
    changed,
    by_rule: deltas(db, runA, runB, 'rule_id'),
    by_head: deltas(db, runA, runB, 'head'),
  }
}
