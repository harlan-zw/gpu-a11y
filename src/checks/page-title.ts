import type { AuditOutcome } from '../types.ts'
import { normalizeText } from '../rules.ts'

const GENERIC_PAGE_TITLES = new Set([
  'home',
  'homepage',
  'home page',
  'index',
  'untitled',
  'untitled document',
  'untitled page',
  'document',
  'page',
  'new page',
  'new tab',
  'web page',
  'website',
  'welcome',
  'hello world',
  'my app',
  'my site',
  'my website',
  'react app',
  'create react app',
  'vite app',
  'vite + react',
  'vite + vue',
  'vite + ts',
  'vite + react + ts',
  'vite + vue + ts',
  'next.js app',
  'create next app',
  'nuxt app',
  'nuxt',
  'angular',
  'svelte app',
  'astro',
  'loading',
  'loading...',
  'app',
  'main',
  'default',
])

const RAW_FILE_TITLE_RE = /^\S+\.(?:html?|php|aspx?|jsp|jsx?|tsx?|vue|md)$/i
const JS_BRAND_TITLE_RE = /^(?:vue|nuxt|next|node|react|three|d3|chart|alpine|solid|p5|reveal|ember|express|nest|hono|elysia)\.js$/i
const RAW_URL_TITLE_RE = /^(?:https?:\/\/|www\.)\S+$/i
const TRAILING_PUNCT_RE = /[.!]+$/

/** Audit a document `<title>` for WCAG 2.4.2 Page Titled semantic quality (generic scaffold, raw filename, or URL). */
export function auditPageTitle(rawTitle: string): AuditOutcome {
  const title = normalizeText(rawTitle)
  if (!title) {
    return {
      _tag: 'Flag',
      status: 'fail',
      defect: 'generic-placeholder',
      confidence: 0.98,
      reason: 'Document title is empty (WCAG 2.4.2)',
      ruleId: 'gpu-a11y/page-title-empty',
      source: 'rule',
    }
  }

  const lower = title.replace(TRAILING_PUNCT_RE, '').trim().toLowerCase()
  if (GENERIC_PAGE_TITLES.has(lower)) {
    return {
      _tag: 'Flag',
      status: 'fail',
      defect: 'generic-placeholder',
      confidence: 0.96,
      reason: 'Document title uses a generic placeholder or framework scaffold name (WCAG 2.4.2)',
      ruleId: 'gpu-a11y/page-title-generic',
      source: 'rule',
    }
  }

  if ((RAW_FILE_TITLE_RE.test(title) && !JS_BRAND_TITLE_RE.test(title)) || RAW_URL_TITLE_RE.test(title)) {
    return {
      _tag: 'Flag',
      status: 'fail',
      defect: 'filename-or-code',
      confidence: 0.96,
      reason: 'Document title is a raw filename or URL instead of a descriptive page title (WCAG 2.4.2)',
      ruleId: 'gpu-a11y/page-title-filename',
      source: 'rule',
    }
  }

  return {
    _tag: 'Pass',
    status: 'pass',
    defect: 'ok',
    confidence: 0.9,
    reason: 'Document title is descriptive',
  }
}
