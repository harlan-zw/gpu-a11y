import type { CdpAxNode } from '../../src/chrome.ts'
import { Linter } from 'eslint'
import { describe, expect, it } from 'vitest'
import * as vueParser from 'vue-eslint-parser'
import { extractFromAxTreeNodes } from '../../src/chrome.ts'
import { createDeepAuditor, serializeAccNameForDeep } from '../../src/deep.ts'
import eslintPlugin from '../../src/eslint.ts'
import {
  auditAccName,
  auditAriaDescription,
  auditAriaLabel,
  auditAriaLive,
  auditHtml,
  extractAllFromHtml,
} from '../../src/index.ts'

describe('modular per-check lite specialists, HTML wiring, ESLint, Chrome AXTree, and deep cascade', () => {
  it('audits all 4 specialists with high precision and catches 1-word status, slot contradictions, and multilingual generic links', () => {
    // aria-live: 1-word context-free status + assertive abuse vs clean
    expect(auditAriaLive({ text: 'Done', politeness: 'polite', role: 'status' }).status).toBe('fail')
    expect(auditAriaLive({ text: 'Updated.', politeness: 'polite', role: 'status' }).status).toBe('fail')
    expect(auditAriaLive({ text: 'Copied to clipboard', politeness: 'assertive', role: 'alert' }).status).toBe('fail')
    expect(auditAriaLive({ text: 'Annotations unavailable', politeness: 'assertive', role: 'alert' }).status).toBe('pass')
    expect(auditAriaLive({ text: '3 invoices exported to CSV.', politeness: 'polite', role: 'status' }).status).toBe('pass')

    // aria-label: typed slot contradictions + role echo + meaningless dialog vs clean
    expect(auditAriaLabel({ role: 'input', ariaLabel: 'Phone number', placeholderOrHeading: '123 Main Street' }).status).toBe('fail')
    expect(auditAriaLabel({ role: 'input', ariaLabel: 'First name', placeholderOrHeading: 'YYYY-MM-DD' }).status).toBe('fail')
    expect(auditAriaLabel({ role: 'input', ariaLabel: 'Tax ID', placeholderOrHeading: 'Search products' }).status).toBe('fail')
    expect(auditAriaLabel({ role: 'nav', ariaLabel: 'Main navigation' }).status).toBe('fail')
    expect(auditAriaLabel({ role: 'dialog', ariaLabel: 'Overlay' }).status).toBe('fail')
    expect(auditAriaLabel({ role: 'input', ariaLabel: 'Search purchases', placeholderOrHeading: 'Search email, name, or user' }).status).toBe('pass')
    expect(auditAriaLabel({ role: 'button', ariaLabel: 'Radio button group' }).status).not.toBe('fail')

    // aria-description: vague filler & exact echo vs helpful hint
    expect(auditAriaDescription({ description: 'Invalid input', fieldLabel: 'Email address' }).status).toBe('fail')
    expect(auditAriaDescription({ description: 'An error has occurred', fieldLabel: 'Domain' }).status).toBe('fail')
    expect(auditAriaDescription({ description: 'Unable to process', fieldLabel: 'License key' }).status).toBe('fail')
    expect(auditAriaDescription({ description: 'Email address', fieldLabel: 'Email address' }).status).toBe('fail')
    expect(auditAriaDescription({ description: 'Type in a search query', fieldLabel: 'Search query' }).status).toBe('fail')
    expect(auditAriaDescription({ description: 'Here is where you put your password', fieldLabel: 'Password' }).status).toBe('fail')
    expect(auditAriaDescription({ description: 'Used only for billing receipts.', fieldLabel: 'Email address' }).status).toBe('pass')

    // accname: WCAG 2.5.3 word-boundary Label-in-Name, input slot mismatch, whitespace-only alt, and multilingual links
    expect(auditAccName({ role: 'button', accName: 'Discover Italy', context: { visibleLabel: 'Discover It' } }).status).toBe('fail')
    expect(auditAccName({ role: 'button', accName: 'Download the specification', context: { visibleLabel: 'Download specification' } }).status).toBe('fail')
    expect(auditAccName({ role: 'button', accName: '1a', context: { visibleLabel: '1' } }).status).toBe('fail')
    expect(auditAccName({ role: 'button', accName: 'Hello ← world', context: { visibleLabel: 'Hello\u00AD +-|\u00AD▼' } }).status).toBe('pass')
    expect(auditAccName({ role: 'input', accName: 'Date', context: { urlHint: 'fname' } }).status).toBe('fail')
    expect(auditAccName({ role: 'input', accName: 'First Name::', context: { urlHint: 'shipping-street' } }).status).toBe('fail')
    expect(auditAccName({ role: 'img', accName: ' ' }).status).toBe('fail')
    expect(auditAccName({ role: 'link', accName: 'cliquez ici', context: { urlHint: '/offre' } }).status).toBe('fail')
    expect(auditAccName({ role: 'link', accName: '詳細はこちら', context: { urlHint: '/detail' } }).status).toBe('fail')
    expect(auditAccName({ role: 'img', accName: '94251e110d24a4c2b6e6ce76e7203374' }).status).toBe('fail')
    expect(auditAccName({ role: 'button', accName: 'Continue' }).status).toBe('pass')
    expect(auditAccName({ role: 'button', accName: 'Details' }).status).toBe('pass')
  })

  it('extracts and audits all 4 checks plus table headers from HTML via auditHtml', () => {
    const html = `
      <html lang="en">
        <body>
          <nav aria-label="Main navigation"><a href="/pricing">Pricing</a></nav>
          <dialog aria-label="Modal"><h2>Settings</h2></dialog>
          <form>
            <label for="phone">Phone number</label>
            <input id="phone" aria-label="Phone number" placeholder="123 Main Street" aria-describedby="phone-err">
            <p id="phone-err">Invalid input</p>
          </form>
          <div role="status" aria-live="polite">Done</div>
          <table>
            <thead><tr><th>User</th><th>Actions</th></tr></thead>
            <tbody><tr><th>Alice Smith</th><td><a href="/users/1/edit">Edit profile</a></td></tr></tbody>
          </table>
        </body>
      </html>
    `
    const extracted = extractAllFromHtml(html)
    expect(extracted.ariaLabels.length).toBeGreaterThanOrEqual(3)
    expect(extracted.ariaDescriptions).toHaveLength(1)
    expect(extracted.ariaLives).toHaveLength(1)
    const editLink = extracted.accNames.find(n => n.accName === 'Edit profile')
    expect(editLink?.context.tableHeaders).toContain('Alice Smith')
    expect(editLink?.context.tableHeaders).toContain('Actions')

    const report = auditHtml(html)
    const failedHeads = new Set(report.findings.filter(f => f.outcome.status === 'fail').map(f => f.head))
    expect(failedHeads.has('aria-label')).toBe(true)
    expect(failedHeads.has('aria-description')).toBe(true)
    expect(failedHeads.has('aria-live')).toBe(true)

    // Filtering checks works cleanly per-head
    const liveOnly = auditHtml(html, { checks: ['aria-live'] })
    expect(liveOnly.entries.every(e => e.head === 'aria-live')).toBe(true)
    expect(liveOnly.failed).toBe(1)
  })

  it('runs all 4 independent ESLint rules on JSX and Vue templates', () => {
    const linter = new Linter({ configType: 'flat' })
    const jsxConfig = [
      {
        files: ['**/*.jsx'],
        languageOptions: { parserOptions: { ecmaFeatures: { jsx: true } } },
        ...eslintPlugin.configs.recommended,
      },
    ]

    const jsxMsgs = linter.verify(
      `export function App() {
        return (
          <div>
            <nav aria-label="Main navigation" />
            <input aria-label="Phone number" placeholder="123 Main Street" aria-description="Invalid input" />
            <div role="status" aria-live="polite">Done</div>
            <img src="/a.jpg" alt="IMG_20250912.jpg" />
          </div>
        )
      }`,
      jsxConfig,
      { filename: 'App.jsx' },
    )

    const ruleIds = new Set(jsxMsgs.map(m => m.ruleId))
    expect(ruleIds.has('gpu-a11y/aria-label')).toBe(true)
    expect(ruleIds.has('gpu-a11y/aria-description')).toBe(true)
    expect(ruleIds.has('gpu-a11y/aria-live')).toBe(true)
    expect(ruleIds.has('gpu-a11y/semantic-accname')).toBe(true)

    const vueConfig = [
      {
        files: ['**/*.vue'],
        languageOptions: { parser: vueParser },
        ...eslintPlugin.configs.recommended,
      },
    ]
    const vueMsgs = linter.verify(
      `<template>
        <nav aria-label="Footer navigation menu" />
        <div role="alert" aria-live="assertive">Copied to clipboard</div>
        <UAlert role="alert" title="Navigation unavailable" description="Retry to restore navigation."><UButton>Retry</UButton></UAlert>
        <NuxtLink to="/page.md" aria-label="View as Markdown">
          <span class="sm:hidden">Markdown</span>
          <span class="hidden sm:inline">View as Markdown</span>
        </NuxtLink>
      </template>`,
      vueConfig,
      { filename: 'Comp.vue' },
    )
    const vueRules = new Set(vueMsgs.map(m => m.ruleId))
    expect(vueRules.has('gpu-a11y/aria-label')).toBe(true)
    expect(vueRules.has('gpu-a11y/aria-live')).toBe(true)
    // Responsive Tailwind hidden-toggle spans must NOT falsely trigger WCAG 2.5.3 Label-in-Name
    expect(vueRules.has('gpu-a11y/semantic-accname')).toBe(false)
    // UAlert with title/description props and an outage message must NOT be flagged as context-free "Retry"
    expect(vueMsgs.filter(m => m.ruleId === 'gpu-a11y/aria-live')).toHaveLength(1)
  })

  it('extracts structured context and all 4 heads from Chrome CDP Accessibility.getFullAXTree nodes', () => {
    const nodes: CdpAxNode[] = [
      { nodeId: '1', role: { value: 'RootWebArea' }, childIds: ['2', '3', '10'], backendDOMNodeId: 1 },
      {
        nodeId: '2',
        parentId: '1',
        role: { value: 'navigation' },
        name: {
          value: 'Main navigation',
          sources: [{ type: 'attribute', attribute: 'aria-label', attributeValue: { value: 'Main navigation' } }],
        },
        backendDOMNodeId: 2,
      },
      {
        nodeId: '3',
        parentId: '1',
        role: { value: 'table' },
        childIds: ['4', '5'],
      },
      { nodeId: '4', parentId: '3', role: { value: 'row' }, childIds: ['6', '7'] },
      { nodeId: '6', parentId: '4', role: { value: 'columnheader' }, name: { value: 'Member' } },
      { nodeId: '7', parentId: '4', role: { value: 'columnheader' }, name: { value: 'Action' } },
      { nodeId: '5', parentId: '3', role: { value: 'row' }, childIds: ['8', '9'] },
      { nodeId: '8', parentId: '5', role: { value: 'rowheader' }, name: { value: 'Alice Smith' } },
      { nodeId: '9', parentId: '5', role: { value: 'cell' }, childIds: ['11'] },
      { nodeId: '11', parentId: '9', role: { value: 'link' }, name: { value: 'Edit' }, backendDOMNodeId: 11 },
      {
        nodeId: '10',
        parentId: '1',
        role: { value: 'status' },
        name: { value: 'Done' },
        properties: [{ name: 'live', value: { value: 'polite' } }],
        backendDOMNodeId: 10,
      },
    ]

    const domAttrs = new Map([
      [1, { tag: 'html', lang: 'en', selector: 'html' }],
      [2, { tag: 'nav', selector: 'nav.top' }],
      [11, { tag: 'a', href: '/users/1/edit', selector: 'a.edit-btn' }],
      [10, { tag: 'div', selector: 'div.toast' }],
    ])

    const batch = extractFromAxTreeNodes(nodes, domAttrs)
    expect(batch.ariaLabels[0]).toMatchObject({ role: 'nav', ariaLabel: 'Main navigation' })
    expect(batch.ariaLives[0]).toMatchObject({ text: 'Done', politeness: 'polite' })
    const link = batch.accNames.find(n => n.accName === 'Edit')
    expect(link?.context.tableHeaders).toBe('Alice Smith | Action')
    expect(link?.context.urlHint).toBe('/users/1/edit')
    expect(link?.context.lang).toBe('en')
  })

  it('cascades unresolved accname items to Tier-2 deep scorer while keeping solved lite specialists fast', async () => {
    const seenPrompts: string[] = []
    const deep = await createDeepAuditor({
      device: 'cpu',
      failThreshold: 0.5,
      accNameScorer: async (texts) => {
        seenPrompts.push(...texts)
        return texts.map(t => ({
          failProb: t.includes('[NAME] Workshop') ? 0.91 : 0.04,
          defect: 'ambiguous-in-context',
        }))
      },
    })

    const prompt = serializeAccNameForDeep({
      role: 'link',
      accName: 'Workshop',
      context: { enclosingText: 'The W3C held a workshop', tableHeaders: 'Alice | Action', urlHint: '/w3c', duplicateCount: 3, lang: 'en' },
    })
    expect(prompt).toContain('[ROLE] link')
    expect(prompt).toContain('[NAME] Workshop')
    expect(prompt).toContain('[TBL] Alice | Action')
    expect(prompt).toContain('[DUP] 3')

    const report = await deep.auditHtml(`
      <a href="/w3c">Workshop</a>
      <a href="/img">IMG_9999.jpg</a>
      <div role="status" aria-live="polite">Done</div>
    `)

    // IMG_9999.jpg is caught by Layer 1 rule so it should NOT hit deep scorer; Workshop SHOULD hit deep scorer.
    expect(seenPrompts.some(p => p.includes('[NAME] Workshop'))).toBe(true)
    expect(seenPrompts.some(p => p.includes('[NAME] IMG_9999.jpg'))).toBe(false)
    expect(report.failed).toBe(3)
  })
})
