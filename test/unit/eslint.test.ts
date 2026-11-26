import { RuleTester } from 'eslint'
import { describe, expect, it } from 'vitest'
import * as vueParser from 'vue-eslint-parser'
import eslintPlugin from '../../src/eslint.ts'
import oxlintPlugin from '../../src/oxlint.ts'

describe('gpu-a11y/eslint JSX', () => {
  const tester = new RuleTester({
    languageOptions: {
      ecmaVersion: 2022,
      sourceType: 'module',
      parserOptions: { ecmaFeatures: { jsx: true } },
    },
  })

  tester.run('semantic-accname', eslintPlugin.rules['semantic-accname'] as any, {
    valid: [
      { code: '<a href="/"><img src="/logo.svg" alt="Banner Health" /></a>' },
      { code: '<img src="/divider.svg" alt="" />' },
      { code: '<button aria-label="Delete invoice" />' },
      { code: '<img src={dynamicSrc} alt={dynamicAlt} />' },
    ],
    invalid: [
      {
        code: '<button><img src="/search.svg" alt="magnifying glass icon" /></button>',
        errors: [{ messageId: 'semanticDefect' }],
      },
      {
        code: '<img src="/a.jpg" alt="IMG_0421.jpg" />',
        errors: [{ messageId: 'semanticDefect' }],
      },
      {
        code: '<figure><img src="/c.png" alt="Quarterly revenue" /><figcaption>Quarterly revenue</figcaption></figure>',
        errors: [{ messageId: 'semanticDefect' }],
      },
    ],
  })
})

describe('gpu-a11y/eslint Vue SFC', () => {
  const tester = new RuleTester({
    languageOptions: {
      parser: vueParser as any,
      ecmaVersion: 2022,
      sourceType: 'module',
    },
  })

  tester.run('semantic-accname-vue', eslintPlugin.rules['semantic-accname'] as any, {
    valid: [
      { code: '<template><NuxtLink to="/"><NuxtImg src="/logo.svg" alt="Banner Health" /></NuxtLink></template>' },
      { code: '<template><NuxtLink to="/" aria-label="Harlan Wilton, home"><span aria-hidden="true">hw</span></NuxtLink></template>' },
      { code: '<template><a :href="url"><span>@{{ user.login }}</span></a></template>' },
      { code: '<template><ULink to="https://github.com/cloudflare/web-bot-auth">web-bot-auth</ULink></template>' },
      { code: '<template><img src="/spacer.svg" alt="" /></template>' },
    ],
    invalid: [
      {
        code: '<template><UButton><img src="/search.svg" alt="magnifying glass icon" /></UButton></template>',
        errors: [{ messageId: 'semanticDefect' }],
      },
      {
        code: '<template><figure><img alt="Annual revenue" /><figcaption>Annual revenue</figcaption></figure></template>',
        errors: [{ messageId: 'semanticDefect' }],
      },
    ],
  })
})

describe('gpu-a11y/oxlint', () => {
  it('runs cleanly when parserServices is an empty object', () => {
    const reports: unknown[] = []
    const visitor = oxlintPlugin.rules['semantic-accname'].create({
      options: [],
      sourceCode: { parserServices: {} },
      report: item => reports.push(item),
    })

    expect(typeof visitor.JSXOpeningElement).toBe('function')
    visitor.JSXOpeningElement({
      type: 'JSXOpeningElement',
      name: { type: 'JSXIdentifier', name: 'img' },
      attributes: [
        {
          type: 'JSXAttribute',
          name: { type: 'JSXIdentifier', name: 'alt' },
          value: { type: 'Literal', value: 'DSC_0042.JPG' },
        },
      ],
    })

    expect(reports.length).toBe(1)
  })
})
