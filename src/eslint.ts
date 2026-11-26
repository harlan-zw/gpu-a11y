import type { SemanticAccNameRuleOptions } from './eslint-core.ts'
import { ariaDescriptionRule, ariaLabelRule, ariaLiveRule, semanticAccNameRule } from './eslint-core.ts'

export { ariaDescriptionRule, ariaLabelRule, ariaLiveRule, semanticAccNameRule } from './eslint-core.ts'
export type { SemanticAccNameRuleOptions } from './eslint-core.ts'

export const plugin = {
  meta: {
    name: 'gpu-a11y',
    version: '0.0.0',
  },
  rules: {
    'semantic-accname': semanticAccNameRule,
    'aria-label': ariaLabelRule,
    'aria-description': ariaDescriptionRule,
    'aria-live': ariaLiveRule,
  },
  configs: {} as {
    recommended: Record<string, unknown>
    strict: Record<string, unknown>
  },
}

plugin.configs.recommended = {
  plugins: {
    'gpu-a11y': plugin,
  },
  rules: {
    'gpu-a11y/semantic-accname': ['warn', { includeReview: false }],
    'gpu-a11y/aria-label': ['warn', { includeReview: false }],
    'gpu-a11y/aria-description': ['warn', { includeReview: false }],
    'gpu-a11y/aria-live': ['warn', { includeReview: false }],
  },
}

plugin.configs.strict = {
  plugins: {
    'gpu-a11y': plugin,
  },
  rules: {
    'gpu-a11y/semantic-accname': ['error', { includeReview: true }],
    'gpu-a11y/aria-label': ['error', { includeReview: true }],
    'gpu-a11y/aria-description': ['error', { includeReview: true }],
    'gpu-a11y/aria-live': ['error', { includeReview: true }],
  },
}

/** Create an ESLint 9+ flat config entry for gpu-a11y across all 4 semantic ARIA checks. */
export function gpuA11yEslint(options?: { severity?: 'warn' | 'error' } & SemanticAccNameRuleOptions): Record<string, unknown> {
  const { severity = 'warn', ...ruleOpts } = options ?? {}
  return {
    plugins: {
      'gpu-a11y': plugin,
    },
    rules: {
      'gpu-a11y/semantic-accname': [severity, ruleOpts],
      'gpu-a11y/aria-label': [severity, ruleOpts],
      'gpu-a11y/aria-description': [severity, ruleOpts],
      'gpu-a11y/aria-live': [severity, ruleOpts],
    },
  }
}

export default plugin
