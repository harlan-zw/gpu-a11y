import type { SemanticAccNameRuleOptions } from './eslint-core.ts'
import { semanticAccNameRule } from './eslint-core.ts'

export { semanticAccNameRule } from './eslint-core.ts'
export type { SemanticAccNameRuleOptions } from './eslint-core.ts'

export const plugin = {
  meta: {
    name: 'gpu-a11y',
    version: '0.0.0',
  },
  rules: {
    'semantic-accname': semanticAccNameRule,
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
    'gpu-a11y/semantic-accname': ['warn', { failThreshold: 0.85, includeReview: false }],
  },
}

plugin.configs.strict = {
  plugins: {
    'gpu-a11y': plugin,
  },
  rules: {
    'gpu-a11y/semantic-accname': ['error', { failThreshold: 0.85, includeReview: true }],
  },
}

/** Create an ESLint 9+ flat config entry for gpu-a11y. */
export function gpuA11yEslint(options?: { severity?: 'warn' | 'error' } & SemanticAccNameRuleOptions): Record<string, unknown> {
  const { severity = 'warn', ...ruleOpts } = options ?? {}
  return {
    plugins: {
      'gpu-a11y': plugin,
    },
    rules: {
      'gpu-a11y/semantic-accname': [severity, ruleOpts],
    },
  }
}

export default plugin
