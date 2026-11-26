import { ariaDescriptionRule, ariaLabelRule, ariaLiveRule, semanticAccNameRule } from './eslint-core.ts'

export { ariaDescriptionRule, ariaLabelRule, ariaLiveRule, semanticAccNameRule } from './eslint-core.ts'
export type { SemanticAccNameRuleOptions } from './eslint-core.ts'

/**
 * Oxlint JS plugin (`jsPlugins: ['gpu-a11y/oxlint']`).
 * Works on JSX/TSX/JS/TS files; skips Vue template visitor safely when parserServices is empty.
 */
export const oxlintPlugin = {
  meta: {
    name: 'gpu-a11y',
  },
  rules: {
    'semantic-accname': semanticAccNameRule,
    'aria-label': ariaLabelRule,
    'aria-description': ariaDescriptionRule,
    'aria-live': ariaLiveRule,
  },
}

export default oxlintPlugin
