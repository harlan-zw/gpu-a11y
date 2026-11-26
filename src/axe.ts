import type { DomElementLike } from './dom.ts'
import type { AuditOptions, SemanticModel } from './types.ts'
import { auditWithModel } from './auditor.ts'
import { extractFromDocument } from './dom.ts'

export interface AxeCheckSpec {
  id: string
  evaluate: (node: DomElementLike) => boolean
  metadata: {
    impact: 'minor' | 'moderate' | 'serious' | 'critical'
    messages: {
      pass: string
      fail: string
    }
  }
}

export interface AxeRuleSpec {
  id: string
  selector: string
  any: string[]
  tags: string[]
  metadata: {
    description: string
    help: string
  }
}

export interface AxeSpec {
  checks: AxeCheckSpec[]
  rules: AxeRuleSpec[]
}

/** Build an axe-core Spec (`axe.configure(createAxeSpec({ model }))`) that adds semantic accName checks. */
export function createAxeSpec(options?: AuditOptions & { model?: SemanticModel }): AxeSpec {
  const checkId = 'gpu-a11y-semantic-name-check'

  return {
    checks: [
      {
        id: checkId,
        evaluate(node: DomElementLike): boolean {
          const items = extractFromDocument({
            querySelectorAll(sel: string) {
              if (sel === 'label[for]')
                return []
              return [node]
            },
          })
          if (items.length === 0)
            return true
          const outcome = auditWithModel(items[0], options?.model, options)
          return outcome.status !== 'fail'
        },
        metadata: {
          impact: 'moderate',
          messages: {
            pass: 'Accessible name is meaningful in its surrounding context',
            fail: 'Accessible name is generic, redundant, a filename, or describes icon appearance instead of function',
          },
        },
      },
    ],
    rules: [
      {
        id: 'gpu-a11y-semantic-name',
        selector: 'img[alt], svg[role="img"], a, button, [role="link"], [role="button"], h1, h2, h3, h4, h5, h6, input:not([type="hidden"])',
        any: [checkId],
        tags: ['best-practice', 'wcag2a', 'gpu-a11y'],
        metadata: {
          description: 'Ensures accessible names describe purpose and add non-redundant context',
          help: 'Accessible names should be meaningful and functional',
        },
      },
    ],
  }
}
