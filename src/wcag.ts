import type { DefectClass, WcagReference } from './types.ts'

const WCAG_BASE = 'https://www.w3.org/WAI/WCAG22/Understanding/'
const APG_NAMES = 'https://www.w3.org/WAI/ARIA/apg/practices/names-and-descriptions/'
const WAI_DECORATIVE = 'https://www.w3.org/WAI/tutorials/images/decorative/'

const REF_SC_1_1_1: WcagReference = {
  sc: '1.1.1',
  title: 'Non-text Content',
  level: 'A',
  url: `${WCAG_BASE}non-text-content.html`,
}

const REF_SC_2_4_2: WcagReference = {
  sc: '2.4.2',
  title: 'Page Titled',
  level: 'A',
  url: `${WCAG_BASE}page-titled.html`,
}

const REF_SC_2_4_4: WcagReference = {
  sc: '2.4.4',
  title: 'Link Purpose (In Context)',
  level: 'A',
  url: `${WCAG_BASE}link-purpose-in-context.html`,
}

const REF_SC_2_4_6: WcagReference = {
  sc: '2.4.6',
  title: 'Headings and Labels',
  level: 'AA',
  url: `${WCAG_BASE}headings-and-labels.html`,
}

const REF_SC_2_5_3: WcagReference = {
  sc: '2.5.3',
  title: 'Label in Name',
  level: 'A',
  url: `${WCAG_BASE}label-in-name.html`,
}

const REF_SC_3_1_1: WcagReference = {
  sc: '3.1.1',
  title: 'Language of Page',
  level: 'A',
  url: `${WCAG_BASE}language-of-page.html`,
}

const REF_SC_3_3_1: WcagReference = {
  sc: '3.3.1',
  title: 'Error Identification',
  level: 'A',
  url: `${WCAG_BASE}error-identification.html`,
}

const REF_SC_4_1_2: WcagReference = {
  sc: '4.1.2',
  title: 'Name, Role, Value',
  level: 'A',
  url: `${WCAG_BASE}name-role-value.html`,
}

const REF_SC_4_1_3: WcagReference = {
  sc: '4.1.3',
  title: 'Status Messages',
  level: 'AA',
  url: `${WCAG_BASE}status-messages.html`,
}

const REF_APG_NAMING: WcagReference = {
  title: 'WAI-ARIA APG: Names and Descriptions',
  level: 'best-practice',
  url: APG_NAMES,
}

const REF_WAI_DECORATIVE: WcagReference = {
  title: 'W3C WAI Decorative Images',
  level: 'best-practice',
  url: WAI_DECORATIVE,
}

const BY_RULE_ID: Record<string, WcagReference> = {
  'gpu-a11y/label-in-name': REF_SC_2_5_3,
  'gpu-a11y/duplicate-interactive': REF_SC_2_4_4,
  'gpu-a11y/generic-interactive': REF_SC_2_4_4,
  'gpu-a11y/link-destination-mismatch': REF_SC_2_4_4,
  'gpu-a11y/link-href-contradiction': REF_SC_2_4_4,
  'gpu-a11y/bare-stat-link': REF_SC_2_4_4,
  'gpu-a11y/duplicate-input-label': REF_SC_2_4_6,
  'gpu-a11y/input-slot-mismatch': REF_SC_2_4_6,
  'gpu-a11y/generic-label': REF_SC_2_4_6,
  'gpu-a11y/blank-alt': REF_SC_1_1_1,
  'gpu-a11y/filename': REF_SC_1_1_1,
  'gpu-a11y/code-id': REF_SC_1_1_1,
  'gpu-a11y/template-leak': REF_SC_1_1_1,
  'gpu-a11y/symbols': REF_SC_1_1_1,
  'gpu-a11y/symbols-only': REF_SC_1_1_1,
  'gpu-a11y/generic-alt': REF_SC_1_1_1,
  'gpu-a11y/visual-icon': REF_SC_1_1_1,
  'gpu-a11y/redundant-prefix': REF_WAI_DECORATIVE,
  'gpu-a11y/exact-redundant': REF_WAI_DECORATIVE,
  'gpu-a11y/token-redundant': REF_WAI_DECORATIVE,
  'gpu-a11y/ai-slop': REF_WAI_DECORATIVE,
  'gpu-a11y/verbose-button': REF_SC_2_4_6,
  'gpu-a11y/aria-label-meaningless': REF_SC_2_4_6,
  'gpu-a11y/aria-label-role-echo': REF_APG_NAMING,
  'gpu-a11y/aria-label-code-leak': REF_SC_4_1_2,
  'gpu-a11y/aria-label-contradiction': REF_SC_2_4_6,
  'gpu-a11y/aria-description-vague': REF_SC_3_3_1,
  'gpu-a11y/aria-description-echo': REF_APG_NAMING,
  'gpu-a11y/aria-live-context-free': REF_SC_4_1_3,
  'gpu-a11y/page-title-empty': REF_SC_2_4_2,
  'gpu-a11y/page-title-generic': REF_SC_2_4_2,
  'gpu-a11y/page-title-filename': REF_SC_2_4_2,
  'gpu-a11y/page-lang-mismatch': REF_SC_3_1_1,
}

const BY_DEFECT: Record<Exclude<DefectClass, 'ok'>, WcagReference> = {
  'filename-or-code': REF_SC_1_1_1,
  'generic-placeholder': REF_SC_1_1_1,
  'ambiguous-in-context': REF_SC_2_4_4,
  'redundant-with-context': REF_WAI_DECORATIVE,
  'visual-not-functional': REF_SC_1_1_1,
  'ai-slop-verbose': REF_WAI_DECORATIVE,
  'label-in-name-mismatch': REF_SC_2_5_3,
  'role-echo-in-label': REF_APG_NAMING,
  'meaningless-landmark-or-dialog': REF_SC_2_4_6,
  'label-placeholder-contradiction': REF_SC_2_4_6,
  'paraphrased-label-echo': REF_APG_NAMING,
  'vague-error-or-filler': REF_SC_3_3_1,
  'assertive-abuse': REF_APG_NAMING,
  'context-free-status': REF_SC_4_1_3,
}

/** Resolve the authoritative W3C WCAG 2.2 or WAI-ARIA reference for a `gpu-a11y` rule or defect. */
export function resolveWcagReference(ruleId: string, defect: Exclude<DefectClass, 'ok'>): WcagReference {
  return BY_RULE_ID[ruleId] ?? BY_DEFECT[defect]
}

/** Attach resolved W3C WCAG / WAI-ARIA metadata to a Flag outcome if not already present. */
export function attachWcag<T extends { _tag: string }>(outcome: T): T {
  if (outcome._tag !== 'Flag')
    return outcome
  const flag = outcome as unknown as { ruleId: string, defect: Exclude<DefectClass, 'ok'>, wcag?: WcagReference }
  if (flag.wcag)
    return outcome
  return { ...outcome, wcag: resolveWcagReference(flag.ruleId, flag.defect) }
}
