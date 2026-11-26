/**
 * Fetches approved, commercially permissible external third-party accessibility benchmarks
 * into eval/.cache/ (gitignored) so every model version is graded on non-synthetic third-party data.
 *
 * Licenses verified:
 * - w3c/aria-practices: W3C Software & Document License (76 conformant #ex1 widgets -> Zero-FPR control)
 * - VeduisWeb/wcag-2-2-html-fail-pass-pairs: CC-BY-4.0 (64 fail/pass pairs, 26 non-axe)
 * - NadeenAhmad/AccessGuruLLM: MIT / CC-BY-4.0 (55 semantic violations CSV)
 * - cogniumhq/a11y-benchmark: Apache-2.0 (catalog + ui-states + patterns)
 */
import { execFileSync } from 'node:child_process'
import { existsSync, mkdirSync, writeFileSync } from 'node:fs'
import { join, resolve } from 'node:path'

const CACHE_DIR = resolve(import.meta.dirname, '.cache')
mkdirSync(CACHE_DIR, { recursive: true })

async function fetchText(url: string): Promise<string> {
  const res = await fetch(url)
  if (!res.ok)
    throw new Error(`HTTP ${res.status} for ${url}`)
  return res.text()
}

function cloneShallow(repoUrl: string, targetDir: string, sparsePaths?: string[]): void {
  if (existsSync(targetDir)) {
    console.log(`  [cached] ${targetDir}`)
    return
  }
  if (sparsePaths?.length) {
    execFileSync('git', ['clone', '--depth', '1', '--filter=blob:none', '--sparse', repoUrl, targetDir], { stdio: 'inherit' })
    execFileSync('git', ['-C', targetDir, 'sparse-checkout', 'set', ...sparsePaths], { stdio: 'inherit' })
  }
  else {
    execFileSync('git', ['clone', '--depth', '1', repoUrl, targetDir], { stdio: 'inherit' })
  }
}

async function main(): Promise<void> {
  console.log('Syncing external third-party a11y benchmarks into eval/.cache/...')

  // 1. W3C ARIA Authoring Practices Guide (Zero-FPR negative control widgets)
  cloneShallow('https://github.com/w3c/aria-practices.git', join(CACHE_DIR, 'aria-practices'), ['content/patterns'])

  // 2. cogniumhq/a11y-benchmark (Apache-2.0)
  cloneShallow('https://github.com/cogniumhq/a11y-benchmark.git', join(CACHE_DIR, 'a11y-benchmark'))

  // 3. NadeenAhmad/AccessGuruLLM 55-case semantic violations CSV (MIT/CC-BY-4.0)
  const agPath = join(CACHE_DIR, 'accessguru_semantic_55.csv')
  if (!existsSync(agPath)) {
    const csv = await fetchText('https://raw.githubusercontent.com/NadeenAhmad/AccessGuruLLM/main/data/accessguru_dataset/accessguru_sampled_semantic_violations.csv')
    writeFileSync(agPath, csv, 'utf8')
    console.log(`  [saved] ${agPath} (${csv.length} bytes)`)
  }
  else {
    console.log(`  [cached] ${agPath}`)
  }

  // 4. VeduisWeb/wcag-2-2-html-fail-pass-pairs (CC-BY-4.0, 64 verified pairs)
  const veduisPath = join(CACHE_DIR, 'veduis_pairs.jsonl')
  if (!existsSync(veduisPath)) {
    const rows: unknown[] = []
    for (let off = 0; off < 100; off += 50) {
      const raw = await fetchText(`https://datasets-server.huggingface.co/rows?dataset=VeduisWeb/wcag-2-2-html-fail-pass-pairs&config=pairs&split=train&offset=${off}&length=50`)
      const parsed = JSON.parse(raw) as { rows?: Array<{ row: unknown }> }
      if (!parsed.rows?.length)
        break
      for (const item of parsed.rows)
        rows.push(item.row)
    }
    writeFileSync(veduisPath, `${rows.map(r => JSON.stringify(r)).join('\n')}\n`, 'utf8')
    console.log(`  [saved] ${veduisPath} (${rows.length} pairs)`)
  }
  else {
    console.log(`  [cached] ${veduisPath}`)
  }

  console.log('External benchmark sync complete.')
}

main().catch((err) => {
  console.error(err)
  process.exit(1)
})
