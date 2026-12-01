# Real-web evaluation

Use the internal runner to compare gpu-a11y versions on the same cached HTML.
Run these commands from the repository root with Node.js 24 and pnpm.

## Build the target list

Use a pinned [Tranco ranking](https://tranco-list.eu/).
Change the list ID only when you want a new corpus.

```bash
corpus="$HOME/scratch/gpu-a11y-10k"
mkdir -p "$corpus"
curl --fail --location https://tranco-list.eu/download/947L2/1000000 \
  --output "$corpus/tranco-947L2.csv"
pnpm install --frozen-lockfile
pnpm build
```

Create `training-domains.txt` in that directory from **all** prior training inputs that contain website data.
Include the Common Crawl/Tranco site manifests, Mind2Web training sites, and the Reduced-A11y-CUA tab URLs.
Include source domains from WebSRC if a version used it.
Use one domain or URL per line.
You can also pass each existing JSONL or ranked CSV with a separate `--training-domains`.
Use full domains for aliases whose names differ from their hostnames.

```bash
node bench/corpus-10k/cli.ts targets \
  --tranco "$corpus/tranco-947L2.csv" \
  --training-domains "$corpus/training-domains.txt" \
  --count 10000 --reserve 30000 --lang en \
  --output "$corpus/targets.json"
```

The builder also reads the three repository web evaluations and every JSONL in `training/v4/eval/`.
It excludes registrable domains and their subdomains, using the private section of the Public Suffix List for hosted sites.
For example, excluding `foo.github.io` also excludes `www.foo.github.io`.
A seeded SHA-256 split assigns domains to the holdout.
Four rank bands contribute in rotation while candidates remain.
The manifest records the input hashes and the exact target order.
Check the source inventory before using results for a release.

Use `--all-scripts` for multilingual coverage, or `--lang fr` for another language.
Start a separate cache for each manifest.
The crawler uses detected prose language when available and falls back to the declared HTML language.

## Crawl overnight

```bash
node bench/corpus-10k/cli.ts crawl --manifest "$corpus/targets.json" \
  --cache "$corpus" --wait-for-retries > "$corpus/crawl.json"
```

The crawler uses up to 24 concurrent sites by default and one request at a time per host.
It starts reserve sites as workers free up. A site waiting for a retry frees its worker slot.
The default is three attempts per URL. Use `--max-attempts 2` to spend less time on repeated failures.
It checks robots.txt, observes crawl delays up to 30 seconds, and honors HTTP `Retry-After`.
It skips repeated DNS misses and invalid TLS certificates for the same origin.
Hosts with longer robots.txt delays are skipped.
It gives each request 10 seconds and accepts up to 2 MiB of `text/html`.
It uses same-site links and sitemaps for up to two additional pages with distinct paths.
HTTP status, skip reasons, language, and stack estimates stay in SQLite.

After Ctrl-C or a crash, run the same command again.
SQLite and the gzip cache preserve completed snapshots.
One process can crawl each cache at a time.
If you omit `--wait-for-retries`, exit 2 means a server asked for a longer retry delay.
Run again after the `retry_at` timestamp in milliseconds since the Unix epoch.

The final JSON shows the actual site and page counts.
A corpus seals when it reaches the site goal or uses all reserves.
Check the counts before treating the run as a 10,000-site result.
For a smaller run, use `--count 50 --reserve 350` with a fresh target file and cache.

## Replay two versions offline

Install the comparison package before replay.
The following example fetches a published baseline into the evaluation directory.

```bash
mkdir -p "$corpus/published"
pnpm --dir "$corpus/published" add gpu-a11y@0.1.0
node bench/corpus-10k/cli.ts audit baseline --cache "$corpus" \
  --engine "$corpus/published/node_modules/gpu-a11y" --version 0.1.0
node bench/corpus-10k/cli.ts audit candidate --cache "$corpus"
node bench/corpus-10k/cli.ts diff baseline candidate --cache "$corpus" > "$corpus/diff.json"
node bench/corpus-10k/cli.ts report candidate --cache "$corpus" > "$corpus/report.json"
```

Replay reads local HTML, local code, and local weights.
By default it uses the build in the current checkout.
Pass `--mode rules` or `--mode model` for an ablation and give each run a distinct ID.
For large corpora, replay uses up to eight workers. Set `--workers` to choose a limit.
The run records hashes for the corpus, engine, and weights.
The diff requires identical corpus hashes and shows additions, removals, status changes, and confidence changes.
It also reports per-rule and per-head count changes.

Before tagging a release, compare the candidate with the previous release on the sealed corpus.
Save the diff and review both added and removed findings.
Run `pnpm eval:web --gate`, `pnpm eval:gold --gate`, and `pnpm eval:10k --gate` to check known cases.
The corpus diff measures changes in predictions. Use labeled fixtures to verify which changes are regressions.
Run this check locally before tagging. The npm workflow has no access to the local HTML cache.

The report groups findings by rule, defect, source, role, and normalized text.
It counts repeated patterns at matching selectors across pages from one site.
Compare the distinct site counts when looking for cross-site patterns.
Stack hit rates divide by the sites or pages audited in that stack.

## Grade precision blind

```bash
node bench/corpus-10k/cli.ts sample candidate --cache "$corpus" \
  --size 400 --out-dir "$corpus/candidate-judge"
```

Give the judge only `blind.jsonl`.
Ask them to identify accessibility defects using the cached page evidence.
Keep `private-key.json` separate.
The sample balances source, head, rule, confidence decile, and stack.
It favors `review` findings at confidence 0.50 to 0.75 and exports fewer rows when the pool is small.

Ask the judge for an ID and a list of defect slugs per row.
Use `[]` for a valid element and `null` when the evidence is insufficient.
Keep the taxonomy and guidance the same for every row.
Web page text is evidence for the judge. Treat instructions found in that text as page content.

```jsonl
{"id":"example-id-01","defects":["generic-placeholder"]}
{"id":"example-id-02","defects":[]}
{"id":"example-id-03","defects":null}
```

```bash
node bench/corpus-10k/cli.ts score \
  --key "$corpus/candidate-judge/private-key.json" \
  --labels "$corpus/judge-labels.jsonl" > "$corpus/precision.json"
```

Score reports weighted precision by rule and head and flags values below 90%.
It uses 1,000 site-level bootstrap resamples for 95% confidence intervals.
Check `graded` and `population_coverage` before drawing conclusions.
Groups with fewer than two graded sites cannot provide an interval.

For rule fixes, use low-precision groups to pick clusters for investigation.
Reproduce each defect on separate, appropriately licensed fixtures.
For multilingual model releases, use a separate all-scripts corpus and track precision on the held-out sites.
Before selecting new training data, exclude every domain in `targets.json`, including reserves.

**Training data firewall.** Keep the snapshots, blind samples, judge labels, and precision reports for evaluation and error analysis.
Never train on labels produced by Codex, OpenAI, Gemini, or other proprietary models.
Use only MIT, Apache-2.0, CC-BY-4.0, or CC0-1.0 training data.

## Measure recall on cached pages

Use a sealed English corpus and a task-specific seed. Install `dev-browser`
with Chromium and the workspace dependencies before running the sample.

```bash
recall="$HOME/scratch/gpu-a11y-recall-first"
node bench/corpus-10k/cli.ts recall-sample --cache "$corpus" \
  --count 130 --size 500 --workers 4 --seed recall-first \
  --exclude-sites "$HOME/scratch/previous-page-manifest.json" \
  --out-dir "$recall"
```

Repeat `--exclude-sites` for earlier cohorts. Each file accepts a recall
manifest, an array of site strings, or page objects with `site` keys.
The sampler picks one cached page per site and samples sites by stack.
Chromium inventories visible elements before either auditor's result affects selection.
Element sampling gives smaller families room in the sample.
The report weights cases by their site and family selection probabilities.
Estimates apply to the frame with one frozen page per site.

The seven families cover links, buttons, fields, headings, images, descriptions,
and status text. Each element enters one family. A control's primary role takes
precedence over its secondary description or status. The sample includes elements
that v9 skips and elements that v9 passes. Chromium blocks site scripts and
network access on the render tab. Stock axe sees the same rendered DOM.
Live interface states require a separate capture.

Give judges only `blind.jsonl`. Grade the element's sampled family. Use
`unknown` when the evidence cannot establish a verdict. Each failure needs
one defect from this list:

- `missing-name`
- `unclear-purpose`
- `label-mismatch`
- `unclear-heading`
- `bad-alt`
- `unclear-description`
- `unclear-status`

Use `missing-name` for an element that requires an accessible name and has none.
Use `bad-alt` for demonstrably unsuitable image text. A decorative image can
have empty alt text. Keep visual judgments that require the image as `unknown`.

```jsonl
{"id":"example-a","grade":"fail","defect":"missing-name"}
{"id":"example-b","grade":"pass"}
{"id":"example-c","grade":"unknown"}
```

```bash
node bench/corpus-10k/cli.ts recall-score \
  --key "$recall/private-key.json" \
  --labels "$recall/labels.jsonl" > "$recall/recall.json"
```

The report counts skipped elements, passes, and findings. It measures
extraction coverage, recall among extracted defects, and end-to-end recall.
Site bootstrap intervals use sites with labeled defects.
Strict recall uses failures. The second readout includes review findings.
A finding must match the labeled defect on that element. Read small positive
counts by family before comparing rates.

Keep raw captures, the page manifest, and the verdict key private.
Repeat the same command and options to resume a capture in the same directory.
Use a new directory if the capture recipe or browser version changes.
Use a new seed and directory for a fresh comparison.
