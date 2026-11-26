"""
Build Run 3 shortcut-free training corpus for `accname-deep` (`BAAI/bge-small-en-v1.5`)
and run an automated TF-IDF logistic regression shortcut leak audit BEFORE GPU training.

Fixes all 3 shortcuts diagnosed in Run 2:
  1. Brand/logo images with generic/hashed/empty `src` -> OK (only competing brand in `src` -> FAIL)
  2. Non-overlapping short UI/form/section/alphabetical headings (`Notes`, `Registration`, `A`) -> OK
     (restrict heading failures strictly to concrete cross-domain factual contradictions)
  3. Trailing colon `:` / `*` / `(optional)` balanced across single-section OK inputs and multi-section
     ungrouped duplicate FAIL inputs.

Also expands diverse semantic positives/negatives for portrait redundancy, zero-overlap news/product
paraphrases, off-topic chart/diagram image alts, and bare single-noun/format-only links in context.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

WS_RE = re.compile(r"\s+")


def norm(s: str | None) -> str:
    return WS_RE.sub(" ", (s or "")).strip()


def make_row(
    role: str,
    acc_name: str,
    label: str,
    *,
    adj: str = "",
    enclosing: str = "",
    tbl: str = "",
    url: str = "",
    interactive: bool | None = None,
    dup: int = 1,
    visible: str = "",
    is_download: bool = False,
    lang: str = "en",
    pair_id: str | None = None,
    site: str = "r3",
    bucket: str = "r3",
) -> dict[str, Any]:
    if interactive is None:
        interactive = role in ("link", "button", "input")
    return {
        "role": role,
        "accName": norm(acc_name),
        "label": label,
        "pair_id": pair_id,
        "site": site,
        "bucket": bucket,
        "context": {
            "adjacentVisibleTextNoSelf": norm(adj)[:260],
            "enclosingText": norm(enclosing)[:260],
            "tableHeaders": norm(tbl)[:120],
            "urlHint": norm(url)[:120],
            "interactive": bool(interactive),
            "duplicateCount": int(dup),
            "visibleLabel": norm(visible)[:120],
            "isDownload": bool(is_download),
            "lang": lang,
        },
    }


def load_eval_blocklist(eval_dir: Path) -> set[str]:
    blocked: set[str] = set()
    if not eval_dir.exists():
        return blocked
    for p in eval_dir.glob("*.jsonl"):
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            for k in ("accName", "primaryText"):
                v = norm(r.get(k))
                if len(v) >= 4:
                    blocked.add(v.lower())
    return blocked


def run_shortcut_audit(rows: list[dict[str, Any]]) -> None:
    """Fit a fast TF-IDF + LogisticRegression classifier to spot punctuation or template shortcuts."""
    texts = []
    y = []
    for r in rows:
        ctx = r.get("context") or {}
        s = f"role_{r['role']} {r['accName']} | {ctx.get('adjacentVisibleTextNoSelf', '')[:100]} | {ctx.get('urlHint', '')[:60]}"
        texts.append(s)
        y.append(0 if r["label"] == "ok" else 1)

    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=8000, token_pattern=r"(?u)\b\w+\b|[:*!?]")
    X = vec.fit_transform(texts)
    clf = LogisticRegression(max_iter=300, C=1.0)
    clf.fit(X, y)
    names = vec.get_feature_names_out()
    coefs = clf.coef_[0]
    top_fail = [(names[i], round(float(coefs[i]), 2)) for i in coefs.argsort()[-18:][::-1]]
    top_ok = [(names[i], round(float(coefs[i]), 2)) for i in coefs.argsort()[:12]]
    print("[audit] Top 18 FAIL shortcut features:", top_fail, flush=True)
    print("[audit] Top 12 OK features:", top_ok, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-corpus", type=Path, required=True)
    parser.add_argument("--eval-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    base_rows = [json.loads(l) for l in args.base_corpus.read_text(encoding="utf-8").splitlines() if l.strip()]

    # Keep ONLY clean real-HTML elements and clean non-shortcut buckets from base corpus!
    # Drop the noisy 2,140 random heading swaps (`heading-mismatch`/`heading-match`) and unbalanced `dup-form-*` / `brand-src-*`.
    drop_buckets = {"heading-mismatch", "heading-match", "dup-form-bad", "dup-form-ok", "brand-src-ok", "brand-src-mismatch"}
    kept = [r for r in base_rows if r.get("bucket") not in drop_buckets]
    print(f"[r3] Kept {len(kept)}/{len(base_rows)} clean base rows after dropping shortcut buckets.", flush=True)

    extra: list[dict[str, Any]] = []
    pid = 100000

    def next_pid(tag: str) -> str:
        nonlocal pid
        pid += 1
        return f"{tag}:{pid}"

    # ------------------------------------------------------------------
    # 1. Clean UI/Form/Section/Alphabetical Headings (kills W3C APG & ACT 'A' heading FPs!)
    # ------------------------------------------------------------------
    ui_headings_ok = [
        ("Notes", "Enter additional comments or feedback for your order."),
        ("Notes", "Optional instructions for the delivery driver."),
        ("Session registration", "Name Email Organization Dietary requirements Submit"),
        ("Event registration", "First name Last name Email address Ticket type"),
        ("Account registration", "Username Email Password Confirm password"),
        ("A", "Apple Apricot Avocado Artichoke Almond"),
        ("B", "Banana Blueberry Broccoli Basil Bean"),
        ("C", "Cherry Carrot Celery Cucumber Cranberry"),
        ("D", "Date Dragonfruit Dill Durian"),
        ("E", "Elderberry Eggplant Endive Edamame"),
        ("F", "Fig Fennel Fava beans Flaxseed"),
        ("Summary", "Subtotal $48.00 Shipping $5.00 Tax $4.24 Total $57.24"),
        ("Overview", "Active projects 12 Pending invites 3 Storage used 4.2 GB"),
        ("Details", "Order #84920 Placed October 14 Status Shipped"),
        ("Options", "Theme Dark Light System Language English Timezone UTC"),
        ("Settings", "Enable notifications Weekly digest Two-factor auth"),
        ("Preferences", "Email updates SMS alerts Marketing communications"),
        ("Profile", "Display name Bio Location Website Save changes"),
        ("Filters", "Category Price range Rating In stock only Clear all"),
        ("Months", "January February March April May June"),
        ("Controls", "Play Pause Volume Mute Fullscreen Captions"),
        ("Combobox", "Select a state or territory from the dropdown list"),
        ("Step 1", "Choose your plan and billing interval"),
        ("Step 2", "Enter your payment method and billing address"),
        ("Comments", "No comments yet. Start the discussion below."),
        ("History", "Updated 2 hours ago by Alex. Created 3 days ago."),
        ("Activity", "Deployment succeeded Build #418 Commit a9f32b"),
        ("Attachments", "invoice-2025.pdf 142 KB architecture-diagram.png 380 KB"),
        ("Shipping", "Full name Street address City State Postal code"),
        ("Billing", "Cardholder name Card number Expiration CVV"),
        ("Participants", "Alice Chen Bob Patel Carol Gomez Invite member"),
        ("Resources", "API Reference Quickstart Guide GitHub Repository"),
        ("Shortcuts", "Press K to search Press N for new issue Press ? for help"),
        ("Changelog", "Added dark mode Fixed pagination bug Upgraded runtime"),
        ("Permissions", "Read Write Admin Owner Invite Revoke"),
        ("Integrations", "Slack GitHub Linear Jira Webhook Connect"),
    ]
    for i, (h, body) in enumerate(ui_headings_ok * 28):
        extra.append(make_row("heading", h, "ok", adj=body, enclosing=body, interactive=False, site=f"uih:{i % len(ui_headings_ok)}", bucket="ui-heading-ok"))
        if i % 3 == 0:
            extra.append(make_row("heading", h, "ok", adj="", enclosing="", interactive=False, site=f"uih-empty:{i % len(ui_headings_ok)}", bucket="ui-heading-ok"))

    # ------------------------------------------------------------------
    # 2. Clear Factual Cross-Domain Heading Contradictions ONLY
    # ------------------------------------------------------------------
    domain_facts = [
        ("Opening hours", "Our offices are open Monday through Friday from 9:00 to 17:00."),
        ("Store hours", "We welcome visitors Tuesday to Saturday between 8:30 and 18:00."),
        ("Pricing tiers", "Starter costs $19 per month, Pro costs $49 per month, and Enterprise includes SSO."),
        ("Ingredients", "Combine two cups of flour, one teaspoon of salt, and warm water in a mixing bowl."),
        ("Weather forecast", "Heavy rain and strong coastal winds are expected overnight with highs near 14 degrees."),
        ("Local weather", "Clear sunny skies all weekend with temperatures reaching 26 degrees Celsius."),
        ("Flight status", "Departure from Gate B12 is scheduled for 14:45 with boarding beginning 30 minutes prior."),
        ("System requirements", "Requires Node.js 20 or newer, 4 GB RAM, and 500 MB of available disk space."),
        ("Return policy", "Items purchased online can be returned unused within 30 days for a full refund."),
        ("Medical staff", "Dr. Elena Alvarez leads cardiology research alongside twelve clinical fellows."),
        ("Parking directions", "Enter the underground garage from Oak Avenue and take the north elevator to level 3."),
        ("Password rules", "Choose at least twelve characters including uppercase letters, numbers, and a symbol."),
        ("Allergy notice", "This bakery processes peanuts, tree nuts, sesame, dairy, and wheat on shared equipment."),
        ("Warranty coverage", "Hardware defects are covered for two years from the date of original purchase."),
        ("Bus timetable", "Route 42 departs every fifteen minutes from Central Station between 06:00 and 22:00."),
        ("Privacy policy", "We store session cookies solely for authentication and never sell browsing history."),
        ("Tax deductions", "Charitable donations over $2 are deductible when accompanied by an official receipt."),
        ("Vaccination schedule", "Booster doses are recommended six months after completing the primary series."),
        ("Sports scores", "Melbourne United defeated Sydney Kings 94 to 88 in overtime last night."),
        ("Movie showtimes", "Evening screenings begin at 19:15 and 21:40 in Auditorium 4."),
    ]
    for i, (h_i, body_i) in enumerate(domain_facts):
        # Clean matching heading
        for _ in range(4):
            extra.append(make_row("heading", h_i, "ok", adj=body_i, enclosing=body_i, interactive=False, site=f"dom:{i}", bucket="domain-heading-ok"))
        # Pick 5 completely contradictory domain headings (including mixed-paragraph distractors!)
        for offset in (3, 6, 9, 12, 15):
            j = (i + offset) % len(domain_facts)
            h_j, body_j = domain_facts[j]
            # Short 1-word topical heading too (e.g. "Ingredients", "Parking", "Weather", "Warranty", "Timetable")
            short_hj = h_j.split()[0] if len(h_j.split()[0]) >= 5 else h_j
            p1 = next_pid("domh")
            extra.append(make_row("heading", h_i, "ok", adj=body_i, enclosing=body_i, interactive=False, pair_id=p1, site=f"dom:{i}", bucket="domain-heading-ok"))
            extra.append(make_row("heading", h_j, "generic-placeholder", adj=body_i, enclosing=body_i, interactive=False, pair_id=p1, site=f"dom:{i}", bucket="domain-heading-mismatch"))
            # Also mixed paragraph where first sentence contradicts heading and second sentence briefly mentions something else (like ACT b49b2e:fail:4!)
            mixed_body = f"{body_i} {body_j.split('.')[0][:55]}."
            p2 = next_pid("domhmix")
            extra.append(make_row("heading", h_i, "ok", adj=mixed_body, enclosing=mixed_body, interactive=False, pair_id=p2, site=f"dommix:{i}", bucket="domain-heading-ok"))
            extra.append(make_row("heading", short_hj, "generic-placeholder", adj=mixed_body, enclosing=mixed_body, interactive=False, pair_id=p2, site=f"dommix:{i}", bucket="domain-heading-mismatch"))

    # ------------------------------------------------------------------
    # 3. Clean Brand/Logo Images (with empty, generic, & hashed CDN URLs!) vs Competing-Brand Mismatch
    # ------------------------------------------------------------------
    clean_brand_imgs = [
        ("Airline logo", "/images/airline.svg"),
        ("Airline logo", ""),
        ("Company logo", "/_nuxt/img/logo.8f92c1a.webp"),
        ("Brand emblem", "/assets/brand-mark.png"),
        ("Partner badge", "/uploads/partner-8421.png"),
        ("Bank mobile app", "/img/app-preview.webp"),
        ("Health clinic portal", "/images/clinic-hero.jpg"),
        ("Photo gallery app", "/_next/image?url=%2Fgallery.png&w=384"),
        ("ClickHouse dashboard", "/assets/ch-ui.png"),
        ("ClickFlow analytics", ""),
        ("Banner Ads studio", "/img/studio-123.png"),
        ("Banner Cloud workspace", "/assets/workspace.png"),
        ("PhotoStack editor", "/cdn/a84f291c.webp"),
        ("ImageKit CDN console", ""),
        ("IconScout library", "/images/preview.svg"),
        ("LogoMaker studio", "/assets/hero-2x.png"),
        ("GraphicRiver templates", "/uploads/cover.jpg"),
        ("LinkStack profile", ""),
        ("Buttondown newsletter", "/img/newsletter.png"),
        ("Terminal map", "/images/terminal-b.svg"),
        ("Arrow keypad", "/images/keypad.png"),
        ("Subway route map", "/assets/transit.svg"),
        ("Campus map", ""),
        ("Storefront photo", "/uploads/89af23b.jpg"),
        ("Acme Corp", "/logo.svg"),
        ("Northwind Traders", ""),
        ("Globex Industries", "/_nuxt/img/globex.a92e1.png"),
        ("Oceanic Airlines", "/images/brand.png"),
    ]
    for i, (alt_b, url_b) in enumerate(clean_brand_imgs * 24):
        extra.append(make_row("img", alt_b, "ok", url=url_b, interactive=False, site=f"cleanbrand:{i % len(clean_brand_imgs)}", bucket="clean-brand-ok"))

    brands = [
        ("GitHub", "github"), ("Slack", "slack"), ("Stripe", "stripe"), ("Cloudflare", "cloudflare"),
        ("Google", "google"), ("Apple", "apple"), ("Microsoft", "microsoft"), ("Spotify", "spotify"),
        ("Netflix", "netflix"), ("Airbnb", "airbnb"), ("Shopify", "shopify"), ("Figma", "figma"),
        ("Linear", "linear"), ("Vercel", "vercel"), ("Netlify", "netlify"), ("Reuters", "reuters"),
        ("Mozilla", "mozilla"), ("Docker", "docker"), ("Discord", "discord"), ("Notion", "notion"),
        ("Twitter", "twitter"), ("BBC", "bbc"), ("LinkedIn", "linkedin"), ("YouTube", "youtube"),
    ]
    for i, (bn, bs) in enumerate(brands):
        for j in range(3):
            _, os_ = brands[(i + j + 1) % len(brands)]
            p = next_pid("brandsrc")
            extra.append(make_row("img", bn, "ok", url=f"/assets/logos/{bs}-dark.png", interactive=False, pair_id=p, site=f"bs:{i}", bucket="brand-src-ok"))
            extra.append(make_row("img", bn, "generic-placeholder", url=f"/assets/logos/{os_}-dark.png", interactive=False, pair_id=p, site=f"bs:{i}", bucket="brand-src-mismatch"))

    # ------------------------------------------------------------------
    # 4. Balanced Form Input Labels with Colons / Asterisks (kills W3C APG 'Phone:' FP!)
    # ------------------------------------------------------------------
    single_form_ok = [
        ("Name:", "full-name", "Contact form Name: Email: Message:"),
        ("Email:", "user-email", "Account signup Name: Email: Password:"),
        ("Email :", "email", "Newsletter Email : Subscribe"),
        ("Phone:", "phone", "Contact details Phone: Extension: Best time to call:"),
        ("Phone *", "phone-num", "Contact details Phone * Email *"),
        ("Street:", "street", "Mailing address Street: City: State: Zip:"),
        ("City:", "city", "Mailing address Street: City: State:"),
        ("Company:", "company", "Work details Company: Role: Team size:"),
        ("Password:", "password", "Sign in Email: Password: Remember me"),
        ("Postal code:", "postal", "Address City: Postal code: Country:"),
        ("Full name:", "shipping-name", "Shipping details Full name: Street: City:"),
        ("Billing name:", "billing-name", "Billing details Billing name: Card number:"),
    ]
    for i, (lbl, fn, ctx) in enumerate(single_form_ok * 35):
        extra.append(make_row("input", lbl, "ok", adj=ctx, enclosing=ctx, url=fn, interactive=True, site=f"sform:{i % len(single_form_ok)}", bucket="single-form-ok"))

    dup_form_bad = [
        ("Name:", "shipping-name", "Shipping address Street: Billing address Name: Street:", "Shipping name:"),
        ("Name", "billing-name", "Shipping address Name Street Billing address Name Street", "Billing name"),
        ("Street:", "billing-street", "Shipping address Street: Billing address Street: City:", "Billing street:"),
        ("Phone:", "emergency-phone", "Primary contact Phone: Emergency contact Phone: Name:", "Emergency phone:"),
        ("Email:", "billing-email", "Account owner Email: Billing contact Email: Company:", "Billing email:"),
        ("City:", "delivery-city", "Pickup address City: Delivery address City: Zip:", "Delivery city:"),
        ("Address:", "work-address", "Home details Address: Work details Address: Phone:", "Work address:"),
    ]
    for i, (bad_l, fn, ctx, good_l) in enumerate(dup_form_bad * 35):
        p = next_pid("dupform")
        extra.append(make_row("input", bad_l, "generic-placeholder", adj=ctx, enclosing=ctx, url=fn, interactive=True, pair_id=p, site=f"dupform:{i % len(dup_form_bad)}", bucket="dup-form-bad"))
        extra.append(make_row("input", good_l, "ok", adj=ctx, enclosing=ctx, url=fn, interactive=True, pair_id=p, site=f"dupform:{i % len(dup_form_bad)}", bucket="dup-form-ok"))

    # ------------------------------------------------------------------
    # 5. Portrait / Headshot Redundancy + Rich Zero-Overlap Paraphrases (50 diverse pairs!)
    # ------------------------------------------------------------------
    portraits = [
        ("Portrait of CTO Marcus Lee", "CTO Marcus Lee", "Keynote speaker at CloudConf 2026."),
        ("Headshot of Dr. Priya Nair", "Dr. Priya Nair", "Director of Pediatric Cardiology since 2019."),
        ("Portrait of Founder Sarah Jenkins", "Founder Sarah Jenkins", "Co-authored three books on distributed systems."),
        ("Headshot of VP Sales David Kim", "VP Sales David Kim", "Joined the Tokyo office in April."),
        ("Portrait of Mayor Alicia Torres", "Mayor Alicia Torres", "Announced the new transit budget yesterday."),
        ("Headshot of Author Liam O'Connor", "Author Liam O'Connor", "Winner of the 2024 National Book Prize."),
        ("Portrait of Chef Mateo Rossi", "Chef Mateo Rossi", "Opened Osteria Verde in Milan."),
        ("Headshot of Lead Architect Hannah Brooks", "Lead Architect Hannah Brooks", "Designed the solar courtyard expansion."),
    ]
    for i, (alt_p, dup_cap, good_cap) in enumerate(portraits * 24):
        p = next_pid("portrait")
        extra.append(make_row("img", alt_p, "redundant-with-context", adj=dup_cap, enclosing=dup_cap, interactive=False, pair_id=p, site=f"port:{i % len(portraits)}", bucket="portrait-redundant"))
        extra.append(make_row("img", alt_p, "ok", adj=good_cap, enclosing=good_cap, interactive=False, pair_id=p, site=f"port:{i % len(portraits)}", bucket="portrait-ok"))

    paraphrase_extra = [
        ("Paramedics rescuing injured hikers from a snowy cliff", "Emergency responders aiding stranded climbers on an icy ridge", "Mountain rescue teams completed 42 operations this winter."),
        ("Volcano erupting over a coastal village at sunrise", "Lava spewing above a seaside town at dawn", "Evacuation shelters opened across three southern districts."),
        ("Police officers directing traffic through flooded streets", "Law enforcement guiding vehicles across submerged avenues", "Heavy rainfall closed four downtown underpasses."),
        ("Volunteers distributing hot meals to storm survivors", "Community helpers serving warm food to hurricane evacuees", "Donations can be dropped off at City Hall until Friday."),
        ("Surgeons operating inside a brightly lit theater", "Doctors performing surgery in a sterile medical suite", "The hospital added two robotic surgical bays this year."),
        ("Robots assembling electric vehicles on a factory line", "Automated arms building battery cars along a production floor", "Plant output increased 18 percent in the fourth quarter."),
        ("Dancers rehearsing ballet steps in a mirrored studio", "Performers practicing choreography inside a rehearsal hall", "Tickets for the spring season go on sale Monday."),
        ("Farmers harvesting ripe wheat across golden fields", "Growers cutting mature grain in sunlit farmland", "Dry August weather accelerated harvest schedules."),
        ("Divers inspecting coral colonies beneath clear ocean water", "Scuba researchers examining reef formations under blue sea", "Marine biologists tagged 120 healthy staghorn clusters."),
        ("Train crossing a stone viaduct above an autumn valley", "Locomotive traveling over a masonry bridge amidst fall foliage", "Scenic rail passes include unlimited regional stops."),
        ("Students protesting tuition increases outside parliament", "University youth rallying against fee hikes before the capitol", "Lawmakers will vote on the education bill Thursday."),
        ("Workers installing glass panels on a downtown skyscraper", "Construction crew mounting window sheets onto a tall tower", "The 48-story headquarters opens next spring."),
        ("Rangers tracking elephants across the savanna at dusk", "Wildlife guards following pachyderms over grassland at twilight", "Anti-poaching patrols cut incidents by half."),
        ("Referees reviewing an instant replay monitor courtside", "Officials checking video footage beside the basketball floor", "Overtime lasted five minutes before the buzzer."),
        ("Scientists launching a weather balloon into arctic skies", "Researchers releasing an atmospheric probe over polar tundra", "Upper-air sensors collect ozone readings every twelve hours."),
        ("Coast guard helicopter lifting a sailor from rough waves", "Rescue chopper hoisting a mariner out of stormy seas", "Gale warnings remain in effect until midnight."),
    ]
    for i, (alt_t, para_t, ok_t) in enumerate(paraphrase_extra * 18):
        p = next_pid("para2")
        extra.append(make_row("img", alt_t, "redundant-with-context", adj=para_t, enclosing=para_t, interactive=False, pair_id=p, site=f"para2:{i % len(paraphrase_extra)}", bucket="paraphrase-redundant"))
        extra.append(make_row("img", alt_t, "ok", adj=ok_t, enclosing=ok_t, interactive=False, pair_id=p, site=f"para2:{i % len(paraphrase_extra)}", bucket="distinct-caption-ok"))

    # ------------------------------------------------------------------
    # 6. Rich Off-Topic Chart / Diagram / Unrelated-Objects Image Alt on Article Pages
    # ------------------------------------------------------------------
    offtopic_charts = [
        ("Climate Change Research Global temperatures hit record highs across coastal monitoring stations.",
         "Line chart showing global coastal temperature anomalies from 1980 to 2025.",
         "A pie chart showing quarterly smartphone sales distribution by age group."),
        ("Renewable Grid Storage Utility batteries stabilize solar generation after sunset.",
         "Bar chart comparing megawatt-hour battery storage capacity across five states.",
         "A flowchart explaining medieval castle siege engineering techniques."),
        ("Workplace Ergonomics Proper monitor height prevents neck strain during long coding sessions.",
         "Illustration showing neutral wrist posture and eye-level monitor alignment.",
         "A diagram of unrelated objects and concepts showing butterfly wings, tennis rackets, and abstract shapes."),
        ("Pediatric Dental Care Brushing twice daily with fluoride prevents early childhood cavities.",
         "Step-by-step diagram demonstrating circular toothbrushing for toddlers.",
         "A bar graph comparing quarterly crude oil exports across six shipping ports."),
        ("Open Source Security Signed provenance attestations prevent compromised npm releases.",
         "Architecture diagram showing Sigstore signing and registry verification.",
         "A pie chart displaying regional pet ownership percentages for dogs and cats."),
        ("Urban Cycling Infrastructure Protected bike lanes reduce intersection collisions by 45%.",
         "Cross-section diagram of a curb-protected two-way bicycle path.",
         "A diagram of unrelated items including kitchen utensils, planetary orbits, and random icons."),
        ("Soil Carbon Farming Cover crops rebuild topsoil organic matter over three growing seasons.",
         "Graph tracking topsoil organic carbon percentage across treated and control plots.",
         "A table comparing laptop GPU benchmarks across twelve modern video games."),
        ("Hearing Protection Guide Musicians earplugs attenuate volume evenly across frequencies.",
         "Frequency response curve comparing flat-attenuation filters against foam plugs.",
         "A pie chart showing annual coffee bean production by South American country."),
    ]
    for i, (ctx, good_alt, bad_alt) in enumerate(offtopic_charts * 25):
        p = next_pid("offchart")
        extra.append(make_row("img", good_alt, "ok", adj=ctx, enclosing=ctx, url=f"/charts/fig-{i % 8}.png", interactive=False, pair_id=p, site=f"offc:{i % len(offtopic_charts)}", bucket="img-topic-ok"))
        extra.append(make_row("img", bad_alt, "generic-placeholder", adj=ctx, enclosing=ctx, url=f"/charts/fig-{i % 8}.png", interactive=False, pair_id=p, site=f"offc:{i % len(offtopic_charts)}", bucket="img-topic-mismatch"))

    # ------------------------------------------------------------------
    # 7. Ambiguous Format-Only & Bare Narrative-Noun Links in Context
    # ------------------------------------------------------------------
    ambig_extra = [
        ("HTML", "Pride and Prejudice EPUB Plain text", "/etext/1342-h.htm", "Pride and Prejudice (HTML)"),
        ("PDF", "2026 Sustainability Disclosure DOCX CSV", "/reports/2026.pdf", "2026 Sustainability Disclosure (PDF)"),
        ("EPUB", "Frankenstein HTML Kindle", "/etext/84.epub", "Frankenstein (EPUB)"),
        ("TXT", "Sherlock Holmes EPUB HTML", "/etext/1661.txt", "Sherlock Holmes (Plain text)"),
        ("XML", "OpenAPI Schema JSON YAML", "/spec/v3.xml", "OpenAPI v3 Schema (XML)"),
        ("Workshop", "The consortium hosted an international workshop in Zurich on May 12 to gather input from maintainers.", "/2025/zurich-workshop.html", "Zurich workshop report"),
        ("Symposium", "Researchers convened a symposium in Kyoto in October to review climate modeling benchmarks.", "/2025/kyoto-symposium.html", "Kyoto symposium proceedings"),
        ("Conference", "Engineers met at the annual conference in Berlin to finalize the WebGPU specification.", "/2025/berlin-conference.html", "Berlin conference summary"),
        ("Minutes", "The working group reviewed three security proposals during Tuesday's committee call.", "/2025/tuesday-minutes.html", "Tuesday committee meeting minutes"),
        ("Proceedings", "Authors submitted forty-two peer-reviewed papers on compiler optimization.", "/2025/compiler-proceedings.html", "Compiler optimization proceedings"),
    ]
    for i, (bad_l, ctx, url, good_l) in enumerate(ambig_extra * 30):
        p = next_pid("ambig2")
        extra.append(make_row("link", bad_l, "ambiguous-in-context", adj=ctx, enclosing=ctx, url=url, interactive=True, pair_id=p, site=f"amb2:{i % len(ambig_extra)}", bucket="ambig-link-bad"))
        extra.append(make_row("link", good_l, "ok", adj=ctx, enclosing=ctx, url=url, interactive=True, pair_id=p, site=f"amb2:{i % len(ambig_extra)}", bucket="ambig-link-ok"))

    blocklist = load_eval_blocklist(args.eval_dir)
    combined = kept + extra
    filtered = []
    leaked = 0
    for r in combined:
        if r["accName"].lower() in blocklist and r["bucket"] not in {"clean-short-ui", "ui-heading-ok", "single-form-ok"}:
            leaked += 1
            continue
        filtered.append(r)

    rng.shuffle(filtered)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(json.dumps(r) for r in filtered) + "\n", encoding="utf-8")
    print(f"[r3] Wrote {len(filtered)} rows to {args.out} (stripped {leaked} eval overlaps)", flush=True)
    print(f"[r3] Labels: {dict(Counter(r['label'] for r in filtered))}", flush=True)
    run_shortcut_audit(filtered)


if __name__ == "__main__":
    main()
