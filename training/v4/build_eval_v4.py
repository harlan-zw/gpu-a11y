"""Build strictly held-out v4 multi-head evaluation suites across all 4 heads.

Eval items are strictly disjoint from training contrastive pairs and mined DOMs.
"""
from __future__ import annotations

import json
from pathlib import Path


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def build_eval_accname(eval_dir: Path) -> list[dict]:
    v3_path = eval_dir / "eval_accname_v3.jsonl"
    rows = [json.loads(line) for line in v3_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    for r in rows:
        r["head"] = "accname"
        r["primaryText"] = r["accName"]
        r["secondaryText"] = (r.get("context") or {}).get("adjacentVisibleTextNoSelf", "")

    # 36 real-world short UI action-button hard negatives (inspired by live Nuxt/SaaS dogfood)
    short_buttons = [
        ("Open site", "/sites"),
        ("Retry connection", "/crawl"),
        ("Switch site group", "/groups"),
        ("Clear selection", ""),
        ("Clear search", ""),
        ("Copy as citation", ""),
        ("Copy endpoint", ""),
        ("Cancel job", "/jobs"),
        ("Run now", "/jobs"),
        ("Add annotation", ""),
        ("Reset zoom", ""),
        ("View post on X", "https://x.com/harlan_zw"),
        ("About Hogwild", "/hogwild"),
        ("Open navigation", ""),
        ("Open navigation menu", ""),
        ("Save draft", ""),
        ("Export CSV", "/export"),
        ("Sync now", ""),
        ("Pause monitor", ""),
        ("Resume crawl", ""),
        ("Invite member", "/members"),
        ("Revoke token", "/tokens"),
        ("Rotate secret", "/secrets"),
        ("Pin filter", ""),
        ("Expand row", ""),
        ("Collapse sidebar", ""),
        ("Toggle theme", ""),
        ("Copy token", ""),
        ("View logs", "/logs"),
        ("Refresh status", ""),
        ("Discard changes", ""),
        ("Confirm delete", ""),
        ("Filter by date", ""),
        ("Sort ascending", ""),
        ("Share report", ""),
        ("Download JSON", "/download"),
    ]
    for i, (label, url) in enumerate(short_buttons):
        rows.append({
            "id": f"short-btn-neg:{i}",
            "head": "accname",
            "suite": "short-action-buttons",
            "site": f"eval-short-btn-{i}.test",
            "role": "button",
            "accName": label,
            "primaryText": label,
            "secondaryText": "",
            "context": {
                "adjacentVisibleTextNoSelf": "",
                "urlHint": url,
                "interactive": True,
                "duplicateCount": 1,
            },
            "expectedFail": False,
            "expectedDefect": "ok",
        })

    write_jsonl(eval_dir / "eval_accname.jsonl", rows)
    return rows


def build_eval_aria_label(eval_dir: Path) -> list[dict]:
    rows: list[dict] = []

    def add(i: int, suite: str, role: str, primary: str, secondary: str, defect: str):
        rows.append({
            "id": f"eval-al:{suite}:{i}",
            "head": "aria-label",
            "suite": suite,
            "site": f"eval-al-{suite}-{i}.test",
            "role": role,
            "primaryText": primary,
            "secondaryText": secondary,
            "context": {"interactive": role in ("button", "link", "input"), "duplicateCount": 1},
            "expectedFail": defect != "ok",
            "expectedDefect": defect,
        })

    # 24 role-echo-in-label positives
    role_echo = [
        ("nav", "Main navigation", ""),
        ("nav", "Documentation Navigation", ""),
        ("nav", "Learn SEO Navigation", ""),
        ("nav", "Footer navigation menu", ""),
        ("nav", "Primary site nav", ""),
        ("nav", "Mobile navigation", ""),
        ("nav", "Account navigation", ""),
        ("nav", "Breadcrumb navigation", ""),
        ("button", "Submit button", ""),
        ("button", "Close button", ""),
        ("button", "Search button", ""),
        ("button", "Download PDF button", ""),
        ("button", "Menu btn", ""),
        ("button", "Next slide button", ""),
        ("link", "Pricing link", ""),
        ("link", "Documentation link", ""),
        ("link", "Sign in hyperlink", ""),
        ("link", "Home page link", ""),
        ("table", "Activity log table", ""),
        ("table", "Task performance table", ""),
        ("table", "Monthly invoices table", ""),
        ("table", "User permissions grid", ""),
        ("dialog", "Settings dialog", ""),
        ("dialog", "Delete workspace modal", ""),
    ]
    for i, (role, p, s) in enumerate(role_echo):
        add(i, "role-echo", role, p, s, "role-echo-in-label")

    # 16 meaningless-landmark-or-dialog positives
    meaningless = [
        ("dialog", "Modal", ""),
        ("dialog", "Dialog", ""),
        ("dialog", "Popup", ""),
        ("dialog", "Window", ""),
        ("dialog", "Overlay", ""),
        ("alertdialog", "Alert modal", ""),
        ("section", "Section 1", ""),
        ("section", "Section", ""),
        ("section", "Content area", ""),
        ("region", "Main region", ""),
        ("region", "Container", ""),
        ("aside", "Sidebar", ""),
        ("aside", "Aside", ""),
        ("aside", "Right sidebar", ""),
        ("nav", "Links", ""),
        ("nav", "Navigation", ""),
    ]
    for i, (role, p, s) in enumerate(meaningless):
        add(i, "meaningless-landmark", role, p, s, "meaningless-landmark-or-dialog")

    # 16 label-placeholder-contradiction positives
    contradictions = [
        ("input", "Search", "Enter your email address"),
        ("input", "Email address", "Enter your phone number"),
        ("input", "Phone number", "123 Main Street"),
        ("input", "Coupon code", "Search documentation"),
        ("input", "First name", "YYYY-MM-DD"),
        ("input", "Credit card number", "Enter city or postal code"),
        ("input", "Password", "Search orders by ID"),
        ("input", "Company website", "Enter your full name"),
        ("input", "Postal code", "you@company.com"),
        ("input", "Date of birth", "Paste API token"),
        ("input", "GitHub username", "Enter dollar amount"),
        ("input", "Billing address", "Filter by tag"),
        ("input", "Project name", "https://example.com/webhook"),
        ("input", "API secret", "Search team members"),
        ("input", "Quantity", "Enter shipping notes"),
        ("input", "Tax ID", "Search products"),
    ]
    for i, (role, p, s) in enumerate(contradictions):
        add(i, "placeholder-contradiction", role, p, s, "label-placeholder-contradiction")

    # 40 clean hard negatives (topic words, valid landmarks, valid example placeholders)
    clean_neg = [
        ("button", "Open navigation", ""),
        ("button", "Open navigation menu", ""),
        ("button", "Toggle table view", ""),
        ("button", "Copy invite link", ""),
        ("button", "Radio button group", ""),
        ("link", "Link checker tool", ""),
        ("link", "Navigation bar guide", ""),
        ("link", "Modal accessibility docs", ""),
        ("section", "Internal link opportunities", ""),
        ("section", "Hogwild hardware and purchase prices", ""),
        ("section", "Button styling variants", ""),
        ("section", "Table sorting options", ""),
        ("nav", "Breadcrumb", ""),
        ("nav", "On this page", ""),
        ("nav", "In-page sections", ""),
        ("nav", "Continue reading", ""),
        ("nav", "Primary", ""),
        ("nav", "Footer", ""),
        ("nav", "Docs chapters", ""),
        ("aside", "Site folders", ""),
        ("aside", "Selected page details", ""),
        ("aside", "Data coverage", ""),
        ("aside", "Order summary", ""),
        ("dialog", "Delete project confirmation", ""),
        ("dialog", "Create API token", ""),
        ("dialog", "Invite team member", ""),
        ("dialog", "Keyboard shortcuts", ""),
        ("table", "Recent deployments", ""),
        ("table", "Quarterly invoices", ""),
        ("input", "Email address", "you@example.com"),
        ("input", "Site URL", "https://nuxtseo.com"),
        ("input", "Search purchases", "Search email, name, or user"),
        ("input", "Search cohort users", "Search name or email"),
        ("input", "Search chats", "Search chats"),
        ("input", "Group name", "Group name"),
        ("input", "Describe the SQL query", "e.g. Top 10 queries by clicks last 7 days"),
        ("input", "Phone number", "+1 (555) 234-5678"),
        ("input", "Start date", "YYYY-MM-DD"),
        ("input", "Webhook endpoint", "https://api.acme.dev/hooks"),
        ("input", "Coupon code", "SPRING2026"),
    ]
    for i, (role, p, s) in enumerate(clean_neg):
        add(i, "clean-hard-negatives", role, p, s, "ok")

    write_jsonl(eval_dir / "eval_aria_label.jsonl", rows)
    return rows


def build_eval_aria_description(eval_dir: Path) -> list[dict]:
    rows: list[dict] = []

    def add(i: int, suite: str, primary: str, secondary: str, defect: str):
        rows.append({
            "id": f"eval-ad:{suite}:{i}",
            "head": "aria-description",
            "suite": suite,
            "site": f"eval-ad-{suite}-{i}.test",
            "role": "input",
            "primaryText": primary,
            "secondaryText": secondary,
            "context": {"interactive": True, "duplicateCount": 1},
            "expectedFail": defect != "ok",
            "expectedDefect": defect,
        })

    # 22 paraphrased-label-echo positives
    echoes = [
        ("Enter your email address", "Email address"),
        ("Type your password here", "Password"),
        ("Provide your first name", "First name"),
        ("Enter your last name", "Last name"),
        ("Your company name goes here", "Company name"),
        ("Input your phone number", "Phone number"),
        ("Enter the website URL", "Website URL"),
        ("Please enter your billing ZIP code", "Billing ZIP code"),
        ("Type the project title", "Project title"),
        ("Provide a team name", "Team name"),
        ("Enter your username", "Username"),
        ("Input your street address", "Street address"),
        ("Enter your city name", "City"),
        ("Select your country", "Country"),
        ("Type your job title here", "Job title"),
        ("Enter the discount code", "Discount code"),
        ("Provide your card number", "Card number"),
        ("Enter your full name", "Full name"),
        ("Type in a search query", "Search query"),
        ("Enter your webhook URL", "Webhook URL"),
        ("Provide your organization slug", "Organization slug"),
        ("Enter your display name", "Display name"),
    ]
    for i, (desc, label) in enumerate(echoes):
        add(i, "label-echo", desc, label, "paraphrased-label-echo")

    # 26 vague-error-or-filler positives (GOV.UK / WCAG 3.3.1 / 3.3.3 anti-patterns)
    vague = [
        ("Invalid input", "Email address"),
        ("Error", "Password"),
        ("Invalid value", "Start date"),
        ("Something went wrong", "Billing address"),
        ("Unknown error", "API token"),
        ("Bad input", "Phone number"),
        ("Field is invalid", "Website URL"),
        ("Input error", "Postal code"),
        ("Not valid", "Tax ID"),
        ("Invalid", "Username"),
        ("Wrong format", "Date of birth"),
        ("Error occurred", "Webhook URL"),
        ("Please fix this field", "Company name"),
        ("Check your input", "Card number"),
        ("Invalid entry", "Quantity"),
        ("Validation failed", "Team name"),
        ("An error has occurred", "Domain"),
        ("Incorrect", "Security code"),
        ("Unable to process", "License key"),
        ("Required field error", "First name"),
        ("This field is for entering your email", "Email"),
        ("Use this box to type your username", "Username"),
        ("Here is where you put your password", "Password"),
        ("This input accepts your phone number", "Phone number"),
        ("Fill out this field", "Organization"),
        ("Enter valid data", "Custom header"),
    ]
    for i, (desc, label) in enumerate(vague):
        add(i, "vague-error", desc, label, "vague-error-or-filler")

    # 40 clean hard negatives (GOV.UK / USWDS / real Nuxt UI hints & actionable errors)
    clean_neg = [
        ("Paste the file exactly as it is served.", "robots.txt"),
        ("Paste a JSON-LD object, @graph, or array. Maximum 100,000 characters.", "Schema markup"),
        ("The page must be publicly accessible.", "Page URL"),
        ("Stored encrypted and never shown again. Paste a new value to replace the saved secret.", "Bypass secret"),
        ("BCP-47, e.g. en-US", "Default locale"),
        ("Enter a URL or host. Include www if needed.", "Site host"),
        ("The site's domain exactly as registered in Plausible.", "Plausible domain"),
        ("Leave blank for Plausible Cloud (plausible.io).", "Self-hosted URL"),
        ("PR number or commit", "Reference"),
        ("Leave empty for no expiry", "Expiration date"),
        ("Applies to standard crawl requests. JavaScript checks do not receive custom headers.", "Custom headers"),
        ("Enter a valid public HTTP or HTTPS URL.", "Website URL"),
        ("Use an http or https URL.", "Annotation URL"),
        ("Title must be 120 characters or fewer.", "Annotation title"),
        ("Team name must be at least 2 characters.", "Team name"),
        ("Team name must be 60 characters or fewer.", "Team name"),
        ("GA4 property ID is invalid. Choose a numeric GA4 property.", "GA4 property"),
        ("Header value must be printable ASCII on a single line.", "Header value"),
        ("Must be at least 12 characters with one number and one symbol.", "Password"),
        ("We only use this address to send billing receipts.", "Billing email"),
        ("Enter an email address in the correct format, like name@example.com.", "Email address"),
        ("Enter a UK postcode, like AA3 1AB.", "Postcode"),
        ("Date of birth must be in the past.", "Date of birth"),
        ("The file must be smaller than 5 MB.", "Avatar upload"),
        ("The file must be a CSV or JSON file.", "Import file"),
        ("Enter a 6-digit code from your authenticator app.", "Verification code"),
        ("Lowercase letters, numbers, and hyphens only.", "Project slug"),
        ("Visible on your public profile and invoices.", "Display name"),
        ("Used to verify webhook signatures via HMAC-SHA256.", "Signing secret"),
        ("Cannot contain spaces or special characters.", "Username"),
        ("Select up to 5 target regions for latency checks.", "Regions"),
        ("Password does not match the confirmation field.", "Confirm password"),
        ("Card expiration date has already passed.", "Expiration date"),
        ("Enter a whole number between 1 and 100.", "Crawl limit"),
        ("Your current password is incorrect. Try again or reset it.", "Current password"),
        ("End date must be on or after the start date.", "End date"),
        ("Includes VAT where applicable.", "Tax ID"),
        ("Optional. Shown below the page heading in search results.", "Meta description"),
        ("Must start with sk_live_ or sk_test_.", "Stripe key"),
        ("This email is already registered. Sign in instead.", "Work email"),
    ]
    for i, (desc, label) in enumerate(clean_neg):
        add(i, "clean-hard-negatives", desc, label, "ok")

    write_jsonl(eval_dir / "eval_aria_description.jsonl", rows)
    return rows


def build_eval_aria_live(eval_dir: Path) -> list[dict]:
    rows: list[dict] = []

    def add(i: int, suite: str, role: str, politeness: str, text: str, defect: str):
        rows.append({
            "id": f"eval-aliv:{suite}:{i}",
            "head": "aria-live",
            "suite": suite,
            "site": f"eval-aliv-{suite}-{i}.test",
            "role": role,
            "primaryText": text,
            "secondaryText": politeness,
            "context": {"politeness": politeness, "interactive": False, "duplicateCount": 1},
            "expectedFail": defect != "ok",
            "expectedDefect": defect,
        })

    # 26 assertive-abuse positives (routine/success updates using role="alert" or aria-live="assertive")
    assertive_abuse = [
        ("alert", "assertive", "Invite sent to alex@acme.com"),
        ("alert", "assertive", "Copied to clipboard"),
        ("alert", "assertive", "Link copied to clipboard"),
        ("alert", "assertive", "Draft saved automatically"),
        ("alert", "assertive", "Showing 24 results"),
        ("alert", "assertive", "3 items loaded"),
        ("alert", "assertive", "Settings saved successfully"),
        ("alert", "assertive", "Welcome back, Jordan!"),
        ("alert", "assertive", "Dark mode enabled"),
        ("alert", "assertive", "Sorted by newest first"),
        ("alert", "assertive", "Filter applied: Active"),
        ("alert", "assertive", "Page 2 of 8"),
        ("alert", "assertive", "Added item to wishlist"),
        ("alert", "assertive", "Your feedback has been submitted, thanks!"),
        ("alert", "assertive", "Brand keywords saved"),
        ("alert", "assertive", "Group updated"),
        ("alert", "assertive", "Table refreshed 1 minute ago"),
        ("alert", "assertive", "New blog post published"),
        ("alert", "assertive", "Newsletter subscription confirmed"),
        ("alert", "assertive", "Indexing data copied"),
        ("alert", "assertive", "12 matching pages found"),
        ("alert", "assertive", "Export ready for download"),
        ("alert", "assertive", "Profile photo updated"),
        ("alert", "assertive", "Sidebar collapsed"),
        ("alert", "assertive", "Preview mode active"),
        ("alert", "assertive", "Zoom reset to 100%"),
    ]
    for i, (role, pol, txt) in enumerate(assertive_abuse):
        add(i, "assertive-abuse", role, pol, txt, "assertive-abuse")

    # 22 context-free-status positives
    context_free = [
        ("status", "polite", "Done"),
        ("status", "polite", "Copied"),
        ("status", "polite", "Saved"),
        ("status", "polite", "Updated"),
        ("status", "polite", "Success"),
        ("status", "polite", "Failed"),
        ("status", "polite", "Error"),
        ("status", "polite", "OK"),
        ("status", "polite", "12"),
        ("status", "polite", "0"),
        ("status", "polite", "Ready"),
        ("status", "polite", "Complete"),
        ("status", "polite", "Sent"),
        ("status", "polite", "Removed"),
        ("status", "polite", "Added"),
        ("alert", "assertive", "Error"),
        ("alert", "assertive", "Failed"),
        ("alert", "assertive", "Invalid"),
        ("alert", "assertive", "Problem"),
        ("status", "polite", "Changed"),
        ("status", "polite", "Finished"),
        ("status", "polite", "Cleared"),
    ]
    for i, (role, pol, txt) in enumerate(context_free):
        add(i, "context-free", role, pol, txt, "context-free-status")

    # 40 clean hard negatives (20 urgent alerts + 20 contextual polite statuses)
    clean_neg = [
        ("alert", "assertive", "Session expires in 2 minutes. Save your work now."),
        ("alert", "assertive", "Payment failed: your card was declined."),
        ("alert", "assertive", "Connection lost. Unsaved changes cannot be saved."),
        ("alert", "assertive", "This email does not match your signed-in account. Sign out and reopen the link."),
        ("alert", "assertive", "Rate limit exceeded. Try again in 30 seconds."),
        ("alert", "assertive", "Two-factor code expired. Request a new verification code."),
        ("alert", "assertive", "Could not save billing settings. Check your card details."),
        ("alert", "assertive", "Permission denied: admin access is required to rotate API keys."),
        ("alert", "assertive", "Server error 503: crawl service is temporarily unavailable."),
        ("alert", "assertive", "Account locked after 5 failed sign-in attempts."),
        ("alert", "assertive", "Upload failed: file exceeds the 10 MB limit."),
        ("alert", "assertive", "Deleting this workspace cannot be undone."),
        ("alert", "assertive", "Invalid API token. Generate a new token in settings."),
        ("alert", "assertive", "Your free trial has expired. Upgrade to resume scheduled crawls."),
        ("alert", "assertive", "Form submission blocked: fix 3 validation errors below."),
        ("alert", "assertive", "Webhook delivery failed with HTTP 500."),
        ("alert", "assertive", "Could not connect to Google Search Console. Reauthorize your account."),
        ("alert", "assertive", "Network timeout while deleting repository."),
        ("alert", "assertive", "SSL certificate for example.com expires in 24 hours."),
        ("alert", "assertive", "Storage quota reached. Delete older backups to continue."),
        ("status", "polite", "3 matches"),
        ("status", "polite", "14 of 42 pages match sitemap"),
        ("status", "polite", "Loading analytics"),
        ("status", "polite", "Card limit reached. Remove a card before adding another."),
        ("status", "polite", "Brand keywords saved"),
        ("status", "polite", "Indexing data copied"),
        ("status", "polite", "Group updated"),
        ("status", "polite", "Email confirmed. You are on the waitlist."),
        ("status", "polite", "Invite sent to alex@acme.com"),
        ("status", "polite", "Copied API endpoint to clipboard"),
        ("status", "polite", "2 background agents running"),
        ("status", "polite", "Couldn't refresh submitted feedback. Existing items are still shown."),
        ("status", "polite", "Search filter cleared; showing all 48 sites"),
        ("status", "polite", "Draft saved at 14:32"),
        ("status", "polite", "Exported 120 rows to CSV"),
        ("status", "polite", "Table sorted by clicks descending"),
        ("status", "polite", "Showing page 2 of 5"),
        ("status", "polite", "Dark theme enabled"),
        ("status", "polite", "No matching documents found for robots"),
        ("status", "polite", "Crawl queued for example.com"),
    ]
    for i, (role, pol, txt) in enumerate(clean_neg):
        add(i, "clean-hard-negatives", role, pol, txt, "ok")

    write_jsonl(eval_dir / "eval_aria_live.jsonl", rows)
    return rows


def main() -> None:
    eval_dir = Path(__file__).resolve().parent / "eval"
    r0 = build_eval_accname(eval_dir)
    r1 = build_eval_aria_label(eval_dir)
    r2 = build_eval_aria_description(eval_dir)
    r3 = build_eval_aria_live(eval_dir)
    print(f"Built v4 holdout evals in {eval_dir}:")
    print(f"  accname:          {len(r0)} rows")
    print(f"  aria-label:       {len(r1)} rows")
    print(f"  aria-description: {len(r2)} rows")
    print(f"  aria-live:        {len(r3)} rows")


if __name__ == "__main__":
    main()
