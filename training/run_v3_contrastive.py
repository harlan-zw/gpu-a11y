"""Stage 2 v3: 2-prompt consensus filtering on real Mind2Web DOMs + uncorrupted contrastive hard pairs + 1,500 disjoint clean photos."""
from __future__ import annotations

import importlib.util
import json
import math
import random
import urllib.request
from collections import Counter
from pathlib import Path

import torch
from vllm import LLM, SamplingParams

CLASSES = [
    ("A", "ok"),
    ("B", "generic-placeholder"),
    ("C", "redundant-with-context"),
    ("D", "visual-not-functional"),
    ("E", "ai-slop-verbose"),
]

PROMPT_1 = """You are a conservative WCAG 2.2 semantic accessibility auditor.
Plain photo descriptions, normal nav links ("Order History", "Contact us", "Pricing"), clear buttons ("Delete invoice", "Search", "OK", "Cancel"), valid brand names ("Banner Health", "ClickUp", "Iconify"), and concise data chart descriptions are ALWAYS A (ok).
Classify into ONE letter:
A = ok
B = generic-placeholder (placeholder like "image", "photo", "banner", "image of ...", vague link "click here"/"learn more", non-English generic like "cliquez ici"/"mehr erfahren"/"詳細はこちら")
C = redundant-with-context (image alt repeats or paraphrases adjacentVisibleTextNoSelf)
D = visual-not-functional (interactive button/link image describes icon pixels or stock photo instead of action/destination, e.g. "magnifying glass icon", "three horizontal lines", "red trash can")
E = ai-slop-verbose (bloated AI-generated marketing prompt dump like "A high-resolution minimalist photograph evoking seamless synergy")
Output ONE uppercase letter (A-E) only."""

PROMPT_2 = """You are a screen reader user evaluating whether an element's spoken label is genuinely broken.
Most labels on real sites are fine -> choose A (ok). Never flag brand names, product titles, action verbs ("Delete invoice", "Save changes"), navigation categories, or natural photo descriptions.
Choose B-E ONLY for obvious defects:
A = ok (usable as spoken)
B = generic-placeholder (useless placeholder, "image of...", vague "click here"/"read more", foreign generic "cliquez ici"/"mehr erfahren")
C = redundant-with-context (image alt says the same thing as adjacentVisibleTextNoSelf so screen reader repeats it twice)
D = visual-not-functional (button/link image describes appearance like "gear wheel" or "smiling woman" instead of what clicking does)
E = ai-slop-verbose (excessively wordy AI-generated aesthetic fluff)
Output ONE uppercase letter (A-E) only."""


def soft_one_hot(cls_name: str, conf: float = 0.96) -> dict[str, float]:
    rem = round((1.0 - conf) / (len(CLASSES) - 1), 5)
    return {name: (conf if name == cls_name else rem) for _, name in CLASSES}


def pick_teacher_model() -> tuple[str, str, bool, int]:
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3) if torch.cuda.is_available() else 0
    major_cc = torch.cuda.get_device_capability()[0] if torch.cuda.is_available() else 8
    dtype = "bfloat16" if major_cc >= 8 else "half"
    if vram_gb >= 60:
        return "Qwen/Qwen3-32B", dtype, False, 1280
    return "Qwen/Qwen3-14B-AWQ", "half", (major_cc < 8), 1280


def score_with_prompt(llm: LLM, tokenizer, rows: list[dict], sys_prompt: str) -> list[tuple[str, dict[str, float]]]:
    prompts = []
    for r in rows:
        user_msg = json.dumps({"role": r["role"], "accName": r["accName"], "context": r["context"]}, ensure_ascii=False)
        prompts.append(
            tokenizer.apply_chat_template(
                [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_msg}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        )
    outputs = llm.generate(prompts, SamplingParams(max_tokens=1, temperature=0.0, logprobs=20))
    letters = [k for k, _ in CLASSES]
    out_list: list[tuple[str, dict[str, float]]] = []
    for out in outputs:
        lp_dict = out.outputs[0].logprobs[0] if out.outputs and out.outputs[0].logprobs else {}
        scores: dict[str, float] = {}
        for _, lp_obj in lp_dict.items():
            tok = lp_obj.decoded_token.strip().upper()
            if tok in letters and tok not in scores:
                scores[tok] = lp_obj.logprob
        max_lp = max(scores.values()) if scores else 0.0
        exps = {k: math.exp(scores[k] - max_lp) if k in scores else 1e-6 for k in letters}
        tot = sum(exps.values())
        probs = {cls_name: round(exps[letter] / tot, 5) for letter, cls_name in CLASSES}
        top = max(probs.items(), key=lambda kv: kv[1])[0]
        out_list.append((top, probs))
    return out_list


def load_disjoint_clean_photos(limit: int = 1500) -> list[dict]:
    clean: list[dict] = []
    for off in range(0, 1900, 100):
        url = f"https://datasets-server.huggingface.co/rows?dataset=Mozilla/alt-text-validation&config=default&split=train&offset={off}&length=100"
        try:
            data = json.loads(urllib.request.urlopen(url, timeout=15).read().decode("utf-8"))
        except Exception:
            continue
        for item in data.get("rows", []):
            r = item["row"]
            alt = (r.get("inclusive_alt_text") or r.get("alt_text") or "").strip()
            if not alt or len(alt) < 8 or (r.get("rejection_reasons") or []):
                continue
            clean.append({
                "site": f"photo-train-{str(r.get('dataset', 'pexels')).lower()}-{off // 200}",
                "role": "img",
                "accName": alt,
                "context": {"adjacentVisibleTextNoSelf": "", "urlHint": "", "interactive": False, "duplicateCount": 1},
                "teacher_label": "ok",
                "teacher_probs": soft_one_hot("ok", 0.98),
            })
            if len(clean) >= limit:
                return clean
    return clean


def build_contrastive_pairs() -> list[dict]:
    """Uncorrupted, domain-disjoint contrastive hard pairs forcing the MLP to learn semantics, not shortcuts."""
    rng = random.Random(202611)
    rows: list[dict] = []

    def add(site: str, role: str, name: str, label: str, adj: str = "", url: str = "", interactive: bool = False, dup: int = 1):
        rows.append({
            "site": site,
            "role": role,
            "accName": name,
            "context": {
                "adjacentVisibleTextNoSelf": adj,
                "urlHint": url,
                "interactive": interactive,
                "duplicateCount": dup,
            },
            "teacher_label": label,
            "teacher_probs": soft_one_hot(label, 0.96),
        })

    # 1. Paired Visual-not-Functional vs Functional Interactive Controls (EXACT same role, interactive, urlHint!)
    icon_pairs = [
        (["magnifying glass", "magnifying lens icon", "search glass graphic", "loupe silhouette", "blue magnifying glass"], ["Search", "Search catalog", "Find products", "Search docs"], "/icons/search.svg"),
        (["three horizontal bars", "hamburger stack icon", "three stacked lines", "menu bars graphic", "white horizontal lines"], ["Open menu", "Toggle navigation", "Main menu", "Show sidebar"], "/icons/menu.svg"),
        (["red trash can", "garbage bin icon", "wastebasket drawing", "rubbish bin graphic", "trash can outline"], ["Delete item", "Remove row", "Delete draft", "Trash message"], "/icons/delete.svg"),
        (["gear wheel", "cog shape icon", "sprocket outline", "grey gear graphic", "mechanical cog"], ["Settings", "Open preferences", "Account settings", "Configure"], "/icons/settings.svg"),
        (["bell silhouette", "yellow bell icon", "ringing bell graphic", "notification bell shape"], ["Notifications", "View alerts", "Open inbox alerts"], "/icons/bell.svg"),
        (["right pointing chevron", "small arrow right", "blue triangle arrow", "chevron graphic right"], ["Next slide", "Go to next page", "Continue forward"], "/icons/next.svg"),
        (["left pointing arrow", "back triangle icon", "grey left chevron"], ["Previous slide", "Go back", "Previous page"], "/icons/prev.svg"),
        (["blue X cross", "white cross mark", "diagonal X icon", "thin X graphic"], ["Close dialog", "Dismiss alert", "Close modal"], "/icons/close.svg"),
        (["pencil icon", "yellow pencil drawing", "pen tip graphic", "edit pencil shape"], ["Edit profile", "Rename folder", "Edit entry"], "/icons/edit.svg"),
        (["shopping cart graphic", "trolley outline icon", "wire basket symbol", "cart wheel icon"], ["View cart", "Open shopping bag", "Go to checkout"], "/icons/cart.svg"),
        (["envelope outline", "mail letter graphic", "folded envelope icon"], ["Contact support", "Send email", "Open messages"], "/icons/mail.svg"),
        (["padlock icon", "closed lock graphic", "golden lock silhouette"], ["Security settings", "Lock account", "Privacy controls"], "/icons/lock.svg"),
        (["heart outline graphic", "red heart symbol", "pink heart icon"], ["Save favorite", "Add to wishlist", "Like post"], "/icons/heart.svg"),
        (["plus sign circle", "green plus icon", "cross add symbol"], ["Create project", "Add member", "New invoice"], "/icons/add.svg"),
        (["eye silhouette", "eyeball icon", "open eye graphic"], ["Reveal password", "Preview page", "Show details"], "/icons/eye.svg"),
        (["woman smiling with notebook", "happy team in office", "people holding coffee cups", "man typing on laptop"], ["View open careers", "Meet our team", "Read customer story", "Explore workspace"], "/careers"),
        (["stack of gold coins", "dollar bill illustration", "calculator photo"], ["Compare pricing plans", "View enterprise rates", "Estimate billing"], "/pricing"),
        (["cloud with down arrow", "arrow pointing down graphic", "tray arrow icon"], ["Download CSV", "Export PDF report", "Save backup"], "/icons/download.svg"),
    ]
    for i, (bad_list, good_list, url) in enumerate(icon_pairs):
        for rep in range(6):
            site = f"c-vis-{i}-{rep % 4}.test"
            role = "button" if rep % 3 == 0 else "img"
            for b in bad_list:
                add(site, role, b, "visual-not-functional", url=url, interactive=True)
            for g in good_list:
                add(site, role, g, "ok", url=url, interactive=True)

    # 2. Brand & Proper-Noun Hard Negatives (strictly disjoint from eval_all.jsonl brands!)
    brands = [
        "ClickSend SMS", "ClickFunnels editor", "ClickMeeting webinar", "ClickTale analytics", "ClickWorker portal",
        "IconScout library", "IconFinder search", "IconArchive pack", "IconMonster studio", "Iconly Pro",
        "ImageOptim Mac app", "ImageGlass viewer", "ImageLine FL Studio", "ImageShack album", "ImageNet benchmark",
        "PhotoRoom studio", "PhotoPea editor", "PhotoDirector suite", "PhotoShelter archive", "PhotoMechanic pro",
        "BannerFlow platform", "BannerBear API", "BannerSnack builder", "BannerWise studio", "Bannerlord mods",
        "LogoMakr studio", "LogoIpsum mark", "LogoJoy brand", "GraphicRiver store", "PictureFrame app",
        "Acme Corp", "Stripe Billing", "Linear Roadmap", "Vercel Deployments", "Cloudflare Workers",
        "Supabase Auth", "Tailwind Studio", "Nuxt DevTools", "Vite Bundler", "Playwright Runner",
        "Contact support", "Call sales", "Find documentation", "Submit order", "Login portal", "Sign up free",
    ]
    for rep in range(12):
        for i, b in enumerate(brands):
            site = f"c-brand-{i % 12}.test"
            role = "link" if rep % 3 == 0 else ("button" if rep % 3 == 1 else "img")
            add(site, role, b, "ok", url="/brand", interactive=(role != "img" or rep % 2 == 0))

    # 3. Paired Paraphrased Redundancy vs Complementary Image Captions (balanced!)
    red_pairs = [
        ("Portrait of CTO Maria Lopez", "Maria Lopez, Chief Technology Officer", "Maria Lopez demonstrating a solar inverter prototype in the lab"),
        ("Headshot of founder David Chen", "David Chen, Co-Founder and President", "David Chen speaking at a developer conference keynote"),
        ("Firefighters fighting mountain blaze at dusk", "Dusk wildfire battled by fire crews in the mountains", "Helicopter dropping retardant over pine ridge near highway"),
        ("White canvas skate sneakers", "Canvas Skate Sneakers in White - $95", "Close-up of vulcanized rubber sole grip and reinforced toe cap"),
        ("Photo of the Eiffel Tower at night", "Night view of the Eiffel Tower in Paris", "Crowds gathered along the Seine riverfront watching light beams"),
        ("Annual recurring revenue bar chart", "Bar chart showing annual recurring revenue", "Enterprise contracts rose from 22% to 61% of revenue between Q1 and Q4"),
        ("Golden retriever puppy on grass", "Puppy golden retriever sitting on green grass", "Dog wearing an orange training harness next to agility cones"),
        ("Team celebration in Berlin office", "Berlin office team celebrating milestone", "Engineers raising coffee mugs around a whiteboard roadmap"),
        ("Snowy Alps mountain peaks", "Mountain peaks of the snowy Alps", "Cable car ascending a steep granite face above cloud cover"),
        ("Minimalist oak dining table", "Oak Dining Table - Minimalist Design", "Dovetail joinery detail on tapered solid white oak leg"),
        ("Server rack telemetry monitor", "Telemetry monitor on server rack", "Dashboard showing 0.4ms p99 latency across three EU regions"),
        ("Fresh sourdough loaf sliced", "Sliced fresh sourdough bread loaf", "Open crumb texture with toasted crust resting on walnut board"),
        ("Company lobby reception", "Company lobby reception", "Two visitors checking in at a self-service tablet kiosk"),
        ("Quarterly growth summary", "Quarterly growth summary", "North America grew 34% while APAC expanded 48% year over year"),
    ]
    for rep in range(28):
        for i, (dup_alt, caption, good_alt) in enumerate(red_pairs):
            site = f"c-red-{i % 10}.test"
            add(site, "img", dup_alt, "redundant-with-context", adj=caption, url="/photo.jpg")
            add(site, "img", good_alt, "ok", adj=caption, url="/photo.jpg")

    # 4. Paired AI-Slop Verbose Marketing Fluff vs Legitimate Concise / Chart / Scene Alts
    slop_pairs = [
        ("A high-resolution, photorealistic editorial photograph capturing sleek architectural minimalism bathed in warm golden-hour sunlight evoking seamless digital innovation and forward momentum.",
         "Glass atrium of the Austin headquarters with solar skylights above three floors of workspaces."),
        ("This vibrant digital illustration depicts a diverse team of smiling young professionals collaborating enthusiastically around a luminous holographic interface symbolizing next-generation cloud synergy.",
         "Four engineers reviewing a deployment timeline together at a conference table."),
        ("A stunning wide-angle cinematic photograph showcasing a contemporary workspace bathed in soft ambient tones representing effortless productivity, harmony, and modern enterprise scalability.",
         "Open office desk with dual monitors, mechanical keyboard, and acoustic felt dividers."),
        ("The image shows an eye-catching abstract composition of flowing luminous neon gradients and dynamic geometric spheres radiating transformative artificial intelligence excellence.",
         "Abstract blue and teal wave illustration used as hero background."),
        ("A breathtaking ultra-detailed studio render featuring sleek metallic curves illuminated by dramatic rim lighting that embodies luxury craftsmanship and visionary engineering brilliance.",
         "Side profile of brushed aluminum laptop chassis showing two USB-C ports and headphone jack."),
        ("This captivating photograph captures a radiant woman smiling warmly while effortlessly engaging with cutting-edge mobile technology in a sunlit modern lifestyle environment.",
         "Customer scanning a boarding pass on her phone at an airport gate."),
        ("An inspiring overhead flat-lay photograph artfully arranged with artisanal coffee and sleek digital devices evoking creative entrepreneurship and boundless digital transformation.",
         "Bar chart showing monthly active users rising from 18k in January to 74k in December, with organic search contributing 64% of new signups."),
        ("A visually striking, richly textured panoramic artwork portraying interconnected glowing nodes spanning the globe to represent frictionless omnichannel connectivity and enterprise trust.",
         "Architecture diagram showing requests flowing from Cloudflare Edge to regional read replicas and a primary Postgres cluster."),
    ]
    for rep in range(36):
        for i, (slop, good) in enumerate(slop_pairs):
            site = f"c-slop-{i % 8}.test"
            add(site, "img", slop, "ai-slop-verbose", url="/hero.webp")
            add(site, "img", good, "ok", url="/hero.webp")

    # 5. Multilingual & Generic Placeholders vs Valid Multilingual Labels
    generic_bad = [
        ("img", "image"), ("img", "photo"), ("img", "picture"), ("img", "banner"), ("img", "logo"),
        ("img", "icon"), ("img", "placeholder"), ("img", "graphic"), ("img", "thumbnail"), ("img", "untitled"),
        ("img", "image of product"), ("img", "photo of office"), ("img", "picture of founder"), ("img", "graphic of chart"),
        ("link", "cliquez ici"), ("link", "en savoir plus"), ("link", "voir plus"), ("link", "plus d'infos"),
        ("link", "mehr erfahren"), ("link", "hier klicken"), ("link", "weiterlesen"), ("link", "mehr Infos"),
        ("link", "leer más"), ("link", "haz clic aquí"), ("link", "ver más"), ("link", "más información"),
        ("link", "詳細はこちら"), ("link", "もっと見る"), ("link", "こちらをクリック"),
        ("link", "자세히 보기"), ("link", "여기를 클릭"), ("link", "더 보기"),
        ("heading", "heading"), ("heading", "section title"), ("input", "input field"),
    ]
    multilingual_ok = [
        ("link", "Voir les tarifs Enterprise"), ("link", "Télécharger le rapport annuel"),
        ("link", "Preise und Pakete ansehen"), ("link", "Dokumentation öffnen"),
        ("link", "Ver precios de planes"), ("link", "Contactar con soporte"),
        ("link", "料金プランを見る"), ("link", "お問い合わせフォーム"),
        ("link", "요금제 비교하기"), ("link", "개발자 문서 보기"),
        ("heading", "Quarterly revenue breakdown"), ("input", "Work email address"),
    ]
    for rep in range(14):
        for i, (role, txt) in enumerate(generic_bad):
            add(f"c-gen-{i % 10}.test", role, txt, "generic-placeholder", interactive=(role == "link"))
        for i, (role, txt) in enumerate(multilingual_ok):
            add(f"c-mlok-{i % 6}.test", role, txt, "ok", interactive=(role == "link"))

    rng.shuffle(rows)
    return rows


def main() -> None:
    spec = importlib.util.spec_from_file_location("m2w", "colab/02_stream_dom_and_teacher.py")
    m2w_mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(m2w_mod)

    out_dir = Path("data/colab")
    train_pool_path = out_dir / "mind2web_train_pool.jsonl"
    if not train_pool_path.exists():
        m2w_mod.stream_mind2web(out_dir, max_samples=12000)

    m2w_rows = [json.loads(l) for l in open(train_pool_path, encoding="utf-8") if l.strip()]
    by_role = {k: [r for r in m2w_rows if r["role"] == k] for k in ("img", "button", "link", "heading")}
    balanced_m2w = by_role["img"][:1200] + by_role["button"][:700] + by_role["link"][:700] + by_role["heading"][:500]
    print(f"Mind2Web candidates for 2-prompt consensus: {len(balanced_m2w)}")

    model_id, dtype, eager, max_len = pick_teacher_model()
    print(f"Selected consensus teacher: {model_id} (dtype={dtype}, eager={eager})")
    llm = LLM(model=model_id, dtype=dtype, gpu_memory_utilization=0.90, max_model_len=max_len, enforce_eager=eager)
    tok = llm.get_tokenizer()

    p1 = score_with_prompt(llm, tok, balanced_m2w, PROMPT_1)
    p2 = score_with_prompt(llm, tok, balanced_m2w, PROMPT_2)

    consensus_m2w: list[dict] = []
    disagreed = 0
    for r, (lbl1, pr1), (lbl2, pr2) in zip(balanced_m2w, p1, p2):
        if lbl1 != lbl2:
            disagreed += 1
            continue
        avg_probs = {name: round(0.5 * (pr1[name] + pr2[name]), 5) for _, name in CLASSES}
        consensus_m2w.append({**r, "teacher_label": lbl1, "teacher_probs": avg_probs})
    print(f"2-prompt consensus kept {len(consensus_m2w)}/{len(balanced_m2w)} rows (dropped {disagreed} noisy disagreements)")

    clean_photos = load_disjoint_clean_photos(limit=1500)
    contrastive = build_contrastive_pairs()
    combined = consensus_m2w + clean_photos + contrastive
    print("v3 combined label distribution:", dict(Counter(r["teacher_label"] for r in combined)))

    out_path = out_dir / "train_v3_consensus_contrastive.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for r in combined:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Saved {len(combined)} rows to {out_path}")


if __name__ == "__main__":
    main()
