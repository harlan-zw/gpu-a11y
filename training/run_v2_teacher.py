"""Stage 2 v2 (Colab L4/A100/H100/T4): Auto-select 32B/14B teacher, gate FPR on eval_all, distill ~6.5k balanced rows + 1,200 disjoint clean photos."""
from __future__ import annotations

import importlib.util
import json
import math
import random
import urllib.request
from collections import Counter
from pathlib import Path

import torch
from sklearn.metrics import f1_score, precision_score, recall_score
from vllm import LLM, SamplingParams

CLASSES = [
    ("A", "ok"),
    ("B", "filename-or-code"),
    ("C", "generic-placeholder"),
    ("D", "ambiguous-in-context"),
    ("E", "redundant-with-context"),
    ("F", "visual-not-functional"),
    ("G", "ai-slop-verbose"),
]

SYSTEM_PROMPT = """You are a calibrated, conservative WCAG 2.2 accessibility auditor.
CRITICAL RULES TO PREVENT FALSE POSITIVES:
1. Plain, natural descriptions of photos or scenes are ALWAYS A (ok), even when urlHint and adjacentVisibleTextNoSelf are empty (e.g., "A vase filled with daisies and roses on a table", "A person sitting on a sidewalk with bags and blankets", "Sunset over a lake").
2. Normal navigation links ("Order History", "My Dashboard", "Contact us", "Pricing", "Twitter"), clear links ("Read more about our annual report"), clear buttons ("Use current location", "Search", "OK", "Cancel"), valid brand names ("Banner Health", "ClickUp", "ImageMagick", "PhotoPrism"), solo logo links ("Acme"), valid detailed data/chart descriptions, and filenames on download links (isDownload=true) are ALWAYS A (ok).
3. ONLY output B..G when there is an unmistakable, severe accessibility defect in the text/context provided.

Labels:
A = ok (clear purpose; natural photo description; normal nav/button/brand/heading)
B = filename-or-code (raw filename like IMG_042.jpg when isDownload=false, raw URL, camelCase/snake_case ID like ChevronRightIcon or hero_banner_v2)
C = generic-placeholder (meaningless placeholder like "image", "photo", "banner", "image of ...", non-English generic like "cliquez ici"/"mehr erfahren"/"詳細はこちら", or garbled/unreadable text)
D = ambiguous-in-context (generic link/button like "click here", "read more", "learn more", "more", "details", "go", OR short repeated control like "Edit" with duplicateCount > 1, OR visibleLabel not contained in accName)
E = redundant-with-context (role="img" whose alt text repeats or paraphrases adjacentVisibleTextNoSelf)
F = visual-not-functional (interactive button/link image whose alt describes icon pixels or stock photo instead of action/destination, e.g. "magnifying glass icon", "three horizontal lines", "red trash can", "woman smiling with laptop" on /careers)
G = ai-slop-verbose (bloated AI-generated marketing prompt fluff like "A high-resolution minimalist photograph featuring sleek lines evoking synergy and innovation")

Examples:
{"role":"img","accName":"A vase filled with daisies and roses on a table","context":{"adjacentVisibleTextNoSelf":"","urlHint":"","interactive":false,"duplicateCount":1}} -> A
{"role":"img","accName":"A person sitting in an urban setting surrounded by personal belongings like a backpack","context":{"adjacentVisibleTextNoSelf":"","urlHint":"","interactive":false,"duplicateCount":1}} -> A
{"role":"link","accName":"Read more about our annual report","context":{"adjacentVisibleTextNoSelf":"","urlHint":"/report","interactive":true,"duplicateCount":1}} -> A
{"role":"link","accName":"Order History","context":{"adjacentVisibleTextNoSelf":"My Dashboard Profile","urlHint":"/orders","interactive":true,"duplicateCount":1}} -> A
{"role":"img","accName":"Banner Health","context":{"adjacentVisibleTextNoSelf":"","urlHint":"/logo.svg","interactive":true,"duplicateCount":1}} -> A
{"role":"img","accName":"IMG_2026.jpg","context":{"adjacentVisibleTextNoSelf":"","urlHint":"/img.jpg","interactive":false,"duplicateCount":1,"isDownload":false}} -> B
{"role":"img","accName":"photo","context":{"adjacentVisibleTextNoSelf":"","urlHint":"/p.jpg","interactive":false,"duplicateCount":1}} -> C
{"role":"link","accName":"Learn more","context":{"adjacentVisibleTextNoSelf":"Pro plan","urlHint":"/pro","interactive":true,"duplicateCount":4}} -> D
{"role":"img","accName":"Portrait of CEO Jane Doe","context":{"adjacentVisibleTextNoSelf":"Jane Doe, Chief Executive Officer","urlHint":"/ceo.jpg","interactive":false,"duplicateCount":1}} -> E
{"role":"img","accName":"magnifying glass icon","context":{"adjacentVisibleTextNoSelf":"","urlHint":"/icons/search.svg","interactive":true,"duplicateCount":1}} -> F
{"role":"img","accName":"A high-resolution minimalist photograph bathed in warm sunlight evoking synergy.","context":{"adjacentVisibleTextNoSelf":"","urlHint":"/hero.jpg","interactive":false,"duplicateCount":1}} -> G

Output ONE uppercase letter (A-G) only."""


def pick_teacher_model() -> tuple[str, str, bool, int]:
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3) if torch.cuda.is_available() else 0
    major_cc = torch.cuda.get_device_capability()[0] if torch.cuda.is_available() else 8
    dtype = "bfloat16" if major_cc >= 8 else "half"
    if vram_gb >= 60:
        return "Qwen/Qwen3-32B", dtype, False, 1536
    if vram_gb >= 21:
        return "Qwen/Qwen3-32B-AWQ", "half", (major_cc < 8), 1536
    return "Qwen/Qwen3-14B-AWQ", "half", True, 1280


def score_batch(llm: LLM, tokenizer, rows: list[dict]) -> list[dict]:
    prompts = []
    for r in rows:
        user_msg = json.dumps({"role": r["role"], "accName": r["accName"], "context": r["context"]}, ensure_ascii=False)
        prompts.append(
            tokenizer.apply_chat_template(
                [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_msg}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        )
    outputs = llm.generate(prompts, SamplingParams(max_tokens=1, temperature=0.0, logprobs=20))
    letters = [k for k, _ in CLASSES]
    results = []
    for r, out in zip(rows, outputs):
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
        results.append({**r, "teacher_label": top, "teacher_probs": probs})
    return results


def load_disjoint_clean_photos(limit: int = 1200) -> list[dict]:
    """Pull clean photo captions from Mozilla/alt-text-validation offsets 0..1799 (disjoint from 2000..2800 eval)."""
    clean: list[dict] = []
    for off in range(0, 1800, 100):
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
            probs = {name: 0.003 for _, name in CLASSES}
            probs["ok"] = 0.982
            clean.append({
                "site": f"photo-train-{str(r.get('dataset', 'pexels')).lower()}-{off // 200}",
                "role": "img",
                "accName": alt,
                "context": {"adjacentVisibleTextNoSelf": "", "urlHint": "", "interactive": False, "duplicateCount": 1},
                "teacher_label": "ok",
                "teacher_probs": probs,
            })
            if len(clean) >= limit:
                return clean
    return clean


def build_synthetic_augmentations() -> list[dict]:
    rng = random.Random(2026)
    out: list[dict] = []
    icons = [
        ("magnifying glass", "/icons/search.svg", "Search"),
        ("hamburger three bars", "/icons/nav.svg", "Open menu"),
        ("trash bin symbol", "/icons/trash.svg", "Delete row"),
        ("cog gear shape", "/icons/prefs.svg", "Preferences"),
        ("envelope outline", "/icons/mail.svg", "Contact support"),
        ("left arrow triangle", "/icons/prev.svg", "Previous page"),
        ("plus sign circle", "/icons/add.svg", "Add item"),
        ("heart outline graphic", "/icons/fav.svg", "Save favorite"),
        ("padlock icon", "/icons/lock.svg", "Security settings"),
        ("bell drawing", "/icons/alert.svg", "Alerts"),
        ("home house silhouette", "/icons/home.svg", "Go home"),
        ("pencil drawing", "/icons/edit.svg", "Edit profile"),
        ("download arrow graphic", "/icons/dl.svg", "Export CSV"),
        ("eye symbol", "/icons/show.svg", "Reveal password"),
        ("X cross mark", "/icons/x.svg", "Dismiss banner"),
        ("woman smiling at desk", "/careers", "Explore open roles"),
        ("smiling people holding coffee", "/about", "Meet our team"),
        ("stack of coins picture", "/pricing", "View pricing plans"),
    ]
    for i in range(14):
        for vis, url, fn_label in icons:
            site = f"synth-vis-{i}.test"
            out.append({"site": site, "role": "img", "accName": f"{vis} icon" if i % 2 == 0 else f"blue {vis}", "context": {"adjacentVisibleTextNoSelf": "", "urlHint": url, "interactive": True, "duplicateCount": 1}})
            out.append({"site": site, "role": "img", "accName": fn_label, "context": {"adjacentVisibleTextNoSelf": "", "urlHint": url, "interactive": True, "duplicateCount": 1}})

    brands = [
        "PhotoLab Pro", "Banner Studios", "ClickFlow Analytics", "ImageWorks Cloud",
        "IconCraft UI", "LogoMaker AI", "GraphicsHub Docs", "ClickCart Checkout",
        "BannerGrid Layout", "PhotoSync Backup", "Contact us", "Call us",
        "Read more about our annual report", "View Q3 financial summary",
    ]
    for i, b in enumerate(brands * 8):
        role = "link" if b in ("Contact us", "Call us", "Read more about our annual report", "View Q3 financial summary") else "img"
        out.append({"site": f"synth-ok-{i % 10}.test", "role": role, "accName": b, "context": {"adjacentVisibleTextNoSelf": "", "urlHint": "/page", "interactive": True, "duplicateCount": 1}})

    filenames = ["DSC_4821.JPG", "IMG_0094.png", "hero_bg_final_v3", "ArrowDownIcon", "screenshot_20260412.webp", "nav_logo_dark", "card_thumb_02", "CloseModalBtn", "https://cdn.site.org/a.png", "20261102_004"]
    for i, fn in enumerate(filenames * 10):
        out.append({"site": f"synth-fn-{i % 10}.test", "role": "img", "accName": fn, "context": {"adjacentVisibleTextNoSelf": "", "urlHint": f"/assets/{fn}", "interactive": False, "duplicateCount": 1, "isDownload": False}})
        if fn.endswith((".png", ".JPG", ".webp")):
            out.append({"site": f"synth-dl-{i % 10}.test", "role": "img", "accName": fn, "context": {"adjacentVisibleTextNoSelf": "Download", "urlHint": f"/files/{fn}", "interactive": True, "duplicateCount": 1, "isDownload": True}})

    generics = ["image", "photo", "banner", "logo", "icon", "placeholder", "image of our office", "photo of team", "graphic of chart", "cliquez ici", "mehr erfahren", "leer más", "voir plus", "詳細はこちら", "자세히 보기", "heading", "untitled"]
    for i, g in enumerate(generics * 10):
        role = "link" if g in ("cliquez ici", "mehr erfahren", "leer más", "voir plus", "詳細はこちら", "자세히 보기") else ("heading" if g == "heading" else "img")
        out.append({"site": f"synth-gen-{i % 10}.test", "role": role, "accName": g, "context": {"adjacentVisibleTextNoSelf": "", "urlHint": "/p", "interactive": role == "link", "duplicateCount": 1}})

    ambig = [("Learn more", 4), ("Read more", 6), ("Click here", 2), ("Details", 5), ("More", 3), ("Edit", 8), ("View", 6), ("Select", 5), ("Go", 2), ("Here", 2)]
    for i, (txt, dup) in enumerate(ambig * 12):
        out.append({"site": f"synth-amb-{i % 10}.test", "role": "link" if i % 2 == 0 else "button", "accName": txt, "context": {"adjacentVisibleTextNoSelf": "Product card", "urlHint": f"/item/{i}", "interactive": True, "duplicateCount": dup}})

    red_pairs = [
        ("Headshot of CTO Alex Rivera", "Alex Rivera, Chief Technology Officer"),
        ("Sunset at Golden Gate Bridge", "Golden Gate Bridge during sunset"),
        ("Red canvas sneakers", "Canvas Sneakers in Red - $89"),
        ("Annual sales bar graph", "Bar graph of annual sales"),
        ("Conference keynote speaker on stage", "Keynote speaker addressing the conference stage"),
        ("Mountain lake reflection in autumn", "Autumn reflection across a mountain lake"),
        ("Office lobby photo", "Office lobby photo"),
    ]
    for i, (alt, adj) in enumerate(red_pairs * 14):
        out.append({"site": f"synth-red-{i % 10}.test", "role": "img", "accName": alt, "context": {"adjacentVisibleTextNoSelf": adj, "urlHint": "/img.jpg", "interactive": False, "duplicateCount": 1}})

    slops = [
        "A high-resolution, photorealistic editorial photograph capturing sleek architectural minimalism bathed in soft ambient morning sunlight evoking digital excellence.",
        "This vibrant illustration depicts a diverse team of smiling innovators collaborating seamlessly around a glowing futuristic dashboard symbolizing cloud growth.",
        "A stunning wide-angle cinematic photograph showcasing a modern workspace bathed in warm natural tones representing effortless productivity and forward momentum.",
        "The image shows a brightly lit contemporary retail interior with neatly arranged merchandise displays designed to inspire customer delight and modern living.",
        "A sleek modern isometric digital render illustrating seamless cloud infrastructure synergy and next-generation enterprise scalability in luminous gradients.",
    ]
    for i, s in enumerate(slops * 18):
        out.append({"site": f"synth-slop-{i % 10}.test", "role": "img", "accName": s, "context": {"adjacentVisibleTextNoSelf": "", "urlHint": "/hero.webp", "interactive": False, "duplicateCount": 1}})

    rng.shuffle(out)
    return out


def main() -> None:
    spec = importlib.util.spec_from_file_location("m2w", "colab/02_stream_dom_and_teacher.py")
    m2w_mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(m2w_mod)

    out_dir = Path("data/colab")
    train_pool_path = out_dir / "mind2web_train_pool.jsonl"
    if not train_pool_path.exists():
        m2w_mod.stream_mind2web(out_dir, max_samples=12000)

    eval_rows = [json.loads(l) for l in open("data/eval_all.jsonl", encoding="utf-8") if l.strip()]
    m2w_rows = [json.loads(l) for l in open(train_pool_path, encoding="utf-8") if l.strip()]
    by_role = {k: [r for r in m2w_rows if r["role"] == k] for k in ("img", "button", "link", "heading")}
    print("Mind2Web pool counts by role:", {k: len(v) for k, v in by_role.items()})

    balanced_m2w = by_role["img"][:1500] + by_role["button"][:900] + by_role["link"][:900] + by_role["heading"][:700]
    synth = build_synthetic_augmentations()
    clean_photos = load_disjoint_clean_photos(limit=1200)
    print(f"Prepared: {len(balanced_m2w)} Mind2Web + {len(synth)} synthetic + {len(clean_photos)} disjoint clean photos")

    model_id, dtype, eager, max_len = pick_teacher_model()
    print(f"Selected teacher: {model_id} (dtype={dtype}, eager={eager}, max_len={max_len})")
    llm = LLM(model=model_id, dtype=dtype, gpu_memory_utilization=0.90, max_model_len=max_len, enforce_eager=eager)
    tok = llm.get_tokenizer()

    ev_scored = score_batch(llm, tok, eval_rows)
    moz_fpr = 1.0
    for suite in ("w3c-act", "accessguru", "mozilla-alt", "brand-and-context-traps", "ALL"):
        sub = ev_scored if suite == "ALL" else [r for r in ev_scored if r["suite"] == suite]
        y_true = [1 if r["expectedFail"] else 0 for r in sub]
        y_pred = [0 if r["teacher_label"] == "ok" else 1 for r in sub]
        fp = sum(1 for a, b in zip(y_true, y_pred) if a == 0 and b == 1)
        tn = sum(1 for a, b in zip(y_true, y_pred) if a == 0 and b == 0)
        fpr = fp / max(fp + tn, 1)
        if suite == "mozilla-alt":
            moz_fpr = fpr
        print(
            f"V2 TEACHER [{suite:23s}] N={len(sub):3d} "
            f"P={precision_score(y_true, y_pred, zero_division=0)*100:5.1f}% "
            f"R={recall_score(y_true, y_pred, zero_division=0)*100:5.1f}% "
            f"F1={f1_score(y_true, y_pred, zero_division=0)*100:5.1f}% "
            f"FPR={fpr*100:5.1f}%"
        )
    status = "PASS" if moz_fpr <= 0.15 else "WARN_HIGH_MOZ_FPR"
    print(f"TEACHER_GATE_STATUS: {status} (moz_fpr={moz_fpr*100:.1f}%)")

    to_label = balanced_m2w + synth
    labeled = score_batch(llm, tok, to_label)
    combined = labeled + clean_photos
    print("Combined train label distribution:", dict(Counter(r["teacher_label"] for r in combined)))
    out_path = out_dir / "train_v2_teacher_probs.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for r in combined:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Saved {len(combined)} rows to {out_path}")


if __name__ == "__main__":
    main()
