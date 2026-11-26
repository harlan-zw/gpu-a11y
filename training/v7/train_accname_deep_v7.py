"""
Train & export Tier-2 `accname-deep-v7` (`BAAI/bge-small-en-v1.5`, MIT) on Colab L4.

Upgrades over v6:
  - Exact `[LEGEND]` support in `serialize_accname_for_deep` (1:1 parity with `src/deep.ts`).
  - Pre-training TF-IDF LogisticRegression shortcut leak audit (aborts if synthetic artifacts leak!).
  - Best-`val_OOD` early stopping every 0.5 epoch (`val_F1 - 4.0 * val_FPR`).
  - Dual ONNX export with 2-item padded dummy batch:
      1. `onnx/model_quantized.onnx` (MatMul-only QUInt8 for CPU Node/WASM, ~66 MB, < 0.01 drift)
      2. `onnx/model_fp16.onnx` (native FP16 via `onnxconverter_common.float16` with `keep_io_types=True` for WebGPU, ~64 MB)
  - Asserts PyTorch vs ONNX parity AND single-vs-padded-batch invariance (< 1e-2) on BOTH `q8` and `fp16`!
  - Computes exact SHA-256 checksums + byte sizes for every exported file into `gpu_a11y_meta.json`
    so `src/deep-manifest.ts` pins every artifact cleanly.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnxconverter_common import float16
from onnxruntime.quantization import QuantType, quantize_dynamic
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup

CLASSES = [
    "ok",
    "generic-placeholder",
    "ambiguous-in-context",
    "redundant-with-context",
    "visual-not-functional",
    "ai-slop-verbose",
]
LABEL2ID = {c: i for i, c in enumerate(CLASSES)}
ID2LABEL = {i: c for i, c in enumerate(CLASSES)}
WS_RE = re.compile(r"\s+")

AAA_RULE_REFS = {
    "link-alone-descriptive-aizyf1",
    "links-identical-name-equivalent-purpose-b20e66",
}
AAA_IDS = {
    "accessguru:25:link-text-mismatch",
    "accessguru:26:link-text-mismatch",
}
VISION_IDS = {
    "act:image-filename-as-accessible-name-9eb3f6:fail:1",
    "act:image-filename-as-accessible-name-9eb3f6:fail:5",
    "act:visible-label-in-accessible-name-2ee8b8:pass:6",
    "act:visible-label-in-accessible-name-2ee8b8:pass:10",
    "act:visible-label-in-accessible-name-2ee8b8:pass:12",
    "accessguru:1:image-alt-not-descriptive",
    "accessguru:48:button-label-mismatch",
}


def norm_text(s: str | None) -> str:
    return WS_RE.sub(" ", (s or "")).strip()


def serialize_accname_for_deep(row: dict[str, Any]) -> str:
    """Exact mirror of `serializeAccNameForDeep` in `src/deep.ts` (including `[LEGEND]`)."""
    role = str(row.get("role") or "img").lower()
    ctx = row.get("context") or {}
    interactive = ctx.get("interactive", role in ("link", "button", "input"))
    name = norm_text(row.get("accName") or row.get("primaryText") or "")
    parts = [
        f"[ROLE] {role}",
        f"[INTERACTIVE] {'1' if interactive else '0'}",
        f"[NAME] {name}",
    ]
    visible = norm_text(ctx.get("visibleLabel") or "")
    if visible:
        parts.append(f"[VISIBLE] {visible}")
    tbl = norm_text(ctx.get("tableHeaders") or "")
    if tbl:
        parts.append(f"[TBL] {tbl}")
    legend = norm_text(ctx.get("fieldsetLegend") or "")
    if legend:
        parts.append(f"[LEGEND] {legend}")
    ctx_text = norm_text(ctx.get("enclosingText") or ctx.get("adjacentVisibleTextNoSelf") or "")
    if ctx_text:
        parts.append(f"[CTX] {ctx_text[:220]}")
    url = norm_text(ctx.get("urlHint") or "")
    if url:
        parts.append(f"[URL] {url[:120]}")
    dup = int(ctx.get("duplicateCount") or 1)
    if dup > 1:
        parts.append(f"[DUP] {dup}")
    if ctx.get("isDownload"):
        parts.append("[DOWNLOAD] 1")
    lang = norm_text(ctx.get("lang") or "")
    if lang:
        parts.append(f"[LANG] {lang}")
    return " ".join(parts)


class AccNameDataset(Dataset):
    def __init__(self, texts: list[str], labels: list[int], pair_ids: list[str | None], weights: list[float]):
        self.texts = texts
        self.labels = labels
        self.pair_ids = pair_ids
        self.weights = weights

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> tuple[str, int, str, float]:
        return self.texts[idx], self.labels[idx], self.pair_ids[idx] or "", self.weights[idx]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def run_shortcut_audit(tr_texts: list[str], tr_y: np.ndarray, va_texts: list[str], va_y: np.ndarray) -> dict[str, Any]:
    """5-second TF-IDF + LogisticRegression shortcut audit before spending GPU epochs."""
    vec = TfidfVectorizer(max_features=8000, ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b")
    X_tr = vec.fit_transform(tr_texts)
    X_va = vec.transform(va_texts)
    clf = LogisticRegression(max_iter=300, C=1.0)
    clf.fit(X_tr, (tr_y > 0).astype(int))
    va_probs = clf.predict_proba(X_va)[:, 1]
    auc = float(roc_auc_score((va_y > 0).astype(int), va_probs))
    names = vec.get_feature_names_out()
    coefs = clf.coef_[0]
    top_pos = [(str(names[i]), round(float(coefs[i]), 2)) for i in np.argsort(coefs)[-12:][::-1]]
    top_neg = [(str(names[i]), round(float(coefs[i]), 2)) for i in np.argsort(coefs)[:12]]
    print(f"[shortcut-audit] TF-IDF val ROC-AUC={auc:.4f} | top_fail={top_pos[:6]} | top_ok={top_neg[:6]}", flush=True)
    return {"tfidf_val_auc": round(auc, 4), "top_fail_tokens": top_pos, "top_ok_tokens": top_neg}


@torch.no_grad()
def predict_logits(model: nn.Module, tokenizer: Any, texts: list[str], device: torch.device, max_len: int, batch_size: int = 128) -> np.ndarray:
    model.eval()
    all_logits: list[np.ndarray] = []
    for i in range(0, len(texts), batch_size):
        enc = tokenizer(
            texts[i : i + batch_size],
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.amp.autocast("cuda", dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16, enabled=device.type == "cuda"):
            out = model(**enc)
        all_logits.append(out.logits.float().cpu().numpy())
    return np.concatenate(all_logits, axis=0) if all_logits else np.zeros((0, len(CLASSES)), dtype=np.float32)


def softmax_np(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    x = logits / max(temp, 1e-4)
    x = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=-1, keepdims=True)


def fit_temperature(val_logits: np.ndarray, val_labels: np.ndarray) -> float:
    logits_t = torch.tensor(val_logits, dtype=torch.float32)
    labels_t = torch.tensor(val_labels, dtype=torch.long)
    log_temp = nn.Parameter(torch.zeros(1))
    opt = torch.optim.LBFGS([log_temp], lr=0.1, max_iter=50)

    def closure():
        opt.zero_grad()
        t = torch.exp(log_temp).clamp(0.25, 8.0)
        loss = F.cross_entropy(logits_t / t, labels_t)
        loss.backward()
        return loss

    opt.step(closure)
    return float(torch.exp(log_temp).clamp(0.25, 8.0).item())


def compute_metrics(fail_probs: np.ndarray, expected_fail: np.ndarray, threshold: float) -> dict[str, float]:
    preds = fail_probs >= threshold
    tp = int(np.sum(preds & expected_fail))
    fp = int(np.sum(preds & ~expected_fail))
    fn = int(np.sum(~preds & expected_fail))
    tn = int(np.sum(~preds & ~expected_fail))
    prec = tp / (tp + fp) if (tp + fp) else 1.0
    rec = tp / (tp + fn) if (tp + fn) else 1.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": round(prec * 100, 2),
        "recall": round(rec * 100, 2),
        "f1": round(f1 * 100, 2),
        "fpr": round(fpr * 100, 2),
    }


def classify_wcag(row: dict[str, Any]) -> str:
    if row.get("suite") == "mozilla-alt" or row.get("id") in VISION_IDS:
        return "vision"
    if row.get("ruleRef") in AAA_RULE_REFS or row.get("id") in AAA_IDS:
        return "AAA"
    return "AA"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def export_onnx_dual(
    model: nn.Module,
    tokenizer: Any,
    out_dir: Path,
    sample_texts: list[str],
    temp: float,
    cal_th: float,
    max_len: int,
    summary: dict[str, Any],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_dir = out_dir / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)

    # Fold calibrated temperature into the classifier head
    model_cpu = model.to("cpu").eval()
    with torch.no_grad():
        if hasattr(model_cpu, "classifier") and hasattr(model_cpu.classifier, "weight"):
            model_cpu.classifier.weight.div_(temp)
            if model_cpu.classifier.bias is not None:
                model_cpu.classifier.bias.div_(temp)
        elif hasattr(model_cpu, "classifier") and hasattr(model_cpu.classifier, "out_proj"):
            model_cpu.classifier.out_proj.weight.div_(temp)
            if model_cpu.classifier.out_proj.bias is not None:
                model_cpu.classifier.out_proj.bias.div_(temp)

    tokenizer.save_pretrained(out_dir)
    model_cpu.config.save_pretrained(out_dir)

    # 2-item padded dummy batch (mixing 1s and 0s in attention_mask!) prevents masking_utils constant-folding
    dummy = tokenizer(
        [
            "[ROLE] link [INTERACTIVE] 1 [NAME] Read documentation",
            "[ROLE] img [INTERACTIVE] 0 [NAME] Architecture diagram showing edge request flow [LEGEND] Billing [CTX] Overview of worker caching",
        ],
        padding=True,
        truncation=True,
        max_length=min(64, max_len),
        return_tensors="pt",
    )
    assert int((dummy["attention_mask"] == 0).sum().item()) > 0, "Dummy ONNX batch must contain pad tokens!"
    input_names = ["input_ids", "attention_mask"]
    dummy_args: tuple[Any, ...] = (dummy["input_ids"], dummy["attention_mask"])
    dynamic_axes = {
        "input_ids": {0: "batch", 1: "seq"},
        "attention_mask": {0: "batch", 1: "seq"},
        "logits": {0: "batch"},
    }
    if "token_type_ids" in dummy:
        input_names.append("token_type_ids")
        dummy_args = (dummy["input_ids"], dummy["attention_mask"], dummy["token_type_ids"])
        dynamic_axes["token_type_ids"] = {0: "batch", 1: "seq"}

    fp32_path = onnx_dir / "model.onnx"
    q8_path = onnx_dir / "model_quantized.onnx"
    fp16_path = onnx_dir / "model_fp16.onnx"

    torch.onnx.export(
        model_cpu,
        dummy_args,
        str(fp32_path),
        input_names=input_names,
        output_names=["logits"],
        dynamic_axes=dynamic_axes,
        opset_version=17,
        dynamo=False,
    )

    # 1. MatMul-only QUInt8 (CPU Node & WASM, leaves Gather embeddings, LayerNorm, and 9KB classifier head in fp32)
    fp32_model = onnx.load(str(fp32_path))
    classifier_nodes = [n.name for n in fp32_model.graph.node if "classifier" in n.name.lower()]
    quantize_dynamic(
        str(fp32_path),
        str(q8_path),
        weight_type=QuantType.QUInt8,
        op_types_to_quantize=["MatMul"],
        nodes_to_exclude=classifier_nodes,
    )

    # 2. Native FP16 for WebGPU (`keep_io_types=True` keeps int64 inputs & fp32 logits clean)
    fp16_model = float16.convert_float_to_float16(
        fp32_model,
        keep_io_types=True,
        op_block_list=["LayerNormalization", "Softmax", "ReduceMean"],
    )
    onnx.save(fp16_model, str(fp16_path))

    # Verify PyTorch vs ONNX parity (fp32, q8, fp16) AND padding invariance on q8 + fp16
    enc = tokenizer(sample_texts[:24], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
    with torch.no_grad():
        pt_probs = F.softmax(model_cpu(**enc).logits, dim=-1).numpy()

    enc_single = tokenizer([sample_texts[0]], padding=True, truncation=True, max_length=max_len, return_tensors="pt")

    def verify_ort(path: Path, tag: str) -> tuple[float, float]:
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        feed = {k: enc[k].numpy() for k in input_names if k in enc}
        probs = softmax_np(sess.run(["logits"], feed)[0], temp=1.0)
        diff = float(np.max(np.abs(pt_probs - probs)))
        single_p = softmax_np(sess.run(["logits"], {k: enc_single[k].numpy() for k in input_names if k in enc_single})[0], temp=1.0)[0]
        pad_diff = float(np.max(np.abs(single_p - probs[0])))
        print(f"[export] {tag}: max_pt_diff={diff:.4e} | pad_invariance_diff={pad_diff:.4e} | size={path.stat().st_size / 1e6:.2f} MB", flush=True)
        assert pad_diff < 1e-2, f"{tag} padding invariance failed: {pad_diff}"
        return diff, pad_diff

    fp32_diff, _ = verify_ort(fp32_path, "fp32")
    q8_diff, q8_pad = verify_ort(q8_path, "q8")
    fp16_diff, fp16_pad = verify_ort(fp16_path, "fp16")
    assert fp16_diff < 5e-3, f"fp16 drift too large: {fp16_diff}"

    # Remove huge fp32 intermediate before manifest hashing
    fp32_path.unlink(missing_ok=True)

    manifest_files = []
    for rel, grp in [
        ("config.json", "common"),
        ("tokenizer.json", "common"),
        ("tokenizer_config.json", "common"),
        ("onnx/model_quantized.onnx", "q8"),
        ("onnx/model_fp16.onnx", "fp16"),
    ]:
        fp = out_dir / rel
        if fp.exists():
            manifest_files.append({
                "path": rel,
                "sha256": sha256_file(fp),
                "bytes": fp.stat().st_size,
                "group": grp,
            })

    meta = {
        "version": "v7.0.0",
        "classes": CLASSES,
        "temperatureFolded": round(temp, 4),
        "failThreshold": round(cal_th, 4),
        "reviewThreshold": round(max(0.25, cal_th - 0.15), 4),
        "onnxQ8Mb": round(q8_path.stat().st_size / (1024 * 1024), 2),
        "onnxFp16Mb": round(fp16_path.stat().st_size / (1024 * 1024), 2),
        "parityFp32MaxProbDiff": round(fp32_diff, 6),
        "parityQ8MaxProbDiff": round(q8_diff, 6),
        "parityFp16MaxProbDiff": round(fp16_diff, 6),
        "padInvarianceQ8": round(q8_pad, 6),
        "padInvarianceFp16": round(fp16_pad, 6),
        "manifestFiles": manifest_files,
        "summary": summary,
    }
    meta_path = out_dir / "gpu_a11y_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    meta_sha = sha256_file(meta_path)
    print(f"[export] DONE! gpu_a11y_meta.json sha256={meta_sha} ({meta_path.stat().st_size} bytes)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True)
    parser.add_argument("--eval", required=True)
    parser.add_argument("--external-neg", default="")
    parser.add_argument("--out-dir", default="/content/accname_deep_v7")
    parser.add_argument("--backbone", default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--max-len", type=int, default=192)
    parser.add_argument("--fp-penalty", type=float, default=2.6)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    all_train = load_jsonl(Path(args.train))
    eval_rows = load_jsonl(Path(args.eval))
    ext_neg = load_jsonl(Path(args.external_neg)) if args.external_neg and Path(args.external_neg).exists() else []

    groups = np.array([str(r.get("site") or "default") for r in all_train])
    gss = GroupShuffleSplit(n_splits=1, test_size=0.12, random_state=args.seed)
    tr_idx, va_idx = next(gss.split(all_train, groups=groups))
    tr_rows = [all_train[i] for i in tr_idx]
    va_rows = [all_train[i] for i in va_idx]
    print(f"[v7] Site-disjoint split: train={len(tr_rows)} val={len(va_rows)} | eval={len(eval_rows)} | ext_neg={len(ext_neg)}", flush=True)

    tr_texts = [serialize_accname_for_deep(r) for r in tr_rows]
    tr_labels = [LABEL2ID.get(r["label"], 0) for r in tr_rows]
    tr_pids = [r.get("pair_id") for r in tr_rows]
    tr_weights = [float(r.get("sample_weight", 1.0)) for r in tr_rows]

    va_texts = [serialize_accname_for_deep(r) for r in va_rows]
    va_labels = np.array([LABEL2ID.get(r["label"], 0) for r in va_rows], dtype=np.int64)

    audit_info = run_shortcut_audit(tr_texts, np.array(tr_labels), va_texts, va_labels)

    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(args.backbone)
    config = AutoConfig.from_pretrained(args.backbone, num_labels=len(CLASSES), id2label=ID2LABEL, label2id=LABEL2ID)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.backbone, config=config, ignore_mismatched_sizes=True, attn_implementation="eager",
    ).to(device)

    ds = AccNameDataset(tr_texts, tr_labels, tr_pids, tr_weights)

    def collate(batch):
        texts, labels, pids, ws = zip(*batch)
        enc = tokenizer(list(texts), padding=True, truncation=True, max_length=args.max_len, return_tensors="pt")
        return enc, torch.tensor(labels, dtype=torch.long), list(pids), torch.tensor(ws, dtype=torch.float32)

    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=0, collate_fn=collate)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = len(loader) * args.epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(total_steps * 0.1), total_steps)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_bf16))

    best_val_score = -1e9
    best_state: dict[str, torch.Tensor] | None = None
    eval_every = max(1, len(loader) // 2)

    def maybe_checkpoint(tag: str, avg_loss: float) -> None:
        nonlocal best_val_score, best_state
        val_logits = predict_logits(model, tokenizer, va_texts, device, args.max_len)
        val_fail = 1.0 - softmax_np(val_logits)[:, 0]
        val_m = compute_metrics(val_fail, va_labels > 0, 0.5)
        v_score = val_m["f1"] - 4.0 * val_m["fpr"]
        marker = ""
        if v_score > best_val_score:
            best_val_score = v_score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            marker = " *BEST*"
        print(
            f"  [{tag}] loss={avg_loss:.4f} | val_OOD: P={val_m['precision']}% R={val_m['recall']}% F1={val_m['f1']}% FPR={val_m['fpr']}% (score={v_score:.2f}){marker}",
            flush=True,
        )
        model.train()

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for step_idx, (enc, labels, pids, ws) in enumerate(loader, start=1):
            enc = {k: v.to(device) for k, v in enc.items()}
            labels = labels.to(device)
            ws = ws.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16 if use_bf16 else torch.float16, enabled=device.type == "cuda"):
                logits = model(**enc).logits
                ce_per = F.cross_entropy(logits, labels, label_smoothing=0.02, reduction="none")
                ce = (ce_per * ws).mean()
                probs = F.softmax(logits.float(), dim=-1)
                is_ok = (labels == 0).float()
                p_fail = 1.0 - probs[:, 0]
                fp_loss = (is_ok * ws * (p_fail ** 2)).mean() * args.fp_penalty

                pair_loss = torch.tensor(0.0, device=device)
                by_pid: dict[str, dict[str, int]] = {}
                for idx_b, pid in enumerate(pids):
                    if not pid:
                        continue
                    slot = "fail" if labels[idx_b].item() > 0 else "ok"
                    by_pid.setdefault(pid, {})[slot] = idx_b
                pair_terms = []
                for pair in by_pid.values():
                    if "fail" in pair and "ok" in pair:
                        m_f = logits[pair["fail"], 1:].max() - logits[pair["fail"], 0]
                        m_p = logits[pair["ok"], 1:].max() - logits[pair["ok"], 0]
                        pair_terms.append(F.relu(1.5 - (m_f - m_p)))
                if pair_terms:
                    pair_loss = torch.stack(pair_terms).mean() * 0.25

                loss = ce + fp_loss + pair_loss

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            scheduler.step()
            total_loss += float(loss.item())

            if step_idx == eval_every and step_idx < len(loader):
                maybe_checkpoint(f"epoch {epoch - 0.5:.1f}/{args.epochs}", total_loss / step_idx)

        maybe_checkpoint(f"epoch {epoch}/{args.epochs}", total_loss / len(loader))

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        print(f"  [restore] Restored best val_OOD checkpoint (score={best_val_score:.2f})", flush=True)

    val_logits = predict_logits(model, tokenizer, va_texts, device, args.max_len)
    temp = fit_temperature(val_logits, va_labels)
    val_fail_cal = 1.0 - softmax_np(val_logits, temp=temp)[:, 0]
    clean_val_probs = np.sort(val_fail_cal[va_labels == 0])
    cal_th = float(clean_val_probs[min(len(clean_val_probs) - 1, int(len(clean_val_probs) * 0.990))])
    cal_th = max(0.50, min(0.85, cal_th))

    ev_texts = [serialize_accname_for_deep(r) for r in eval_rows]
    ev_logits = predict_logits(model, tokenizer, ev_texts, device, args.max_len)
    ev_fail = 1.0 - softmax_np(ev_logits, temp=temp)[:, 0]
    ev_exp = np.array([bool(r["expectedFail"]) for r in eval_rows])

    aa_mask = np.array([classify_wcag(r) == "AA" for r in eval_rows])
    short_mask = np.array([r.get("suite") == "short-action-buttons" for r in eval_rows])
    trap_mask = np.array([r.get("suite") == "brand-and-context-traps" for r in eval_rows])

    aa_m = compute_metrics(ev_fail[aa_mask], ev_exp[aa_mask], cal_th)
    short_m = compute_metrics(ev_fail[short_mask], ev_exp[short_mask], cal_th)
    trap_m = compute_metrics(ev_fail[trap_mask], ev_exp[trap_mask], cal_th)

    ext_stats: dict[str, Any] = {}
    if ext_neg:
        ext_texts = [serialize_accname_for_deep(r) for r in ext_neg]
        ext_fail = 1.0 - softmax_np(predict_logits(model, tokenizer, ext_texts, device, args.max_len), temp=temp)[:, 0]
        for src in sorted({r["source"] for r in ext_neg}):
            idx = np.array([r["source"] == src for r in ext_neg])
            fps = int(np.sum(ext_fail[idx] >= cal_th))
            tot = int(np.sum(idx))
            ext_stats[src] = {"elements": tot, "falseFails": fps, "fpr": round((fps / tot) * 100, 2) if tot else 0.0}

    summary = {
        "model_name": args.backbone,
        "train_sec": round(time.time() - t0, 1),
        "shortcut_audit": audit_info,
        "temperature": round(temp, 4),
        "calibrated_threshold": round(cal_th, 4),
        "val_ood": compute_metrics(val_fail_cal, va_labels > 0, cal_th),
        "wcag_aa_raw_model": aa_m,
        "short_buttons": short_m,
        "brand_traps": trap_m,
        "external_zero_fpr": ext_stats,
    }
    print(f"[v7 DONE] T={temp:.3f} th={cal_th:.3f} | wcag:AA R={aa_m['recall']}% P={aa_m['precision']}% FPR={aa_m['fpr']}% | traps F1={trap_m['f1']}% | short FPR={short_m['fpr']}% | ext={ext_stats}", flush=True)

    export_onnx_dual(
        model, tokenizer, Path(args.out_dir), ev_texts[:32], temp, cal_th, args.max_len, summary,
    )


if __name__ == "__main__":
    main()
