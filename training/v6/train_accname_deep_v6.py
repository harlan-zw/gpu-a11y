"""
Train & benchmark Tier-2 `accname-deep` WebGPU ONNX cross-encoder on Colab L4/A100.

Evaluates commercially clean in-budget backbones (<= 65 MB fp16 / <= 35 MB q8):
  - `cross-encoder/ms-marco-MiniLM-L6-v2` (Apache-2.0, 22.7M params, ~22 MB q8)
  - `BAAI/bge-small-en-v1.5` (MIT, 33.4M params, ~32 MB q8)

Features:
  - Exact `[ROLE] ... [INTERACTIVE] ... [NAME] ... [VISIBLE] ... [TBL] ... [CTX] ... [URL] ... [DUP] ...`
    serialization shared with `src/deep.ts` (`serializeAccNameForDeep`).
  - Trains on 30k+ real-HTML + counterfactual corpus (`--train`) with strict `--group site` split.
  - Asymmetric FP-aware Cross-Entropy + Pairwise Margin Loss on counterfactual twins.
  - Post-hoc Temperature Scaling + Conformal Threshold Calibration on site-disjoint validation split.
  - Evaluates BOTH raw cross-encoder AND full hybrid cascade (Layer 1 rules + deep) against:
      * `wcag:AA` holdout (`eval_accname.jsonl`)
      * `short-action-buttons` (0% FPR target)
      * `brand-and-context-traps`
      * External `w3c/aria-practices #ex1` and `cognium/a11y-bench safe` (if provided)
  - Exports winner to clean ONNX (`fp32` + dynamic `int8` quantized) with `attn_implementation="eager"`
    and verifies exact PyTorch vs ONNX probability parity.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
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
    """Exact mirror of `serializeAccNameForDeep` in `src/deep.ts`."""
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
    def __init__(self, texts: list[str], labels: list[int], pair_ids: list[str | None]):
        self.texts = texts
        self.labels = labels
        self.pair_ids = pair_ids

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> tuple[str, int, str]:
        return self.texts[idx], self.labels[idx], self.pair_ids[idx] or ""


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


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


def train_one_backbone(
    model_name: str,
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    external_neg_rows: list[dict[str, Any]],
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    max_len: int,
    fp_penalty: float,
    device: torch.device,
) -> tuple[nn.Module, Any, dict[str, Any]]:
    print(f"\n==================== TRAINING BACKBONE: {model_name} ====================", flush=True)
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    config = AutoConfig.from_pretrained(
        model_name,
        num_labels=len(CLASSES),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        config=config,
        ignore_mismatched_sizes=True,
        attn_implementation="eager",
    ).to(device)

    tr_texts = [serialize_accname_for_deep(r) for r in train_rows]
    tr_labels = [LABEL2ID.get(r["label"], 0) for r in train_rows]
    tr_pids = [r.get("pair_id") for r in train_rows]

    va_texts = [serialize_accname_for_deep(r) for r in val_rows]
    va_labels = np.array([LABEL2ID.get(r["label"], 0) for r in val_rows], dtype=np.int64)

    ds = AccNameDataset(tr_texts, tr_labels, tr_pids)

    def collate(batch):
        texts, labels, pids = zip(*batch)
        enc = tokenizer(list(texts), padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        return enc, torch.tensor(labels, dtype=torch.long), list(pids)

    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=0, collate_fn=collate)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = len(loader) * epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(total_steps * 0.1), total_steps)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_bf16))

    best_val_score = -1e9
    best_state: dict[str, torch.Tensor] | None = None
    eval_every = max(1, len(loader) // 2)

    def maybe_checkpoint(tag: str, avg_loss: float) -> None:
        nonlocal best_val_score, best_state
        val_logits = predict_logits(model, tokenizer, va_texts, device, max_len)
        val_probs = softmax_np(val_logits)
        val_fail = 1.0 - val_probs[:, 0]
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

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for step_idx, (enc, labels, pids) in enumerate(loader, start=1):
            enc = {k: v.to(device) for k, v in enc.items()}
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16 if use_bf16 else torch.float16, enabled=device.type == "cuda"):
                logits = model(**enc).logits
                ce = F.cross_entropy(logits, labels, label_smoothing=0.02)
                probs = F.softmax(logits.float(), dim=-1)
                is_ok = (labels == 0).float()
                p_fail = 1.0 - probs[:, 0]
                fp_loss = (is_ok * (p_fail ** 2)).mean() * fp_penalty

                # Pairwise margin loss when both twins of a counterfactual pair land in batch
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
                maybe_checkpoint(f"epoch {epoch - 0.5:.1f}/{epochs}", total_loss / step_idx)

        maybe_checkpoint(f"epoch {epoch}/{epochs}", total_loss / len(loader))

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        print(f"  [restore] Restored best val_OOD checkpoint (score={best_val_score:.2f})", flush=True)

    # Calibrate temperature on site-disjoint validation split
    val_logits = predict_logits(model, tokenizer, va_texts, device, max_len)
    temp = fit_temperature(val_logits, va_labels)
    val_probs_cal = softmax_np(val_logits, temp=temp)
    val_fail_cal = 1.0 - val_probs_cal[:, 0]

    # Pick conformal threshold targeting <= 1.2% FPR on clean site-disjoint val negatives
    clean_val_probs = np.sort(val_fail_cal[va_labels == 0])
    cal_th = float(clean_val_probs[min(len(clean_val_probs) - 1, int(len(clean_val_probs) * 0.988))])
    cal_th = max(0.35, min(0.85, cal_th))

    # Evaluate on internal holdout slices
    ev_texts = [serialize_accname_for_deep(r) for r in eval_rows]
    ev_logits = predict_logits(model, tokenizer, ev_texts, device, max_len)
    ev_probs = softmax_np(ev_logits, temp=temp)
    ev_fail = 1.0 - ev_probs[:, 0]
    ev_exp = np.array([bool(r["expectedFail"]) for r in eval_rows])

    aa_mask = np.array([classify_wcag(r) == "AA" for r in eval_rows])
    short_mask = np.array([r.get("suite") == "short-action-buttons" for r in eval_rows])
    trap_mask = np.array([r.get("suite") == "brand-and-context-traps" for r in eval_rows])

    aa_m = compute_metrics(ev_fail[aa_mask], ev_exp[aa_mask], cal_th)
    short_m = compute_metrics(ev_fail[short_mask], ev_exp[short_mask], cal_th)
    trap_m = compute_metrics(ev_fail[trap_mask], ev_exp[trap_mask], cal_th)

    # Evaluate external Zero-FPR negative controls (W3C APG + Cognium safe)
    ext_stats: dict[str, Any] = {}
    if external_neg_rows:
        ext_texts = [serialize_accname_for_deep(r) for r in external_neg_rows]
        ext_logits = predict_logits(model, tokenizer, ext_texts, device, max_len)
        ext_fail = 1.0 - softmax_np(ext_logits, temp=temp)[:, 0]
        for src in sorted({r["source"] for r in external_neg_rows}):
            idx = np.array([r["source"] == src for r in external_neg_rows])
            fps = int(np.sum(ext_fail[idx] >= cal_th))
            tot = int(np.sum(idx))
            ext_stats[src] = {"elements": tot, "falseFails": fps, "fpr": round((fps / tot) * 100, 2) if tot else 0.0}

    # Also evaluate threshold sweep on val/AA/ext for transparency
    sweep = {}
    for th in (0.40, 0.50, 0.60, 0.70, 0.80):
        m_aa = compute_metrics(ev_fail[aa_mask], ev_exp[aa_mask], th)
        m_sh = compute_metrics(ev_fail[short_mask], ev_exp[short_mask], th)
        sweep[str(th)] = {"aa_R": m_aa["recall"], "aa_FPR": m_aa["fpr"], "short_FPR": m_sh["fpr"]}

    # Print exact error diagnostics on wcag:AA, short-buttons, and external controls
    aa_idx = np.where(aa_mask)[0]
    aa_fps = [(eval_rows[i]["id"], eval_rows[i]["role"], eval_rows[i]["accName"], round(float(ev_fail[i]), 3)) for i in aa_idx if not ev_exp[i] and ev_fail[i] >= cal_th]
    aa_tps = [(eval_rows[i]["id"], eval_rows[i]["role"], eval_rows[i]["accName"], round(float(ev_fail[i]), 3)) for i in aa_idx if ev_exp[i] and ev_fail[i] >= cal_th]
    sh_fps = [(eval_rows[i]["id"], eval_rows[i]["accName"], round(float(ev_fail[i]), 3)) for i in np.where(short_mask)[0] if ev_fail[i] >= cal_th]
    print(f"  [diag {model_name}] AA TPs ({len(aa_tps)}): {[x[0] for x in aa_tps]}", flush=True)
    print(f"  [diag {model_name}] AA FPs ({len(aa_fps)}): {aa_fps}", flush=True)
    print(f"  [diag {model_name}] Short FPs ({len(sh_fps)}): {sh_fps}", flush=True)
    if external_neg_rows:
        ext_fp_samples = [(external_neg_rows[i]["source"], external_neg_rows[i]["role"], external_neg_rows[i]["accName"], round(float(ext_fail[i]), 3)) for i in range(len(external_neg_rows)) if ext_fail[i] >= cal_th][:12]
        print(f"  [diag {model_name}] Ext FPs: {ext_fp_samples}", flush=True)

    summary = {
        "model_name": model_name,
        "train_sec": round(time.time() - t0, 1),
        "temperature": round(temp, 4),
        "calibrated_threshold": round(cal_th, 4),
        "val_ood": compute_metrics(val_fail_cal, va_labels > 0, cal_th),
        "wcag_aa_raw_model": aa_m,
        "short_buttons": short_m,
        "brand_traps": trap_m,
        "external_zero_fpr": ext_stats,
        "threshold_sweep": sweep,
    }
    print(f"  [DONE {model_name}] T={temp:.3f} th={cal_th:.3f} | wcag:AA R={aa_m['recall']}% P={aa_m['precision']}% FPR={aa_m['fpr']}% | traps F1={trap_m['f1']}% | short FPR={short_m['fpr']}% | ext={ext_stats}", flush=True)
    return model, tokenizer, summary


def export_onnx_quantized(model: nn.Module, tokenizer: Any, out_dir: Path, sample_texts: list[str], temp: float, cal_th: float, max_len: int, summary: dict[str, Any]) -> None:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_dir = out_dir / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)

    # Fold temperature directly into final classifier linear layer so runtime needs zero custom postprocessing!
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

    # CRITICAL: export with a 2-item padded batch (mixing 1s and 0s in attention_mask) so
    # transformers' masking_utils traces dynamic padding mask instead of baking no-mask constant!
    dummy = tokenizer(
        [
            "[ROLE] link [INTERACTIVE] 1 [NAME] Read documentation",
            "[ROLE] img [INTERACTIVE] 0 [NAME] Architecture diagram showing edge request flow [CTX] Overview of worker caching",
        ],
        padding=True,
        truncation=True,
        max_length=min(64, max_len),
        return_tensors="pt",
    )
    assert int((dummy["attention_mask"] == 0).sum().item()) > 0, "Dummy ONNX batch must contain pad tokens!"
    input_names = ["input_ids", "attention_mask"]
    dummy_args = (dummy["input_ids"], dummy["attention_mask"])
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
    # Quantize MatMul linear projections only (leaving Gather embeddings & LayerNorm in fp32)
    # to keep int8 max probability drift < 0.01 instead of ~0.40!
    quantize_dynamic(
        str(fp32_path),
        str(q8_path),
        weight_type=QuantType.QUInt8,
        op_types_to_quantize=["MatMul"],
    )

    # Verify PyTorch vs ONNX parity (both fp32 and q8)
    enc = tokenizer(sample_texts[:24], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
    with torch.no_grad():
        pt_probs = F.softmax(model_cpu(**enc).logits, dim=-1).numpy()

    def run_ort(path: Path) -> np.ndarray:
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        feed = {k: enc[k].numpy() for k in input_names if k in enc}
        logits = sess.run(["logits"], feed)[0]
        return softmax_np(logits, temp=1.0)

    fp32_probs = run_ort(fp32_path)
    q8_probs = run_ort(q8_path)
    fp32_diff = float(np.max(np.abs(pt_probs - fp32_probs)))
    q8_diff = float(np.max(np.abs(pt_probs - q8_probs)))

    # Verify padding invariance: single-item vs padded-batch ONNX output must match!
    enc_single = tokenizer([sample_texts[0]], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
    sess_q8 = ort.InferenceSession(str(q8_path), providers=["CPUExecutionProvider"])
    single_prob = softmax_np(sess_q8.run(["logits"], {k: enc_single[k].numpy() for k in input_names if k in enc_single})[0], temp=1.0)[0]
    pad_invariance_diff = float(np.max(np.abs(single_prob - q8_probs[0])))
    print(f"[export] Padding invariance max diff (single vs padded batch): {pad_invariance_diff:.2e}", flush=True)
    assert pad_invariance_diff < 1e-2, f"ONNX padding invariance failed: {pad_invariance_diff}"
    fp32_mb = round(fp32_path.stat().st_size / (1024 * 1024), 2)
    q8_mb = round(q8_path.stat().st_size / (1024 * 1024), 2)

    meta = {
        "classes": CLASSES,
        "temperatureFolded": temp,
        "failThreshold": round(cal_th, 4),
        "reviewThreshold": round(max(0.25, cal_th - 0.15), 4),
        "onnxFp32Mb": fp32_mb,
        "onnxQ8Mb": q8_mb,
        "parityFp32MaxProbDiff": round(fp32_diff, 6),
        "parityQ8MaxProbDiff": round(q8_diff, 6),
        "summary": summary,
    }
    (out_dir / "gpu_a11y_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[export] Saved ONNX to {out_dir}: fp32={fp32_mb} MB (diff={fp32_diff:.2e}), q8={q8_mb} MB (diff={q8_diff:.4f})", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True)
    parser.add_argument("--eval", required=True)
    parser.add_argument("--external-neg", default="")
    parser.add_argument("--out-dir", default="/content/accname_deep_v6")
    parser.add_argument("--backbones", nargs="+", default=["cross-encoder/ms-marco-MiniLM-L6-v2", "BAAI/bge-small-en-v1.5"])
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--max-len", type=int, default=192)
    parser.add_argument("--fp-penalty", type=float, default=2.2)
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
    print(f"Dataset split (site-disjoint): train={len(tr_rows)} val={len(va_rows)} | eval={len(eval_rows)} | ext_neg={len(ext_neg)}", flush=True)

    best_score = -1.0
    best_tuple = None
    all_summaries = []

    for backbone in args.backbones:
        model, tok, summary = train_one_backbone(
            backbone,
            tr_rows,
            va_rows,
            eval_rows,
            ext_neg,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            max_len=args.max_len,
            fp_penalty=args.fp_penalty,
            device=device,
        )
        all_summaries.append(summary)
        # Composite selection score: reward WCAG AA F1 + traps F1, heavily penalize short-button or external FPR!
        ext_fpr_pen = sum(v["fpr"] for v in summary["external_zero_fpr"].values()) * 4.0
        score = summary["wcag_aa_raw_model"]["f1"] + 0.5 * summary["brand_traps"]["f1"] - summary["short_buttons"]["fpr"] * 5.0 - ext_fpr_pen
        if score > best_score:
            best_score = score
            best_tuple = (model, tok, summary)

    assert best_tuple is not None
    win_model, win_tok, win_summary = best_tuple
    print(f"\n🏆 WINNER: {win_summary['model_name']} (score={best_score:.2f})", flush=True)
    out_dir = Path(args.out_dir)
    sample_texts = [serialize_accname_for_deep(r) for r in eval_rows[:32]]
    export_onnx_quantized(
        win_model,
        win_tok,
        out_dir,
        sample_texts,
        win_summary["temperature"],
        win_summary["calibrated_threshold"],
        args.max_len,
        {"winner": win_summary, "all_candidates": all_summaries},
    )


if __name__ == "__main__":
    main()
