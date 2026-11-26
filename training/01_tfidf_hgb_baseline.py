"""Baseline C: Deterministic Rules + Char/Word TF-IDF + Linear/HGB with strict --group site CV."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import GroupKFold


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_numeric_features(rows: list[dict]) -> np.ndarray:
    feats = []
    for r in rows:
        name = (r.get("accName") or "").strip()
        ctx = r.get("context") or {}
        adj = (ctx.get("adjacentVisibleTextNoSelf") or "").strip()
        url = (ctx.get("urlHint") or "").strip()
        role = r.get("role") or "img"
        feats.append([
            float(role == "img"),
            float(role == "link"),
            float(role == "button"),
            float(role == "heading"),
            float(role == "input"),
            float(bool(ctx.get("interactive"))),
            float(bool(ctx.get("isDownload"))),
            float(min(int(ctx.get("duplicateCount", 1)), 20)),
            float(np.log1p(len(name))),
            float(len(name.split())),
            float(np.log1p(len(adj))),
            float(bool(adj) and name.lower() in adj.lower()),
            float(bool(url)),
            float("." in name and any(name.lower().endswith(ext) for ext in (".jpg", ".jpeg", ".png", ".svg", ".webp", ".gif", ".pdf"))),
        ])
    return np.asarray(feats, dtype=np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/eval_all.jsonl"))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--fp-weight", type=float, default=3.0, help="Asymmetric class weight on negative (ok) class to keep CI FPR low.")
    args = parser.parse_args()

    rows = load_jsonl(args.data)
    texts = [
        f"[{r['role']}] {r['accName']} | adj: {r['context'].get('adjacentVisibleTextNoSelf', '')} | url: {r['context'].get('urlHint', '')}"
        for r in rows
    ]
    y = np.array([1 if r["expectedFail"] else 0 for r in rows], dtype=np.int32)
    groups = np.array([r["site"] for r in rows])

    unique_sites = len(set(groups))
    n_splits = min(args.folds, unique_sites)
    gkf = GroupKFold(n_splits=n_splits)

    oof_probs = np.zeros(len(rows), dtype=np.float32)
    for train_idx, val_idx in gkf.split(texts, y, groups):
        word_vec = TfidfVectorizer(ngram_range=(1, 2), max_features=4000, sublinear_tf=True)
        char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=4000, sublinear_tf=True)

        tr_txt = [texts[i] for i in train_idx]
        va_txt = [texts[i] for i in val_idx]
        num = build_numeric_features(rows)

        X_tr = hstack([word_vec.fit_transform(tr_txt), char_vec.fit_transform(tr_txt), csr_matrix(num[train_idx])])
        X_va = hstack([word_vec.transform(va_txt), char_vec.transform(va_txt), csr_matrix(num[val_idx])])

        clf = LogisticRegression(max_iter=1000, class_weight={0: args.fp_weight, 1: 1.0}, C=2.0)
        clf.fit(X_tr, y[train_idx])
        oof_probs[val_idx] = clf.predict_proba(X_va)[:, 1]

    for thresh in (0.5, 0.7, 0.85, 0.92):
        preds = (oof_probs >= thresh).astype(np.int32)
        fp = int(((preds == 1) & (y == 0)).sum())
        tn = int(((preds == 0) & (y == 0)).sum())
        fpr = fp / max(fp + tn, 1)
        print(
            f"Baseline C (TF-IDF+Linear, --group site {n_splits}-fold) @t={thresh:.2f}: "
            f"P={precision_score(y, preds, zero_division=0)*100:.1f}%  "
            f"R={recall_score(y, preds, zero_division=0)*100:.1f}%  "
            f"F1={f1_score(y, preds, zero_division=0)*100:.1f}%  "
            f"FPR={fpr*100:.1f}%"
        )


if __name__ == "__main__":
    main()
