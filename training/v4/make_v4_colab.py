"""Generate a self-contained Colab L4 notebook for v4 Frontier Multi-Head training."""
from __future__ import annotations

import base64
import json
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def pack_file(path: Path) -> str:
    return base64.b64encode(zlib.compress(path.read_bytes(), level=9)).decode("ascii")


def main() -> None:
    bundle = {
        "training/v4/features_v4.py": pack_file(ROOT / "features_v4.py"),
        "training/v4/prepare_train_v4.py": pack_file(ROOT / "prepare_train_v4.py"),
        "training/v4/train_v4_multihead.py": pack_file(ROOT / "train_v4_multihead.py"),
        "training/v4/eval/eval_accname.jsonl": pack_file(ROOT / "eval/eval_accname.jsonl"),
        "training/v4/eval/eval_aria_label.jsonl": pack_file(ROOT / "eval/eval_aria_label.jsonl"),
        "training/v4/eval/eval_aria_description.jsonl": pack_file(ROOT / "eval/eval_aria_description.jsonl"),
        "training/v4/eval/eval_aria_live.jsonl": pack_file(ROOT / "eval/eval_aria_live.jsonl"),
    }
    bundle_json = json.dumps(bundle)

    cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# gpu-a11y v4 Frontier Multi-Head Training (L4 / A100)\n",
                "\n",
                "- Shared `Model2Vec` (`minishlab/blink-8M` vs `BAAI/bge-base-en-v1.5` ablation) + Char Hash + Hadamard/AbsDiff + FiLM Pre-RMSNorm ResMLP\n",
                "- 4 heads: `accname`, `aria-label`, `aria-description`, `aria-live`\n",
                "- 2-prompt consensus teacher (`Qwen3-14B-AWQ` on L4 / `Qwen3-32B` on A100) on Mind2Web + Reduced-A11y-CUA + Mozilla clean photos\n",
                "- Cleanlab OOF pruning + Counterfactual Pairwise Margin Loss + Per-Row Int8 QAT (STE) + Mondrian Conformal Calibration\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import base64, json, zlib, subprocess, sys\n",
                "from pathlib import Path\n",
                "\n",
                f"BUNDLE = json.loads({bundle_json!r})\n",
                "for rel, b64 in BUNDLE.items():\n",
                "    p = Path(rel)\n",
                "    p.parent.mkdir(parents=True, exist_ok=True)\n",
                "    p.write_bytes(zlib.decompress(base64.b64decode(b64)))\n",
                "print('Unpacked', len(BUNDLE), 'v4 files.')\n",
                "subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv'], check=True)\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import subprocess, sys\n",
                "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'vllm', 'datasets', 'huggingface_hub', 'model2vec[distill]', 'scikit-learn'], check=True)\n",
                "print('Dependencies installed.')\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import os, subprocess, sys\n",
                "env = {**os.environ, 'PYTHONPATH': 'training/v4', 'PYTHONUNBUFFERED': '1'}\n",
                "p = subprocess.run([sys.executable, 'training/v4/prepare_train_v4.py', '--out-dir', 'data/v4', '--eval-dir', 'training/v4/eval'], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)\n",
                "print(p.stdout[-6000:])\n",
                "if p.returncode != 0:\n",
                "    raise RuntimeError(f'prepare_train_v4 failed ({p.returncode}):\\n' + p.stdout[-3000:])\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import os, subprocess, sys\n",
                "env = {**os.environ, 'PYTHONPATH': 'training/v4', 'PYTHONUNBUFFERED': '1'}\n",
                "p = subprocess.run([sys.executable, 'training/v4/train_v4_multihead.py', '--train-dir', 'data/v4', '--eval-dir', 'training/v4/eval', '--out-weights', 'weights_v4', '--max-vocab', '10000', '--word-dim', '96', '--epochs', '22', '--fp-penalty', '5.5'], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)\n",
                "print(p.stdout[-8000:])\n",
                "if p.returncode != 0:\n",
                "    raise RuntimeError(f'train_v4_multihead failed ({p.returncode}):\\n' + p.stdout[-3000:])\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import base64, zipfile\n",
                "from pathlib import Path\n",
                "from IPython.display import HTML, display\n",
                "\n",
                "zip_path = Path('trained_weights_v4.zip')\n",
                "with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:\n",
                "    for name in ('gpu_a11y_v4_int8.bin', 'meta_v4.json', 'parity_v4.json'):\n",
                "        p = Path('weights_v4') / name\n",
                "        zf.write(p, arcname=name)\n",
                "\n",
                "b64 = base64.b64encode(zip_path.read_bytes()).decode('ascii')\n",
                "print(f'Archive ready: {zip_path} ({zip_path.stat().st_size/1024:.1f} KB, b64 len={len(b64)})')\n",
                "display(HTML(f'<textarea id=\"w_v4_b64\" style=\"width:1px;height:1px;opacity:0\">{b64}</textarea><div id=\"w_v4_done\">V4_READY</div>'))\n",
            ],
        },
    ]

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "colab": {
                "provenance": [],
                "gpuType": "L4",
            },
            "kernelspec": {
                "name": "python3",
                "display_name": "Python 3",
            },
            "language_info": {"name": "python"},
            "accelerator": "GPU",
        },
        "cells": cells,
    }

    out = ROOT / "v4_frontier_colab.ipynb"
    out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print(f"Wrote self-contained Colab notebook: {out} ({out.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    main()
