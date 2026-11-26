"""Generate a self-contained Colab A100 notebook for Tier-2 `accname-deep` WebGPU ONNX specialist."""
from __future__ import annotations

import base64
import json
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent.parent


def pack_file(path: Path) -> str:
    return base64.b64encode(zlib.compress(path.read_bytes(), level=9)).decode("ascii")


def main() -> None:
    bundle: dict[str, str] = {
        "training/v5/train_accname_deep.py": pack_file(ROOT / "train_accname_deep.py"),
        "training/v4/eval/eval_accname.jsonl": pack_file(REPO / "training/v4/eval/eval_accname.jsonl"),
    }
    ext_path = REPO / "eval/.cache/external_neg_eval.jsonl"
    if ext_path.exists():
        bundle["eval/.cache/external_neg_eval.jsonl"] = pack_file(ext_path)

    bundle_json = json.dumps(bundle)

    cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# gpu-a11y v5 Tier-2 `accname-deep` Specialist Training (A100 -> WebGPU ONNX int8)\n",
                "\n",
                "- Bakeoff: `BAAI/bge-small-en-v1.5` (MIT, ~33 MB int8 ONNX) vs `cross-encoder/mmarco-mMiniLMv2-L6-H384-v1` (Apache-2.0, multilingual)\n",
                "- Real-first `Mind2Web` + `Reduced-A11y-CUA` + programmatic counterfactual twins (strict 0% eval overlap)\n",
                "- Pairwise Margin Loss + Temperature Scaling + Mondrian Conformal calibration (`<= 2.5%` FPR)\n",
                "- Exports directly to `@huggingface/transformers` WebGPU ONNX int8 format\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import base64, json, zlib, subprocess\n",
                "from pathlib import Path\n",
                "\n",
                f"BUNDLE = json.loads({bundle_json!r})\n",
                "for rel, b64 in BUNDLE.items():\n",
                "    p = Path(rel)\n",
                "    p.parent.mkdir(parents=True, exist_ok=True)\n",
                "    p.write_bytes(zlib.decompress(base64.b64decode(b64)))\n",
                "print('Unpacked', len(BUNDLE), 'v5 files.')\n",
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
                "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'transformers', 'datasets', 'onnx', 'onnxruntime', 'onnxscript'], check=True)\n",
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
                "env = {**os.environ, 'PYTHONUNBUFFERED': '1'}\n",
                "p = subprocess.run([sys.executable, 'training/v5/train_accname_deep.py', '--epochs', '4', '--batch-size', '64'], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)\n",
                "print(p.stdout[-10000:])\n",
                "if p.returncode != 0:\n",
                "    raise RuntimeError(f'train_accname_deep failed ({p.returncode}):\\n' + p.stdout[-4000:])\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import json, zipfile\n",
                "from pathlib import Path\n",
                "from IPython.display import HTML, display\n",
                "from google.colab import files\n",
                "\n",
                "out_root = Path('weights_v5_deep/accname-deep')\n",
                "meta = json.loads((out_root / 'gpu_a11y_meta.json').read_text())\n",
                "zip_path = Path('accname_deep_v5_onnx.zip')\n",
                "with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:\n",
                "    for p in out_root.rglob('*'):\n",
                "        if p.is_file():\n",
                "            zf.write(p, arcname=str(p.relative_to(out_root)))\n",
                "print(f'Zipped ONNX specialist: {zip_path} ({zip_path.stat().st_size / (1024*1024):.2f} MB)')\n",
                "print(json.dumps(meta, indent=2))\n",
                "display(HTML(f'<textarea id=\"v5_meta\" style=\"width:1px;height:1px;opacity:0\">{json.dumps(meta)}</textarea><div id=\"v5_done\">V5_READY</div>'))\n",
                "files.download(str(zip_path))\n",
            ],
        },
    ]

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "colab": {"provenance": [], "gpuType": "A100"},
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "language_info": {"name": "python"},
            "accelerator": "GPU",
        },
        "cells": cells,
    }
    out = ROOT / "v5_accname_deep_colab.ipynb"
    out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print(f"Wrote Colab notebook: {out} ({out.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
