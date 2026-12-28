"""Runs on Kaggle: train folds, then find symbols on their clean test drawings.

scripts/kaggle_push.py puts our code in CODE (a zipped, base64 text), the folds in FOLDS and
the kind of training, clean or photo_like, in KIND.
"""

import base64
import io
import os
import subprocess
import sys
import zipfile
from pathlib import Path

CODE = "__CODE__"
FOLDS = "__FOLDS__".split(",")
KIND = "__KIND__"

zipfile.ZipFile(io.BytesIO(base64.b64decode(CODE))).extractall("/tmp/code")
OUT = "/kaggle/working"
environment = os.environ | {"PYTHONPATH": "/tmp/code"}


def start(command: str, gpu: str = "") -> subprocess.Popen[bytes]:
    print("$", command, flush=True)
    return subprocess.Popen([sys.executable, *command.split()], cwd="/tmp/code",
                            env=environment | {"CUDA_VISIBLE_DEVICES": gpu})


def wait(processes: list[subprocess.Popen[bytes]]) -> None:
    if any([p.wait() for p in processes]):
        sys.exit("a step failed, see the output above")


# The drawings come from the output of the prepare_data notebook, attached under /kaggle/input.
data = next(Path("/kaggle/input").rglob("open100")).parent
print("data in", data, {p.name: len(list(p.iterdir())) for p in data.iterdir()}, flush=True)

# One fold per GPU. Kaggle's free machine has two.
option = " --photo-like" if KIND == "photo_like" else ""
wait([start(f"scripts/train.py --fold {fold} --data {data} --out {OUT}/{KIND}{option}", str(gpu))
      for gpu, fold in enumerate(FOLDS)])
name = "clean" if KIND == "clean" else "clean_photo_like"
wait([start(f"scripts/predict.py --weights {OUT}/{KIND} --images {data}/open100 --name {name} "
            f"--folds {fold} --out {OUT}/predictions", str(gpu))
      for gpu, fold in enumerate(FOLDS)])
