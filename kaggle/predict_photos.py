"""Runs on Kaggle: find symbols on all photos, for measurements 2, 3 and 4.

The photos and the weights come from two private datasets, see scripts/kaggle_upload.py.
scripts/kaggle_push.py puts our code in CODE (a zipped, base64 text).
"""

import base64
import io
import os
import subprocess
import sys
import zipfile
from pathlib import Path

CODE = "__CODE__"

zipfile.ZipFile(io.BytesIO(base64.b64decode(CODE))).extractall("/tmp/code")


def folder(name: str) -> Path:
    return next(p for p in Path("/kaggle/input").rglob(name) if p.is_dir())


def start(name: str, weights: str, images: str, gpu: int) -> subprocess.Popen[bytes]:
    command = [sys.executable, "scripts/predict.py", "--weights", str(folder(weights)),
               "--images", str(folder(images)), "--name", name,
               "--out", "/kaggle/working/predictions"]
    print("$", *command, flush=True)
    return subprocess.Popen(command, cwd="/tmp/code", env=os.environ | {
        "PYTHONPATH": "/tmp/code", "CUDA_VISIBLE_DEVICES": str(gpu)})


# Measurement 2 on one GPU, and 3 on the other. Then measurement 4.
for jobs in ([("raw", "clean", "raw"), ("straight", "clean", "straight")],
             [("straight_photo_like", "photo_like", "straight")]):
    running = [start(*job, gpu) for gpu, job in enumerate(jobs)]
    if any([p.wait() for p in running]):
        sys.exit("a step failed, see the output above")
