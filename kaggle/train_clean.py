"""Runs on Kaggle: train folds on clean drawings and find symbols on the clean test drawings.

scripts/kaggle_push.py puts our code in CODE (a zipped, base64 text) and the folds in FOLDS.
"""

import base64
import io
import os
import subprocess
import sys
import zipfile

CODE = "__CODE__"
FOLDS = "__FOLDS__".split(",")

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


wait([start("scripts/fetch_data.py open100"), start("scripts/fetch_data.py synthetic"),
      start("scripts/fetch_data.py dataset_pid --limit 100")])
os.makedirs("/tmp/code/results", exist_ok=True)
wait([start("scripts/list_labels.py")])
os.rename("/tmp/code/results/label_counts.csv", f"{OUT}/label_counts.csv")

# One fold per GPU. Kaggle's free machine has two.
wait([start(f"scripts/train.py --fold {fold} --out {OUT}/clean", str(gpu))
      for gpu, fold in enumerate(FOLDS)])
wait([start(f"scripts/predict.py --weights {OUT}/clean --images data/open100 --name clean "
            f"--folds {fold} --out {OUT}/predictions", str(gpu))
      for gpu, fold in enumerate(FOLDS)])
