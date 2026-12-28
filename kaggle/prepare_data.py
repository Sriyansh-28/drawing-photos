"""Runs on Kaggle without a GPU: fetch the drawings once, so training runs can reuse them.

scripts/kaggle_push.py puts our code in CODE (a zipped, base64 text).
"""

import base64
import io
import os
import subprocess
import sys
import zipfile

CODE = "__CODE__"

zipfile.ZipFile(io.BytesIO(base64.b64decode(CODE))).extractall("/tmp/code")
OUT = "/kaggle/working"
os.makedirs(f"{OUT}/results", exist_ok=True)


def run(command: str) -> None:
    print("$", command, flush=True)
    subprocess.run([sys.executable, *command.split()], cwd=OUT, check=True,
                   env=os.environ | {"PYTHONPATH": "/tmp/code"})


run("/tmp/code/scripts/fetch_data.py open100")
run("/tmp/code/scripts/fetch_data.py synthetic")
run("/tmp/code/scripts/fetch_data.py dataset_pid --limit 100")
run("/tmp/code/scripts/list_labels.py")
