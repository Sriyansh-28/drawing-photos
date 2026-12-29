"""Send a job from kaggle/ to a private Kaggle notebook.

    python scripts/kaggle_push.py prepare_data --user me            # once, needs no GPU
    python scripts/kaggle_push.py train --user me --folds 1,2
    python scripts/kaggle_push.py train --user me --folds 1,2 --photo-like  # measurement 4
    python scripts/kaggle_push.py predict_photos --user me --simulated
    python scripts/kaggle_push.py predict_photos --user me          # real photos, uploaded before

The job file and our own code go up as one script, so nothing has to be public first.
Afterwards: kaggle kernels output me/drawing-photos-train-clean-1-2 -p runs/kaggle
"""

import argparse
import base64
import io
import json
import shutil
import subprocess
import zipfile
from pathlib import Path


def pack_code() -> str:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for folder in ("drawing_photos", "scripts"):
            for path in sorted(Path(folder).glob("*.py")):
                archive.write(path, path.as_posix())
    return base64.b64encode(buffer.getvalue()).decode()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job")
    parser.add_argument("--folds", default="", help="for training, such as 1,2")
    parser.add_argument("--photo-like", action="store_true", help="train with distorted drawings")
    parser.add_argument("--simulated", action="store_true", help="make the photos on Kaggle")
    parser.add_argument("--user", required=True, help="your Kaggle user name")
    args = parser.parse_args()

    kind = "photo_like" if args.photo_like else "clean"
    job = f"train-{kind}-{args.folds}" if args.job == "train" else args.job
    if args.simulated:
        job = "predict-simulated"
    title = f"drawing-photos-{job}".replace("_", "-").replace(",", "-")
    folder = Path("runs/kaggle_upload") / title
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    source = Path(f"kaggle/{args.job}.py").read_text(encoding="utf-8")
    source = source.replace("__CODE__", pack_code()).replace("__FOLDS__", args.folds)
    source = source.replace("__KIND__", kind)
    source = source.replace("__SET__", "simulated" if args.simulated else "")
    (folder / "job.py").write_text(source, encoding="utf-8")
    gpu = args.job != "prepare_data"
    sources = {"train": {"kernel_sources": [f"{args.user}/drawing-photos-prepare-data"]},
               "predict_photos": {"dataset_sources": [f"{args.user}/drawing-photos-weights"]}}
    if not args.simulated:
        sources["predict_photos"]["dataset_sources"].append(f"{args.user}/drawing-photos-photos")
    (folder / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{args.user}/{title}", "title": title, "code_file": "job.py",
        "language": "python", "kernel_type": "script", "is_private": True,
        "enable_gpu": gpu, "enable_internet": True,
    } | sources.get(args.job, {})))
    accelerator = ["--accelerator", "NvidiaTeslaT4"] if gpu else []
    subprocess.run(["kaggle", "kernels", "push", "-p", str(folder), *accelerator], check=True)


if __name__ == "__main__":
    main()
