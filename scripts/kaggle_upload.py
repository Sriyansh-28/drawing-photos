"""Send folders to a private Kaggle dataset, so a notebook with a GPU can use them.

    python scripts/kaggle_upload.py weights weights/clean weights/photo_like --user me --new
    python scripts/kaggle_upload.py photos runs/raw runs/straight --user me --new

Leave out --new to replace a dataset that is already there. Only weights and JPEGs are sent, and
a JPEG with any metadata in it stops the upload.
"""

import argparse
import json
import shutil
import subprocess
from pathlib import Path

from PIL import Image


def check_no_metadata(path: Path) -> None:
    with Image.open(path) as image:
        if len(image.getexif()) or {"exif", "xmp", "comment"} & set(image.info):
            raise SystemExit(f"{path} has metadata in it, nothing was uploaded")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=["weights", "photos"])
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--user", required=True, help="your Kaggle user name")
    parser.add_argument("--new", action="store_true", help="the first time only")
    args = parser.parse_args()

    title = f"drawing-photos-{args.name}"
    upload = Path("runs/kaggle_upload") / title
    shutil.rmtree(upload, ignore_errors=True)
    count = 0
    for folder in args.folders:
        (upload / folder.name).mkdir(parents=True)
        for path in sorted([*folder.glob("*.pt"), *folder.glob("*.jpg")]):
            if path.suffix == ".jpg":
                check_no_metadata(path)
            shutil.copy(path, upload / folder.name)
            count += 1
    if count == 0:
        raise SystemExit("no weights or photos in these folders")
    (upload / "dataset-metadata.json").write_text(json.dumps({
        "id": f"{args.user}/{title}", "title": title, "licenses": [{"name": "CC-BY-SA-4.0"}]}))
    # A new dataset is private unless --public is given, and we never give it. Old versions are
    # deleted, so a photo that was retaken does not stay online.
    action = ["create"] if args.new else ["version", "-m", "update", "--delete-old-versions"]
    subprocess.run(["kaggle", "datasets", *action, "-p", str(upload), "--dir-mode", "zip"],
                   check=True)
    print(count, "files sent")


if __name__ == "__main__":
    main()
