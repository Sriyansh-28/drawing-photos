"""Straighten every photo in runs/raw by its page edges, and move the labels along.

Writes runs/straight/, photos/labels_straight/ and results/straighten.csv. If no page is found
the photo is used as it is, because a real system would have to do the same. With --set simulated
all of this happens in the folders of the simulated photos.
"""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from drawing_photos.labels import load_image
from drawing_photos.straighten import straighten
from drawing_photos.transfer import apply


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--set", default="", help="'simulated' to work on the simulated photos")
    args = parser.parse_args()
    photos, runs, results = (Path(p) / args.set for p in ("photos", "runs", "results"))
    images, labels = runs / "straight", photos / "labels_straight"
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in sorted((runs / "raw").glob("*.jpg")):
        photo = load_image(path)
        items = json.loads((photos / f"labels/{path.stem}.json").read_text())
        result = straighten(photo)
        if result is not None:
            photo, matrix = result
            for item in items:
                item["corners"] = apply(matrix, np.array(item["corners"])).round(1).tolist()
        cv2.imwrite(str(images / path.name), photo, [cv2.IMWRITE_JPEG_QUALITY, 95])
        (labels / f"{path.stem}.json").write_text(json.dumps(items))
        rows.append([path.stem, result is not None])
        print(path.stem, "page found" if result is not None else "NO PAGE FOUND, used as it is")
    with open(results / "straighten.csv", "w", newline="", encoding="utf-8") as file:
        csv.writer(file).writerows([["photo", "page_found"], *rows])


if __name__ == "__main__":
    main()
