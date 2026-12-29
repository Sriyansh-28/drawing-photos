"""Move the boxes onto every photo in photos/images and measure the leftover error.

Writes
    photos/labels/05_flat.json      box corners and class names, in photo pixels
    results/transfer_error.csv      leftover error of every photo, in millimetres on paper
    runs/raw/05_flat.jpg            the photo with its markers painted over
    runs/review/05_flat.jpg         the photo with its boxes, to look at

With --set simulated the same happens in photos/simulated, runs/simulated and results/simulated.
There the true place of every box is known, so the moved boxes are also compared with it.
"""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from drawing_photos.folds import drawing_number
from drawing_photos.labels import load_drawing, load_image
from drawing_photos.metrics import iou_table
from drawing_photos.sheet import make_layout
from drawing_photos.transfer import (
    find_markers,
    fit,
    hide_markers,
    leftover_error,
    move_boxes,
    upright_boxes,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit-mm", type=float, help="flag photos with a larger worst error")
    parser.add_argument("--set", default="", help="'simulated' to work on the simulated photos")
    args = parser.parse_args()
    photos, runs, results = (Path(p) / args.set for p in ("photos", "runs", "results"))
    for folder in (photos / "labels", runs / "raw", runs / "review", results):
        folder.mkdir(parents=True, exist_ok=True)

    rows = []
    for path in sorted((photos / "images").glob("*.jpg")):
        number, folded = drawing_number(path), path.stem.endswith("folded")
        drawing = load_drawing(Path(f"data/open100/{number}.graphml"))
        height, width = load_image(drawing.image_path).shape[:2]
        layout, photo = make_layout(number, width, height), load_image(path)
        markers = find_markers(cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY))
        mapping = fit(layout, markers, folded)
        errors = list(leftover_error(layout, markers, folded).values())
        corners = move_boxes(mapping, drawing.boxes)

        (photos / f"labels/{path.stem}.json").write_text(json.dumps([
            {"label": label, "corners": c.round(1).tolist()}
            for label, c in zip(drawing.labels, corners, strict=True)]))
        cv2.imwrite(str(runs / "raw" / path.name), hide_markers(photo, layout, mapping),
                    [cv2.IMWRITE_JPEG_QUALITY, 95])
        review = photo.copy()
        cv2.polylines(review, list(np.round(corners).astype(np.int32)), True, (0, 0, 230), 3)
        cv2.imwrite(str(runs / "review" / path.name), review)
        rows.append({
            "photo": path.stem, "markers": len(markers),
            "median_error_mm": round(float(np.median(errors)), 3),
            "worst_error_mm": round(max(errors), 3),
            "flagged": "" if args.limit_mm is None else max(errors) > args.limit_mm,
        })
        truth = photos / f"truth/{path.stem}.json"
        if truth.exists():
            real = np.array(json.loads(truth.read_text()))
            overlap = iou_table(upright_boxes(corners), upright_boxes(real)).diagonal()
            rows[-1] |= {"median_box_iou": round(float(np.median(overlap)), 3),
                         "worst_box_iou": round(float(overlap.min()), 3)}
        print(*rows[-1].values(), sep="\t")
    if not rows:
        raise SystemExit(f"no photos in {photos / 'images'}")
    with open(results / "transfer_error.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
