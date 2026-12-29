"""Score saved detections and write results/scores_<name>.csv.

    python scripts/score.py clean
    python scripts/score.py raw --labels photos/labels
    python scripts/score.py straight --labels photos/labels_straight
    python scripts/score.py raw --labels photos/simulated/labels --set simulated

Photos are scored all together and for each photo type. Ranges are the middle 95% over 1000
rounds of drawing whole sheets with replacement, together with all photos of each sheet. For
photos, "drop" is the clean AP minus the photo AP, both taken from the same sheets every round.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from drawing_photos.folds import drawing_number
from drawing_photos.labels import CLASSES, load_drawing
from drawing_photos.metrics import (
    Matches,
    average_precision,
    interval,
    join,
    match,
    precision_recall,
    resample,
)
from drawing_photos.transfer import upright_boxes

# Classes with at least 20 examples in the 12 real drawings. There are only 16 pumps.
SCORED = [c for c in CLASSES if c != "pump"]
MEAN = "mean of scored classes"
TYPES = ["all", "flat", "angle", "shadow", "far", "folded"]

Image = dict[str, Matches]
Row = tuple[float, float, float, int]


def load_truth(stem: str, labels: Path | None, data: Path) -> tuple[np.ndarray, list[str]]:
    """True boxes of a clean drawing, or of a photo if a folder with photo labels is given."""
    if labels is None:
        drawing = load_drawing(data / f"open100/{stem}.graphml")
        return drawing.boxes, drawing.labels
    items = json.loads((labels / f"{stem}.json").read_text())
    return upright_boxes(np.array([i["corners"] for i in items])), [i["label"] for i in items]


def matches_for(prediction: Path, labels: Path | None, data: Path) -> Image:
    """Compare one image's detections with its true boxes, class by class."""
    boxes, names = load_truth(prediction.stem, labels, data)
    found = json.loads(prediction.read_text())
    result = {}
    for name in CLASSES:
        mine = [f for f in found if f["label"] == name]
        result[name] = match(
            np.array([f["box"] for f in mine], dtype=float).reshape(-1, 4),
            np.array([f["score"] for f in mine], dtype=float),
            boxes[[label == name for label in names]],
        )
    return result


def summary(images: list[Image]) -> dict[str, Row]:
    """AP, precision, recall and number of true symbols for each class, then the averages."""
    rows: dict[str, Row] = {}
    for name in CLASSES:
        joined = join([image[name] for image in images])
        rows[name] = (average_precision(joined), *precision_recall(joined), joined.truths)
    for title, names in ((MEAN, SCORED), ("mean of all 7 classes", CLASSES)):
        with_truth = [rows[n] for n in names if rows[n][3] > 0]
        ap, precision, recall = (
            float(np.mean([r[i] for r in with_truth if not np.isnan(r[i])] or [np.nan]))
            for i in range(3))
        rows[title] = (ap, precision, recall, sum(r[3] for r in with_truth))
    return rows


def resampled(sheets: dict[int, list[Image]]) -> list[dict[str, Row]]:
    """The summary of every round. Sorted sheets and a fixed seed make rounds comparable."""
    numbers = sorted(sheets)
    return [summary([image for i in picks for image in sheets[numbers[i]]])
            for picks in resample(len(numbers))]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--labels", type=Path, help="photo labels; leave out for clean drawings")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--set", default="", help="'simulated' to score the simulated photos")
    args = parser.parse_args()

    def by_sheet(folder: Path, labels: Path | None, kind: str = "all") -> dict[int, list[Image]]:
        sheets: dict[int, list[Image]] = {}
        for path in sorted(folder.glob("*.json")):
            if kind == "all" or path.stem.endswith(kind):
                images = sheets.setdefault(drawing_number(path), [])
                images.append(matches_for(path, labels, args.data))
        return sheets

    clean = by_sheet(args.results / "predictions/clean", None) if args.labels else {}
    table = []
    for kind in TYPES if args.labels else ["all"]:
        sheets = by_sheet(args.results / args.set / "predictions" / args.name, args.labels, kind)
        if not sheets:
            continue
        scores, rounds = summary([i for images in sheets.values() for i in images]), \
            resampled(sheets)
        if clean:
            same = {n: clean[n] for n in sheets}  # fails if a sheet has no clean result
            clean_scores = summary([i for images in same.values() for i in images])
            clean_rounds = resampled(same)
        for name, (ap, precision, recall, symbols) in scores.items():
            low, high = interval(np.array([r[name][0] for r in rounds]))
            row = {"photo_type": kind if args.labels else "clean", "class": name,
                   "ap50": ap, "ap50_low": low, "ap50_high": high,
                   "precision": precision, "recall": recall}
            if clean:
                drops = np.array([c[name][0] - r[name][0]
                                  for c, r in zip(clean_rounds, rounds, strict=True)])
                row["drop"] = clean_scores[name][0] - ap
                row["drop_low"], row["drop_high"] = interval(drops)
            row = {k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}
            table.append(row | {"symbols": symbols, "sheets": len(sheets)})

    out = args.results / args.set / f"scores_{args.name}.csv"
    with open(out, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    for row in table:
        print("  ".join(f"{v!s:<{22 if k == 'class' else 9}}" for k, v in row.items()))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
