"""Score saved detections and write a CSV: python scripts/score.py clean

Reads results/predictions/<name>/, writes results/scores_<name>.csv. The ranges are the middle
95% over 1000 rounds of drawing whole sheets with replacement.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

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

# Classes with at least 20 examples in the 12 real drawings. There are only 16 pumps.
SCORED = [c for c in CLASSES if c != "pump"]


def matches_for(prediction: Path, data: Path) -> dict[str, Matches]:
    """Compare one image's detections with its true boxes, class by class."""
    truth = load_drawing(data / f"open100/{prediction.stem}.graphml")
    found = json.loads(prediction.read_text())
    result = {}
    for name in CLASSES:
        mine = [f for f in found if f["label"] == name]
        result[name] = match(
            np.array([f["box"] for f in mine], dtype=float).reshape(-1, 4),
            np.array([f["score"] for f in mine], dtype=float),
            truth.boxes[[label == name for label in truth.labels]],
        )
    return result


def summary(images: list[dict[str, Matches]]) -> dict[str, tuple[float, float, float, int]]:
    """AP, precision, recall and number of true symbols for each class, then the averages."""
    rows = {}
    for name in CLASSES:
        joined = join([image[name] for image in images])
        rows[name] = (average_precision(joined), *precision_recall(joined), joined.truths)
    for title, names in (("mean of scored classes", SCORED), ("mean of all 7 classes", CLASSES)):
        with_truth = [rows[n] for n in names if rows[n][3] > 0]
        ap, precision, recall = (float(np.nanmean([r[i] for r in with_truth])) for i in range(3))
        rows[title] = (ap, precision, recall, sum(r[3] for r in with_truth))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()

    files = sorted((args.results / "predictions" / args.name).glob("*.json"))
    images = [matches_for(f, args.data) for f in files]
    scores = summary(images)
    rounds = [summary([images[i] for i in picks]) for picks in resample(len(images))]

    out = args.results / f"scores_{args.name}.csv"
    with open(out, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["class", "ap50", "ap50_low", "ap50_high", "precision", "recall",
                         "symbols", "drawings"])
        for name, (ap, precision, recall, symbols) in scores.items():
            low, high = interval(np.array([r[name][0] for r in rounds]))
            row = [name, *(round(v, 3) for v in (ap, low, high, precision, recall)), symbols,
                   len(images)]
            writer.writerow(row)
            print("  ".join(f"{v!s:<22}" if i == 0 else f"{v!s:<7}" for i, v in enumerate(row)))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
