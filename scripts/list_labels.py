"""Count every label name in the data and save results/label_counts.csv."""

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from drawing_photos.labels import CLASSES, read_all_boxes


def main() -> None:
    rows = []
    for part in sorted(p for p in Path("data").iterdir() if p.is_dir()):
        sides: dict[str, list[float]] = defaultdict(list)
        drawings: dict[str, set[str]] = defaultdict(set)
        for graphml in part.glob("*.graphml"):
            boxes, labels = read_all_boxes(graphml)
            for box, label in zip(boxes, labels, strict=True):
                sides[label].append(max(box[2] - box[0], box[3] - box[1]))
                drawings[label].add(graphml.stem)
        for label in sorted(sides, key=lambda k: -len(sides[k])):
            rows.append({
                "part": part.name,
                "label": label,
                "boxes": len(sides[label]),
                "drawings": len(drawings[label]),
                "median_long_side_px": round(float(np.median(sides[label]))),
                "used_as_class": label in CLASSES,
            })
    with open("results/label_counts.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print("  ".join(f"{value!s:<16}" for value in row.values()))


if __name__ == "__main__":
    main()
