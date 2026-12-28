"""Read the hand-typed tags by machine, on the clean drawings and on every photo of them.

    python scripts/read_tags.py

The reader is told where each symbol is, so this measures reading and not finding. Writes every
reading to results/tag_readings.csv and the share read exactly right to results/tag_scores.csv.
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from rapidocr import RapidOCR

from drawing_photos.labels import load_drawing, load_image
from drawing_photos.metrics import interval, resample
from drawing_photos.tags import cut_out, read, same
from drawing_photos.transfer import box_corners

Row = dict[str, str]


def pictures(sheet: str, data: Path) -> list[tuple[str, str, Path, np.ndarray]]:
    """Every picture of a sheet: which version, photo type, file, and corners of all symbols."""
    drawing = load_drawing(data / f"open100/{sheet}.graphml")
    found = [("clean", "", drawing.image_path, box_corners(drawing.boxes))]
    for version, folder in (("raw", "photos/labels"), ("straight", "photos/labels_straight")):
        for path in sorted(Path(folder).glob(f"{int(sheet):02d}_*.json")):
            corners = np.array([item["corners"] for item in json.loads(path.read_text())])
            kind = path.stem.split("_")[1]
            found.append((version, kind, Path(f"runs/{version}/{path.stem}.jpg"), corners))
    return found


def score(readings: list[Row]) -> list[list[object]]:
    """Share read exactly right, with a range from resampling whole sheets."""
    groups: dict[tuple[str, str], dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
    for r in readings:
        for kind in {"all", r["photo_type"] or "all"}:
            groups[r["version"], kind][r["drawing"]].append(r["right"] == "True")
    table: list[list[object]] = []
    for (version, kind), sheets in sorted(groups.items()):
        right = np.array([sum(v) for v in sheets.values()])
        total = np.array([len(v) for v in sheets.values()])
        picks = resample(len(sheets))
        low, high = interval(right[picks].sum(axis=1) / total[picks].sum(axis=1))
        table.append([version, kind, round(right.sum() / total.sum(), 3), round(low, 3),
                      round(high, 3), int(total.sum()), len(sheets)])
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    data = parser.parse_args().data
    path = Path("results/tags.csv")
    if not path.exists():
        raise SystemExit("no typed tags yet, run scripts/type_tags.py first")
    typed = [r for r in csv.DictReader(path.open(encoding="utf-8")) if r["tag"] not in ("", "?")]

    reader = RapidOCR(params={"Global.log_level": "error"})
    readings: list[Row] = []
    for sheet in sorted({r["drawing"] for r in typed}, key=int):
        for version, kind, file, corners in pictures(sheet, data):
            image = load_image(file)
            for r in (r for r in typed if r["drawing"] == sheet):
                seen = read(reader, cut_out(image, corners[int(r["box"])]))
                readings.append({"version": version, "photo_type": kind, "drawing": sheet,
                                 "box": r["box"], "typed": r["tag"], "read": seen,
                                 "right": str(same(r["tag"], seen))})
        print("sheet", sheet, "done", flush=True)

    with open("results/tag_readings.csv", "w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(readings[0]))
        writer.writeheader()
        writer.writerows(readings)
    table = score(readings)
    with open("results/tag_scores.csv", "w", newline="", encoding="utf-8") as out:
        csv.writer(out).writerows(
            [["version", "photo_type", "right", "low", "high", "readings", "sheets"], *table])
    for line in table:
        print(*line, sep="\t")


if __name__ == "__main__":
    main()
