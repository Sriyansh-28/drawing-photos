"""Put the photos, their labels and the dataset card in runs/huggingface, ready to publish.

    python scripts/pack_photos.py

Nothing is sent anywhere. Every photo is in there twice: with the markers painted over, as the
detector saw it, and as it was taken, so that anyone can check how the labels were moved.
"""

import csv
import json
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from drawing_photos.folds import drawing_number, fold_of
from drawing_photos.metadata import has_metadata
from drawing_photos.transfer import upright_boxes

OUT = Path("runs/huggingface")
CHECK = Path("results/label_check.csv")


def describe(labels: Path, error_mm: float) -> dict[str, Any]:
    """The line of metadata.jsonl for one photo. Boxes are x, y, width, height in pixels."""
    items = json.loads(labels.read_text())
    boxes = upright_boxes(np.array([item["corners"] for item in items]))
    boxes[:, 2:] -= boxes[:, :2]
    number = drawing_number(labels)
    return {
        "file_name": f"photos/{labels.stem}.jpg",
        "with_markers_file_name": f"with_markers/{labels.stem}.jpg",
        "drawing": number,
        "photo_type": labels.stem.split("_")[1],
        "fold": fold_of(number),
        "worst_marker_error_mm": error_mm,
        "objects": {"bbox": boxes.round(1).tolist(),
                    "category": [item["label"] for item in items],
                    "corners": [item["corners"] for item in items]},
    }


def fill_card(text: str, rows: list[dict[str, Any]], answers: list[str]) -> str:
    """Write the counts into the card. The label check stays __ until every box has an answer."""
    types = Counter(row["photo_type"] for row in rows)
    classes = Counter(name for row in rows for name in row["objects"]["category"])
    finished = bool(answers) and all(answers)
    values = {
        "PHOTOS": len(rows),
        "DRAWINGS": len({row["drawing"] for row in rows}),
        "SYMBOLS": sum(classes.values()),
        "TYPES": ", ".join(f"{count} {name}" for name, count in types.most_common()),
        "CLASSES": ", ".join(f"{name} {count}" for name, count in classes.most_common()),
        "WORST": max(row["worst_marker_error_mm"] for row in rows),
        "ACCEPTED": answers.count("yes") if finished else "`__`",
        "CHECKED": len(answers) if finished else "`__`",
    }
    for name, value in values.items():
        text = text.replace("{" + name + "}", str(value))
    return text


def main() -> None:
    with open("results/transfer_error.csv", encoding="utf-8") as file:
        errors = {r["photo"]: float(r["worst_error_mm"]) for r in csv.DictReader(file)}
    shutil.rmtree(OUT, ignore_errors=True)
    rows = []
    for labels in sorted(Path("photos/labels").glob("*.json")):
        rows.append(describe(labels, errors[labels.stem]))
        for source, folder in (("runs/raw", "photos"), ("photos/images", "with_markers")):
            photo = Path(source) / f"{labels.stem}.jpg"
            if has_metadata(photo):
                raise SystemExit(f"{photo} has metadata in it, so nothing is ready to publish")
            (OUT / folder).mkdir(parents=True, exist_ok=True)
            shutil.copy(photo, OUT / folder)
    if not rows:
        raise SystemExit("no labels yet, run scripts/transfer_labels.py first")
    (OUT / "metadata.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    answers = []
    if CHECK.exists():
        with open(CHECK, encoding="utf-8") as file:
            answers = [r["answer"] for r in csv.DictReader(file)]
        shutil.copy(CHECK, OUT)
    card = Path("scripts/dataset_card.md").read_text(encoding="utf-8")
    (OUT / "README.md").write_text(fill_card(card, rows, answers), encoding="utf-8", newline="\n")
    print(f"{len(rows)} photos and the card are in {OUT}")


if __name__ == "__main__":
    main()
