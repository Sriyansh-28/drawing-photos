"""Rebuild every table of the README from the saved detections: python scripts/reproduce.py

Needs no GPU. Downloads the 12 clean drawings (about 7 MB) if they are not here yet, scores all
saved detections again and writes the numbers into README.md. A result that does not exist yet
stays __.
"""

import csv
import subprocess
import sys
from pathlib import Path
from statistics import median

Row = dict[str, str]

# Which photos the tables show. Use "" and "Photo" once real photos are scored.
SET, PHOTO = "simulated", "Simulated photo"
MEASUREMENTS = [
    ("clean", "1. Clean drawing"),
    ("raw", f"2. {PHOTO} as taken"),
    ("straight", f"3. {PHOTO} straightened"),
    ("straight_photo_like", "4. Straightened, detector trained with photo-like distortions"),
]
LABELS = {"raw": "labels", "straight": "labels_straight", "straight_photo_like": "labels_straight"}
TYPES = ["flat", "angle", "shadow", "far", "folded"]
CLASSES = ["instrumentation", "inlet/outlet", "arrow", "valve", "tank", "general"]
MEAN = "mean of scored classes"


def read_scores(name: str) -> dict[tuple[str, str], Row]:
    """Rows of a scores file by photo type and class. Nothing if there is no file."""
    path = Path("results") / ("" if name == "clean" else SET) / f"scores_{name}.csv"
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as file:
        return {(r["photo_type"], r["class"]): r for r in csv.DictReader(file)}


def cell(row: Row | None, value: str, with_range: bool = False) -> str:
    if row is None or value not in row:
        return "`__`"
    text = f"{float(row[value]):.3f}"
    if with_range:
        text += f" ({float(row[value + '_low']):.3f} to {float(row[value + '_high']):.3f})"
    return text


def table(head: list[str], lines: list[list[str]]) -> str:
    rows = [head, ["---"] * len(head), *lines]
    return "\n".join("| " + " | ".join(row) + " |" for row in rows)


def transfer() -> str:
    """How well the markers moved the labels, from the transfer_error.csv of the photo set."""
    path = Path("results") / SET / "transfer_error.csv"
    if not path.exists():
        return "- **Leftover error:** `__`."
    with open(path, encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    worst = max(rows, key=lambda r: float(r["worst_error_mm"]))
    middle = median(float(r["worst_error_mm"]) for r in rows)
    text = (f"- **Leftover error:** each marker is predicted from the others. The worst marker of "
            f"all {len(rows)} photos\n  is off by {worst['worst_error_mm']} mm on paper "
            f"(`{worst['photo']}`). In half of the photos the worst marker is off by\n  "
            f"{middle:.3f} mm or less ([every photo]({path.as_posix()})).")
    if "worst_box_iou" in rows[0]:
        overlap = min(float(r["worst_box_iou"]) for r in rows)
        text += (f"\n- **Error of the boxes:** the simulator knows where every box really is. The "
                 f"worst moved box still\n  overlaps its true place with an IoU of {overlap:.3f}.")
    return text


def tables() -> dict[str, str]:
    scores = {name: read_scores(name) for name, _ in MEASUREMENTS}

    def find(name: str, kind: str, label: str) -> Row | None:
        return scores[name].get(("clean" if name == "clean" else kind, label))

    main_lines = []
    for name, title in MEASUREMENTS:
        row = find(name, "all", MEAN)
        drop = "" if name == "clean" else cell(row, "drop", with_range=True)
        main_lines.append([title, cell(row, "ap50", with_range=True), drop,
                           cell(row, "precision"), cell(row, "recall")])
    photos = MEASUREMENTS[1:]
    clean, raw, straight, retrained = (
        cell(find(name, "all", MEAN), "ap50") for name, _ in MEASUREMENTS)
    return {
        "finding": f"On the 12 real drawings of OPEN100, mAP@0.5 goes from {clean} on the clean "
                   f"image to {raw} on a\n{PHOTO.lower()} of the sheet. It is {straight} once the "
                   f"photo is straightened, and {retrained} with a\ndetector trained on photo-like "
                   "distortions.",
        "transfer": transfer(),
        "measurements": table(
            ["Measurement", "mAP@0.5 (range)", "Drop from clean (range)", "Precision", "Recall"],
            main_lines),
        "types": table(
            ["Photo type", *(title.split(",")[0] if i < 2 else "4. Straightened, retrained"
                             for i, (_, title) in enumerate(photos))],
            [[kind, *(cell(find(name, kind, MEAN), "ap50") for name, _ in photos)]
             for kind in TYPES]),
        "classes": table(
            ["Class", "Symbols", "1. Clean", f"2. {PHOTO}", "3. Straightened", "4. Retrained"],
            [[label, (find("clean", "all", label) or {"symbols": "`__`"})["symbols"],
              *(cell(find(name, "all", label), "ap50") for name, _ in MEASUREMENTS)]
             for label in CLASSES]),
    }


def fill(text: str, blocks: dict[str, str]) -> str:
    """Replace what is between <!-- name --> and <!-- end name -->."""
    for name, block in blocks.items():
        start, end = f"<!-- {name} -->\n", f"\n<!-- end {name} -->"
        before, rest = text.split(start)
        text = before + start + block + end + rest.split(end)[1]
    return text


def main() -> None:
    def run(*command: str) -> None:
        print("$", *command, flush=True)
        subprocess.run([sys.executable, *command], check=True)

    if len(list(Path("data/open100").glob("*.png"))) < 12:
        run("scripts/fetch_data.py", "open100")
    for name, _ in MEASUREMENTS:
        if name == "clean":
            run("scripts/score.py", name)
        elif any((Path("results") / SET / "predictions" / name).glob("*.json")):
            run("scripts/score.py", name, "--labels", f"photos/{SET}/{LABELS[name]}", "--set", SET)
    readme = Path("README.md")
    readme.write_text(fill(readme.read_text(encoding="utf-8"), tables()), encoding="utf-8",
                      newline="\n")
    print("README.md is up to date")


if __name__ == "__main__":
    main()
