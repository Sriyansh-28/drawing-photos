"""Rebuild every table of the README from the saved detections: python scripts/reproduce.py

Needs no GPU. Downloads the 12 clean drawings (about 7 MB) if they are not here yet, scores all
saved detections again and writes the numbers into README.md. A result that does not exist yet
stays __.
"""

import csv
import subprocess
import sys
from pathlib import Path

Row = dict[str, str]

MEASUREMENTS = [
    ("clean", "1. Clean drawing"),
    ("raw", "2. Photo as taken"),
    ("straight", "3. Photo straightened"),
    ("straight_photo_like", "4. Straightened, detector trained with photo-like distortions"),
]
LABELS = {"raw": "photos/labels", "straight": "photos/labels_straight",
          "straight_photo_like": "photos/labels_straight"}
TYPES = ["flat", "angle", "shadow", "far", "folded"]
CLASSES = ["instrumentation", "inlet/outlet", "arrow", "valve", "tank", "general"]
MEAN = "mean of scored classes"


def read_scores(name: str) -> dict[tuple[str, str], Row]:
    """Rows of results/scores_<name>.csv by photo type and class. Nothing if there is no file."""
    path = Path(f"results/scores_{name}.csv")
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
    return {
        "measurements": table(
            ["Measurement", "mAP@0.5 (range)", "Drop from clean (range)", "Precision", "Recall"],
            main_lines),
        "types": table(
            ["Photo type", *(title.split(",")[0] if i < 2 else "4. Straightened, retrained"
                             for i, (_, title) in enumerate(photos))],
            [[kind, *(cell(find(name, kind, MEAN), "ap50") for name, _ in photos)]
             for kind in TYPES]),
        "classes": table(
            ["Class", "Symbols", "1. Clean", "2. Photo", "3. Straightened", "4. Retrained"],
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
        if any(Path(f"results/predictions/{name}").glob("*.json")):
            extra = ["--labels", LABELS[name]] if name in LABELS else []
            run("scripts/score.py", name, *extra)
    readme = Path("README.md")
    readme.write_text(fill(readme.read_text(encoding="utf-8"), tables()), encoding="utf-8",
                      newline="\n")
    print("README.md is up to date")


if __name__ == "__main__":
    main()
