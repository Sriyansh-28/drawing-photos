"""Which real drawings are tested in which fold.

Each of the 12 real drawings is tested once: 4 for testing, the other 8 for training.
Sheets that show the same plant system, or the same vessel, stay in the same fold. A detector
that trained on sheet 1 of a system would otherwise have an easier time on sheet 2.

    5 and 6   reactor coolant system, sheets 1 and 2
    7 and 8   auxiliary cooling water, sheets 1 and 2
    9 and 11  residual heat removal
    2, 3, 4   all draw the tank CND-TK-165

This was fixed before any detector was trained.
"""

import re
from pathlib import Path

FOLDS: dict[int, list[int]] = {
    1: [5, 6, 7, 8],
    2: [2, 3, 4, 10],
    3: [0, 1, 9, 11],
}


def train_drawings(fold: int) -> list[int]:
    return sorted(n for other, names in FOLDS.items() if other != fold for n in names)


def fold_of(drawing: int) -> int:
    """The one fold in which this drawing is tested."""
    return next(fold for fold, names in FOLDS.items() if drawing in names)


def drawing_number(path: Path) -> int:
    """The real drawing behind a file: '5.png', 'sheet_05.png' and '05_shadow.jpg' are all 5."""
    numbers = re.findall(r"\d+", path.stem)
    if len(numbers) != 1:
        raise ValueError(f"can't tell which drawing {path.name} shows")
    return int(numbers[0])


def check_no_leak(train_files: list[Path], test_files: list[Path]) -> None:
    """Stop if a drawing, or any photo of it, is on both sides. Training calls this too."""
    shared = {drawing_number(p) for p in train_files} & {drawing_number(p) for p in test_files}
    if shared:
        raise ValueError(f"drawings in both train and test: {sorted(shared)}")
