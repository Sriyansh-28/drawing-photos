from pathlib import Path

import pytest

from drawing_photos.folds import FOLDS, check_no_leak, drawing_number, fold_of, train_drawings

PHOTO_TYPES = ["flat", "angle", "shadow", "far", "folded"]
SAME_SYSTEM = [(5, 6), (7, 8), (9, 11), (2, 3), (3, 4)]


def files_for(drawings: list[int]) -> list[Path]:
    """The clean drawing and every photo of it."""
    clean = [Path(f"data/open100/{n}.png") for n in drawings]
    photos = [f"photos/images/{n:02d}_{kind}.jpg" for n in drawings for kind in PHOTO_TYPES]
    return clean + [Path(p) for p in photos]


@pytest.mark.parametrize("fold", FOLDS)
def test_no_drawing_or_photo_is_on_both_sides(fold: int) -> None:
    train, test = train_drawings(fold), FOLDS[fold]
    assert (len(train), len(test)) == (8, 4)
    check_no_leak(files_for(train), files_for(test))


def test_the_check_really_catches_a_photo_of_a_training_drawing() -> None:
    with pytest.raises(ValueError, match="both train and test"):
        check_no_leak([Path("data/open100/5.png")], [Path("photos/images/05_shadow.jpg")])


def test_every_drawing_is_tested_exactly_once() -> None:
    assert sorted(n for names in FOLDS.values() for n in names) == list(range(12))


@pytest.mark.parametrize("a,b", SAME_SYSTEM)
def test_sheets_of_one_system_share_a_fold(a: int, b: int) -> None:
    assert fold_of(a) == fold_of(b)


def test_drawing_number_refuses_names_it_cannot_read() -> None:
    assert drawing_number(Path("05_shadow.jpg")) == 5
    with pytest.raises(ValueError):
        drawing_number(Path("IMG_2026_1228.jpg"))
