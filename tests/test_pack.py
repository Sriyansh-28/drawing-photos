import json
from pathlib import Path

from scripts.pack_photos import describe, fill_card


def test_a_photo_is_described_with_its_drawing_fold_and_boxes(tmp_path: Path) -> None:
    corners = [[10, 20], [30, 22], [28, 60], [8, 58]]
    path = tmp_path / "05_flat.json"
    path.write_text(json.dumps([{"label": "valve", "corners": corners}]))
    row = describe(path, 0.1)
    assert (row["drawing"], row["photo_type"], row["fold"]) == (5, "flat", 1)
    assert row["objects"]["bbox"] == [[8, 20, 22, 40]]  # x, y, width, height
    assert row["objects"]["category"] == ["valve"]

    card = Path("scripts/dataset_card.md").read_text(encoding="utf-8")
    half_done = fill_card(card, [row], ["yes", ""])
    assert "`__` of `__` random boxes" in half_done
    assert "1 of 2 random boxes" in fill_card(card, [row], ["yes", "no"])
    assert "{" not in half_done
