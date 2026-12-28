import csv
from pathlib import Path

from drawing_photos.metadata import has_metadata

FOLDER = Path("photos/web")
OPEN = {"CC BY 2.0", "CC BY-SA 2.0", "CC0", "Public domain", "No known copyright restrictions"}


def test_every_web_photo_has_a_source_an_open_licence_and_no_metadata() -> None:
    with open(FOLDER / "sources.csv", encoding="utf-8") as file:
        rows = {row["name"]: row for row in csv.DictReader(file)}
    photos = {path.stem: path for path in FOLDER.glob("*.jpg")}
    assert photos.keys() == rows.keys()
    for name, row in rows.items():
        assert row["licence"] in OPEN
        assert row["author"] and row["page"].startswith("https://")
        assert not has_metadata(photos[name])
