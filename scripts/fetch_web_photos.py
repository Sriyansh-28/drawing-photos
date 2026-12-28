"""Download the real photos listed in photos/web/sources.csv and combine them in one picture.

    python scripts/fetch_web_photos.py

These are openly licensed photos of other people's drawings. They have no labels and no clean
version, so nothing is scored on them. They show what such photos look like outside our own set.
Their metadata is removed, and docs/web_photos.jpg shows all of them side by side.
"""

import csv
import io
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from import_photos import read_upright, save_clean

FOLDER = Path("photos/web")
WIDTH, HEIGHT, COLUMNS = 480, 440, 5


def download(url: str) -> io.BytesIO:
    request = urllib.request.Request(url, headers={"User-Agent": "drawing-photos script"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return io.BytesIO(response.read())


def tile(photo: np.ndarray, lines: list[str]) -> np.ndarray:
    """The photo shrunk to fit one cell of the combined picture, with some lines of text below."""
    room = HEIGHT - 70
    scale = min(WIDTH / photo.shape[1], room / photo.shape[0])
    small = cv2.resize(photo, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    cell = np.full((HEIGHT, WIDTH, 3), 255, np.uint8)
    left = (WIDTH - small.shape[1]) // 2
    cell[: small.shape[0], left : left + small.shape[1]] = small
    for i, line in enumerate(lines):
        cv2.putText(cell, line, (8, room + 18 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0),
                    1, cv2.LINE_AA)
    return cell


def main() -> None:
    cells = []
    with open(FOLDER / "sources.csv", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        path = FOLDER / f"{row['name']}.jpg"
        if not path.exists():
            save_clean(read_upright(download(row["file"])), path)
            time.sleep(2)  # be polite to the free sites
        photo = read_upright(path)
        cells.append(tile(photo, [row["name"], row["author"], row["licence"]]))
        print(f"{path.name}  {photo.shape[1]}x{photo.shape[0]}  {row['kind']}  {row['licence']}")
    while len(cells) % COLUMNS:
        cells.append(np.full((HEIGHT, WIDTH, 3), 255, np.uint8))
    lines = [np.hstack(cells[i : i + COLUMNS]) for i in range(0, len(cells), COLUMNS)]
    cv2.imwrite("docs/web_photos.jpg", np.vstack(lines), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"{len(rows)} pictures combined in docs/web_photos.jpg")


if __name__ == "__main__":
    main()
