"""Build docs/index.html: every drawing next to its photos, with a slider between the two.

    python scripts/make_demo.py

The boxes are what the detector found (score 0.5 or higher) on the clean drawing and on the raw
photo. Only for this page, each photo is laid over its drawing with the help of its labels. The
detector saw the photo as it was taken.
"""

import json
from pathlib import Path

import cv2
import numpy as np

from drawing_photos.draw import draw_boxes
from drawing_photos.folds import drawing_number
from drawing_photos.labels import Drawing, load_folder, load_image
from drawing_photos.transfer import apply, box_corners, upright_boxes

OUT = Path("docs/demo")
WIDTH = 1600  # pixels, enough to read a tag and small enough for a web page


def with_detections(image: np.ndarray, predictions: Path, matrix: np.ndarray) -> np.ndarray:
    """Draw the detections after sending them through a homography, and shrink the picture."""
    found = [f for f in json.loads(predictions.read_text()) if f["score"] >= 0.5]
    boxes = np.array([f["box"] for f in found], dtype=float).reshape(-1, 4)
    corners = apply(matrix, box_corners(boxes).reshape(-1, 2)).reshape(-1, 4, 2)
    drawn = draw_boxes(image, upright_boxes(corners), [f["label"] for f in found])
    scale = WIDTH / drawn.shape[1]
    return cv2.resize(drawn, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def photo_to_drawing(drawing: Drawing, labels: Path) -> np.ndarray:
    corners = np.array([item["corners"] for item in json.loads(labels.read_text())])
    return np.asarray(cv2.findHomography(corners.reshape(-1, 2),
                                         box_corners(drawing.boxes).reshape(-1, 2))[0])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    kinds: dict[str, list[str]] = {}
    for drawing in load_folder(Path("data/open100")):
        clean = load_image(drawing.image_path)
        picture = with_detections(
            clean, Path(f"results/predictions/clean/{drawing.name}.json"), np.eye(3))
        cv2.imwrite(str(OUT / f"{drawing.name}_clean.jpg"), picture, [cv2.IMWRITE_JPEG_QUALITY, 80])
        kinds[drawing.name] = []
        for labels in sorted(Path("photos/labels").glob("*.json")):
            if drawing_number(labels) != int(drawing.name):
                continue
            matrix = photo_to_drawing(drawing, labels)
            photo = load_image(Path(f"runs/raw/{labels.stem}.jpg"))
            photo = cv2.warpPerspective(photo, matrix, (clean.shape[1], clean.shape[0]))
            picture = with_detections(
                photo, Path(f"results/predictions/raw/{labels.stem}.json"), matrix)
            kind = labels.stem.split("_")[1]
            cv2.imwrite(str(OUT / f"{drawing.name}_{kind}.jpg"), picture,
                        [cv2.IMWRITE_JPEG_QUALITY, 80])
            kinds[drawing.name].append(kind)
        print(drawing.name, *kinds[drawing.name], flush=True)
    page = Path("scripts/demo.html").read_text(encoding="utf-8")
    Path("docs/index.html").write_text(page.replace("KINDS", json.dumps(kinds)), encoding="utf-8")


if __name__ == "__main__":
    main()
