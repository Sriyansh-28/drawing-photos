"""Save a picture of one drawing with its symbol boxes: python scripts/show_drawing.py 5"""

import sys
from pathlib import Path

import cv2

from drawing_photos.draw import draw_boxes
from drawing_photos.labels import load_drawing, load_image


def main() -> None:
    drawing = load_drawing(Path(f"data/open100/{sys.argv[1]}.graphml"))
    image = load_image(drawing.image_path)
    out = f"docs/drawing_{drawing.name}_boxes.jpg"
    cv2.imwrite(out, draw_boxes(image, drawing.boxes, drawing.labels))
    print(f"{out}: {len(drawing.boxes)} symbols")


if __name__ == "__main__":
    main()
