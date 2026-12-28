"""Draw labelled boxes on an image."""

import cv2
import numpy as np

COLOURS = {  # BGR, one per class
    "arrow": (0, 140, 255),
    "general": (150, 150, 0),
    "inlet/outlet": (200, 0, 200),
    "instrumentation": (220, 90, 0),
    "pump": (0, 0, 0),
    "tank": (0, 150, 0),
    "valve": (0, 0, 230),
}


def draw_boxes(image: np.ndarray, boxes: np.ndarray, labels: list[str]) -> np.ndarray:
    """A copy of the image with one coloured box per symbol, under a strip with a colour key."""
    strip = image.shape[1] // 50
    canvas = cv2.copyMakeBorder(image, strip, 0, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    thickness = max(2, round(canvas.shape[1] / 1300))
    for box, label in zip(boxes, labels, strict=True):
        x1, y1, x2, y2 = (int(round(v)) for v in box)
        cv2.rectangle(canvas, (x1, y1 + strip), (x2, y2 + strip), COLOURS[label], thickness)
    x, scale = 20, canvas.shape[1] / 2400
    for label, colour in COLOURS.items():
        text = f"{label} {labels.count(label)}"
        cv2.putText(canvas, text, (x, int(34 * scale)), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, 2)
        x += int((len(text) * 19 + 30) * scale)
    return canvas
