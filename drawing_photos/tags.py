"""Cut one instrument out of a picture and read its tag with RapidOCR."""

from typing import Any

import cv2
import numpy as np
from rapidocr import RapidOCR

SIDE = 320  # every symbol is enlarged to this, because the reader misses very small text
GROW = 1.1  # long numbers stick out of their circle, but a wide cut shows the neighbours too


def cut_out(image: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """The symbol inside its four corners and a little around it, upright, on a white border."""
    middle = corners.mean(axis=0)
    corners = middle + (corners - middle) * GROW
    square = np.array([[0, 0], [SIDE, 0], [SIDE, SIDE], [0, SIDE]], np.float32)
    matrix = cv2.getPerspectiveTransform(corners.astype(np.float32), square)
    cut = cv2.warpPerspective(image, matrix, (SIDE, SIDE), flags=cv2.INTER_CUBIC)
    return cv2.copyMakeBorder(cut, 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=(255, 255, 255))


def read(reader: RapidOCR, cut: np.ndarray) -> str:
    """All text in the picture, from top to bottom."""
    result: Any = reader(cut)
    if result.txts is None:
        return ""
    top = [box[:, 1].min() for box in result.boxes]
    return " ".join(result.txts[i] for i in np.argsort(top))


def same(typed: str, seen: str) -> bool:
    """Exactly the same characters. Spaces don't count, because a line break is not a space."""
    return "".join(typed.upper().split()) == "".join(seen.upper().split())
