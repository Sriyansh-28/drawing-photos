"""Cut a large sheet into overlapping square windows, and put the detections back together.

Every sheet is first resized so its long side is 3200 pixels. An arrow is then about 17 pixels
and a tank up to 800, so no single zoom level suits both. We use small windows for detail and
one window over the whole sheet for the large symbols.
"""

import cv2
import numpy as np

SHEET_SIDE = 3200  # long side of every sheet before cutting
WINDOW = 800  # side of a detail window, in sheet pixels
STRIDE = 400  # half a window, so any symbol under 400 px is whole in at least one window
NET_SIDE = 1024  # every window is resized to this before it enters the network
LARGE = 250  # the whole-sheet window only reports symbols longer than this

Window = tuple[int, int, int]  # left, top, side


def to_sheet_size(image: np.ndarray) -> tuple[np.ndarray, float]:
    """The resized image, and the factor that was applied to it."""
    scale = SHEET_SIDE / max(image.shape[:2])
    method = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=method), scale


def make_windows(width: int, height: int) -> list[Window]:
    """Overlapping windows that cover the sheet, then one that holds the whole sheet."""

    def starts(length: int) -> list[int]:
        last = max(length - WINDOW, 0)
        return [*range(0, last, STRIDE), last]

    detail = [(x, y, WINDOW) for y in starts(height) for x in starts(width)]
    return [*detail, (0, 0, max(width, height))]


def crop(image: np.ndarray, window: Window) -> np.ndarray:
    """The window's pixels at network size. Anything beyond the sheet is white."""
    left, top, side = window
    height, width = image.shape[:2]
    x1, y1, x2, y2 = max(left, 0), max(top, 0), min(left + side, width), min(top + side, height)
    tile = np.full((side, side, *image.shape[2:]), 255, np.uint8)
    if x2 > x1 and y2 > y1:
        tile[y1 - top : y2 - top, x1 - left : x2 - left] = image[y1:y2, x1:x2]
    method = cv2.INTER_AREA if side > NET_SIDE else cv2.INTER_LINEAR
    return cv2.resize(tile, (NET_SIDE, NET_SIDE), interpolation=method)


def boxes_in_window(boxes: np.ndarray, window: Window) -> tuple[np.ndarray, np.ndarray]:
    """Boxes in network pixels, and the index of the original box each one came from.

    A symbol counts if at least 70% of it is inside and it is still 6 pixels long.
    """
    left, top, side = window
    moved = boxes - [left, top, left, top]
    clipped = moved.clip(0, side)
    area = (moved[:, 2] - moved[:, 0]) * (moved[:, 3] - moved[:, 1])
    inside = (clipped[:, 2] - clipped[:, 0]) * (clipped[:, 3] - clipped[:, 1])
    clipped = clipped * NET_SIDE / side
    long_side = np.maximum(clipped[:, 2] - clipped[:, 0], clipped[:, 3] - clipped[:, 1])
    keep = np.flatnonzero((inside >= 0.7 * area) & (long_side >= 6))
    return clipped[keep], keep


def boxes_to_sheet(boxes: np.ndarray, window: Window, width: int, height: int
                   ) -> tuple[np.ndarray, np.ndarray]:
    """Detections moved back to sheet pixels, and a mask of the ones to keep.

    A box touching the edge of its window is probably a cut symbol. We drop it, because the
    neighbouring window sees that symbol whole. The edge of the sheet itself is no cut.
    """
    left, top, side = window
    moved = boxes * side / NET_SIDE + [left, top, left, top]
    if side > WINDOW:
        keep = np.maximum(moved[:, 2] - moved[:, 0], moved[:, 3] - moved[:, 1]) > LARGE
        return moved, keep
    near = 3
    cut = (moved[:, 0] < left + near) & (left > 0)
    cut |= (moved[:, 1] < top + near) & (top > 0)
    cut |= (moved[:, 2] > left + side - near) & (left + side < width)
    cut |= (moved[:, 3] > top + side - near) & (top + side < height)
    return moved, ~cut
