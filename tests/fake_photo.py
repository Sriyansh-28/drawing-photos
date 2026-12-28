"""A made-up photo of a sheet, for tests only. No number in the README comes from it.

The page is placed in 3D, optionally folded along its middle, and projected through a simple
camera. So for every point of the drawing we know exactly where it is in the picture.
"""

from collections.abc import Callable

import cv2
import numpy as np

from drawing_photos.sheet import make_layout, render_page
from drawing_photos.transfer import apply

SIZE = (4000, 3000)


def fake_photo(drawing: np.ndarray, sheet: int, tilt: float = 0, fold: float = 0, turn: float = 0,
               fill: float = 0.85, shadow: bool = False
               ) -> tuple[np.ndarray, Callable[[np.ndarray], np.ndarray]]:
    """The picture, and the true mapping from drawing to picture pixels. Angles in degrees."""
    height, width = drawing.shape[:2]
    layout = make_layout(sheet, width, height)
    page = render_page(drawing, sheet)
    low, size = layout.page_origin.astype(float), layout.page_size.astype(float)
    middle = low + size / 2
    distance = 3200.0 / (SIZE[0] * fill) * size[0]

    def project(points: np.ndarray) -> np.ndarray:
        x, y = (points - middle).T
        lift = np.abs(x) * np.sin(np.radians(fold))
        x = x * np.cos(np.radians(fold))
        a, b = np.radians(turn), np.radians(tilt)
        x, y = x * np.cos(a) - y * np.sin(a), x * np.sin(a) + y * np.cos(a)
        y, depth = y * np.cos(b) + lift * np.sin(b), y * np.sin(b) - lift * np.cos(b)
        return np.stack([x, y], 1) * 3200.0 / (distance + depth)[:, None] + np.array(SIZE) / 2

    corners = project(layout.page_corners)
    if (corners < 0).any() or (corners > SIZE).any():
        raise ValueError("a corner of the sheet is outside the picture, which the guide forbids")
    rng = np.random.default_rng(0)
    photo = np.full((SIZE[1], SIZE[0], 3), (45, 60, 80), np.uint8)
    halves = []
    for x1, x2 in ((low[0], middle[0]), (middle[0], low[0] + size[0])):
        y1, y2 = low[1], low[1] + size[1]
        corner = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
        matrix = cv2.findHomography(corner, project(corner))[0]
        halves.append(matrix)
        shift = np.array([[1, 0, low[0]], [0, 1, low[1]], [0, 0, 1]])
        warped = cv2.warpPerspective(page, matrix @ shift, SIZE, flags=cv2.INTER_AREA)
        mask = cv2.fillPoly(np.zeros((SIZE[1], SIZE[0]), np.uint8),
                            [np.round(project(corner)).astype(np.int32)], 1)
        photo[mask == 1] = warped[mask == 1]
    light = np.full((SIZE[1], SIZE[0]), 0.85, np.float32)
    if shadow:
        cv2.fillPoly(light, [np.array([[1500, 0], [2600, 0], [2200, 3000], [900, 3000]])], 0.45)
        light = cv2.GaussianBlur(light, (0, 0), 25)
    noisy = photo * light[..., None] + rng.normal(0, 4, photo.shape)
    photo = cv2.GaussianBlur(noisy.clip(0, 255).astype(np.uint8), (0, 0), 0.8)

    def truth(points: np.ndarray) -> np.ndarray:
        left, right = (apply(m, points) for m in halves)
        return np.where(points[:, :1] < middle[0], left, right)

    return photo, truth
