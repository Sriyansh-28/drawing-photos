"""Make a clean training window look a bit like a phone photo.

Used only for measurement 4, and only on training drawings. The ranges were chosen from what
phones do in general and before looking at any of our own photos.
"""

import cv2
import numpy as np


def distort(tile: np.ndarray, boxes: np.ndarray, rng: np.random.Generator
            ) -> tuple[np.ndarray, np.ndarray]:
    """A grey square tile and its boxes, seen through an imaginary phone camera.

    Boxes may end up partly or fully outside the tile. The caller has to drop those.
    """
    side = tile.shape[0]

    # Perspective: move every corner by up to 8% of the side.
    square = np.array([[0, 0], [side, 0], [side, side], [0, side]], np.float32)
    moved = square + rng.uniform(-0.08, 0.08, (4, 2)).astype(np.float32) * side
    matrix = cv2.getPerspectiveTransform(square, moved)
    table = int(rng.integers(40, 200))
    tile = cv2.warpPerspective(tile, matrix, (side, side), flags=cv2.INTER_AREA, borderValue=table)
    if len(boxes):
        corners = boxes[:, [0, 1, 2, 1, 2, 3, 0, 3]].reshape(-1, 1, 2)
        corners = cv2.perspectiveTransform(corners.astype(float), matrix).reshape(-1, 4, 2)
        boxes = np.hstack([corners.min(axis=1), corners.max(axis=1)])

    # Distance: fewer pixels per symbol. Blur: focus and a moving hand.
    small = rng.uniform(0.45, 1.0)
    tile = cv2.resize(tile, None, fx=small, fy=small, interpolation=cv2.INTER_AREA)
    tile = cv2.resize(tile, (side, side), interpolation=cv2.INTER_LINEAR)
    tile = cv2.GaussianBlur(tile, (0, 0), rng.uniform(0.3, 1.8))

    # Light that falls off to one side, and half the time a shadow with a soft edge.
    y, x = np.mgrid[0:side, 0:side].astype(np.float32) / side
    slope = rng.uniform(-0.25, 0.25, 2)
    light = rng.uniform(0.6, 1.0) + slope[0] * (x - 0.5) + slope[1] * (y - 0.5)
    if rng.random() < 0.5:
        angle, place = rng.uniform(0, 2 * np.pi), rng.uniform(0.2, 0.8)
        distance = (x - place) * np.cos(angle) + (y - place) * np.sin(angle)
        edge = 1 / (1 + np.exp(-distance / rng.uniform(0.003, 0.05)))
        light = light * (1 - rng.uniform(0.2, 0.6) * edge)

    noisy = tile * light + rng.normal(0, rng.uniform(1, 8), tile.shape)
    quality = int(rng.integers(35, 95))
    jpeg = cv2.imencode(".jpg", noisy.clip(0, 255).astype(np.uint8),
                        [cv2.IMWRITE_JPEG_QUALITY, quality])[1]
    return np.asarray(cv2.imdecode(jpeg, cv2.IMREAD_GRAYSCALE)), boxes
