"""Simulated phone photos of a printed sheet. They stand in for real ones, and are not real.

The page is placed in 3D, optionally folded along its middle, and projected through a simple
camera. So for every point of the drawing we know exactly where it is in the picture.

The ranges in random_shot follow docs/photo_guide.md. They are assumptions about phones, not
measurements, and were set before any simulated photo was scored.
"""

from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np

from drawing_photos.sheet import make_layout, render_page
from drawing_photos.transfer import apply

SIZE = np.array([4032, 3024])  # a 12 megapixel phone
FOCAL = 3000.0  # in pixels, about a 26 mm lens
KINDS = ["flat", "angle", "shadow", "far", "folded"]


@dataclass
class Shot:
    """How one photo is taken. Angles are in degrees."""

    tilt: float = 0  # how far the camera leans over
    side: float = 90  # from which side it leans
    turn: float = 0  # how askew the sheet lies
    fold: float = 0  # how far each half of a folded sheet stands up
    fill: float = 0.85  # width of the sheet, as a share of the picture
    lens: float = 0  # how much the lens bends straight lines
    shadow: bool = False


def random_shot(kind: str, rng: np.random.Generator) -> Shot:
    shot = Shot(tilt=rng.uniform(0, 4), side=rng.uniform(0, 360), turn=rng.uniform(-5, 5),
                fill=rng.uniform(0.80, 0.92), lens=rng.uniform(-0.003, 0.003))
    if kind == "angle":
        shot.tilt = rng.uniform(40, 50)
    elif kind == "shadow":
        shot.shadow = True
    elif kind == "far":
        shot.fill = rng.uniform(0.42, 0.52)
    elif kind == "folded":
        shot.fold = rng.uniform(3, 12)
    return shot


def add_light(photo: np.ndarray, shadow: bool, rng: np.random.Generator) -> np.ndarray:
    """Uneven light, a hard shadow if asked for, a colour cast, blur, noise and JPEG."""
    width, height = SIZE
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    slope = rng.uniform(-0.12, 0.12, 2)
    light = rng.uniform(0.75, 1.0) + slope[0] * (x / width - 0.5) + slope[1] * (y / height - 0.5)
    if shadow:  # one straight edge somewhere across the middle, as from a book
        angle = rng.uniform(0, 2 * np.pi)
        place = SIZE * rng.uniform(0.35, 0.65, 2)
        distance = (x - place[0]) * np.cos(angle) + (y - place[1]) * np.sin(angle)
        light *= np.where(distance > 0, rng.uniform(0.35, 0.6), 1).astype(np.float32)
        light = cv2.GaussianBlur(light, (0, 0), rng.uniform(3, 30))
    cast, blur, noise = rng.uniform(0.9, 1.0, 3), rng.uniform(0.6, 1.4), rng.uniform(2, 6)
    for channel in range(3):  # one at a time, to save memory
        plane = cv2.GaussianBlur(photo[..., channel], (0, 0), blur) * light * cast[channel]
        plane += noise * rng.standard_normal(plane.shape, dtype=np.float32)
        photo[..., channel] = plane.clip(0, 255)
    quality = int(rng.integers(85, 96))
    jpeg = cv2.imencode(".jpg", photo, [cv2.IMWRITE_JPEG_QUALITY, quality])[1]
    return np.asarray(cv2.imdecode(jpeg, cv2.IMREAD_COLOR))


def take_photo(drawing: np.ndarray, sheet: int, shot: Shot, seed: int = 0
               ) -> tuple[np.ndarray, Callable[[np.ndarray], np.ndarray]]:
    """The picture, and the true mapping from drawing pixels to picture pixels."""
    rng = np.random.default_rng(seed)
    height, width = drawing.shape[:2]
    layout = make_layout(sheet, width, height)
    low, size = layout.page_origin.astype(float), layout.page_size.astype(float)
    middle, centre = low + size / 2, SIZE / 2
    side, turn, tilt, fold = np.radians([shot.side, shot.turn, shot.tilt, shot.fold])
    towards = np.array([np.cos(side), np.sin(side)])

    def project(points: np.ndarray, distance: float) -> np.ndarray:
        x, y = (points - middle).T
        lift, x = np.abs(x) * np.sin(fold), x * np.cos(fold)
        flat = np.stack([x * np.cos(turn) - y * np.sin(turn),
                         x * np.sin(turn) + y * np.cos(turn)], 1)
        along = flat @ towards  # leaning over shortens the sheet in this direction only
        flat += np.outer(along * np.cos(tilt) + lift * np.sin(tilt) - along, towards)
        depth = along * np.sin(tilt) - lift * np.cos(tilt)
        return np.asarray(flat * FOCAL / (distance + depth)[:, None] + centre)

    # Step back until the whole sheet is in the picture with a strip of table around it.
    distance = FOCAL * size[0] / (SIZE[0] * shot.fill)
    while (np.abs(project(layout.page_corners, distance) - centre) > 0.47 * SIZE).any():
        distance *= 1.02

    # Print: ink is not quite black and paper not quite white. Blurring before shrinking stands
    # for a camera pixel collecting light from its whole area. The table is nearly plain, as the
    # photo guide asks.
    page = render_page(drawing, sheet)
    page = cv2.GaussianBlur(page, (0, 0), max(0.4, 0.35 * distance / FOCAL))
    page = cv2.convertScaleAbs(page, alpha=0.78, beta=36)
    grain = cv2.GaussianBlur(rng.normal(0, 12, (int(SIZE[1]), 1)), (1, 9), 0)
    table = rng.uniform(45, 100) * np.array([0.7, 0.85, 1.0]) + grain
    photo = np.repeat(table[:, None].clip(0, 255).astype(np.uint8), SIZE[0], axis=1)
    halves = []
    for x1, x2 in ((low[0], middle[0]), (middle[0], low[0] + size[0])):
        y1, y2 = low[1], low[1] + size[1]
        corners = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
        seen = project(corners, distance)
        matrix = cv2.findHomography(corners, seen)[0]
        halves.append(matrix)
        shift = np.array([[1, 0, low[0]], [0, 1, low[1]], [0, 0, 1]])
        # The two halves of a folded sheet catch the light differently.
        shade = rng.uniform(0.9, 1.0) if shot.fold else 1.0
        warped = cv2.warpPerspective(page, matrix @ shift, SIZE.tolist(), flags=cv2.INTER_LINEAR)
        mask = cv2.fillPoly(np.zeros(SIZE[::-1], np.uint8), [np.round(seen).astype(np.int32)], 1)
        photo[mask == 1] = (warped[mask == 1] * shade).astype(np.uint8)

    def bend(points: np.ndarray, from_centre: np.ndarray) -> np.ndarray:
        """Lens: a point is pushed out or pulled in, more so towards the corners."""
        radius = (from_centre**2).sum(axis=-1, keepdims=True) / (centre**2).sum()
        return np.asarray(points / (1 + shot.lens * radius))

    if shot.lens:
        y, x = np.mgrid[0 : SIZE[1], 0 : SIZE[0]].astype(np.float32)
        x, y = x - np.float32(centre[0]), y - np.float32(centre[1])
        grow = 1 + np.float32(shot.lens) * (x**2 + y**2) / np.float32((centre**2).sum())
        photo = cv2.remap(photo, x * grow + np.float32(centre[0]), y * grow + np.float32(centre[1]),
                          cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def truth(points: np.ndarray) -> np.ndarray:
        left, right = (apply(m, points) for m in halves)
        straight = np.where(points[:, :1] < middle[0], left, right) - centre
        bent = straight
        for _ in range(5):  # undo the lens formula above by repeating it until it settles
            bent = bend(straight, bent)
        return np.asarray(bent + centre)

    return add_light(photo, shot.shadow, rng), truth
