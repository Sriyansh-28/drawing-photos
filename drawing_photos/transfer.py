"""Move the symbol boxes of a drawing onto a photo of it, using the printed markers.

A flat sheet seen by a camera is related to the drawing by one homography: a 3 by 3 matrix
that keeps straight lines straight. A sheet that was folded in half is two flat halves, so it
gets two of them, each made from the markers nearest to that half.
"""

from dataclasses import dataclass

import cv2
import numpy as np

from drawing_photos.sheet import DICTIONARY, MARKER_MM, MARKERS_PER_SHEET, Layout

Markers = dict[int, np.ndarray]  # marker id -> its 4 corners in the photo


def find_markers(grey: np.ndarray) -> Markers:
    """Every marker of the most common sheet in the photo. Strays from other sheets are dropped."""
    settings = cv2.aruco.DetectorParameters()
    settings.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    corners, ids, _ = cv2.aruco.ArucoDetector(DICTIONARY, settings).detectMarkers(grey)
    if ids is None or len(ids) == 0:  # OpenCV versions differ in what they return here
        return {}
    sheets = ids.ravel().astype(int) // MARKERS_PER_SHEET
    sheet = np.bincount(sheets).argmax()
    return {int(i): c.reshape(4, 2).astype(float)
            for i, c in zip(ids.ravel(), corners, strict=True) if i // MARKERS_PER_SHEET == sheet}


def sheet_number(markers: Markers) -> int:
    return next(iter(markers)) // MARKERS_PER_SHEET


def apply(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Send (n, 2) points through a homography."""
    moved: np.ndarray = cv2.perspectiveTransform(points.reshape(-1, 1, 2).astype(float), matrix)
    return moved.reshape(-1, 2)


@dataclass
class Mapping:
    """Drawing to photo. One matrix for a flat sheet, left and right ones for a folded sheet."""

    matrices: list[np.ndarray]
    fold_x: float  # where the fold is, in drawing pixels

    def to_photo(self, points: np.ndarray) -> np.ndarray:
        if len(self.matrices) == 1:
            return apply(self.matrices[0], points)
        left, right = (apply(m, points) for m in self.matrices)
        return np.where(points[:, :1] < self.fold_x, left, right)


def fit(layout: Layout, markers: Markers, folded: bool) -> Mapping:
    """Least squares over all marker corners, separately for each half if the sheet is folded."""
    fold_x = float(layout.page_corners[:, 0].mean())

    def solve(ids: list[int]) -> np.ndarray:
        if len(ids) < 2:
            raise ValueError("fewer than 2 markers to work with")
        drawing = np.vstack([layout.marker_corners[i] for i in ids])
        photo = np.vstack([markers[i] for i in ids])
        return np.asarray(cv2.findHomography(drawing, photo)[0])

    if not folded:
        return Mapping([solve(list(markers))], fold_x)
    left = [i for i in markers if layout.marker_corners[i][:, 0].mean() < fold_x]
    return Mapping([solve(left), solve([i for i in markers if i not in left])], fold_x)


def leftover_error(layout: Layout, markers: Markers, folded: bool) -> dict[int, float]:
    """For each marker, how far off the mapping is there when that marker was not used, in mm.

    Checking a marker the mapping was fitted to would flatter us. The markers are all near the
    edge of the page, so this says little about the middle. The label check by eye covers that.
    """
    errors = {}
    for marker_id, seen in markers.items():
        others = {i: c for i, c in markers.items() if i != marker_id}
        expected = fit(layout, others, folded).to_photo(layout.marker_corners[marker_id])
        pixels = np.linalg.norm(expected - seen, axis=1).mean()
        side = np.linalg.norm(seen - np.roll(seen, 1, axis=0), axis=1).mean()
        errors[marker_id] = float(pixels / side * MARKER_MM)
    return errors


def box_corners(boxes: np.ndarray) -> np.ndarray:
    """(n, 4) boxes to (n, 4, 2) corner points, clockwise from top left."""
    return boxes[:, [0, 1, 2, 1, 2, 3, 0, 3]].reshape(-1, 4, 2)


def upright_boxes(corners: np.ndarray) -> np.ndarray:
    """The smallest upright box around each set of four corners."""
    return np.hstack([corners.min(axis=1), corners.max(axis=1)])


def move_boxes(mapping: Mapping, boxes: np.ndarray) -> np.ndarray:
    """The four corners of every box in the photo, shape (n, 4, 2)."""
    return mapping.to_photo(box_corners(boxes).reshape(-1, 2)).reshape(-1, 4, 2)


def hide_markers(photo: np.ndarray, layout: Layout, mapping: Mapping) -> np.ndarray:
    """Paint all 16 markers and the sheet number in the colour of the paper around them.

    A drawing photographed on a real site has no markers, so the detector and the straightening
    step must not see ours.
    """
    painted = photo.copy()
    for corners in [*layout.marker_corners.values(), layout.number_corners]:
        middle = corners.mean(axis=0)
        inner, outer = (mapping.to_photo(middle + (corners - middle) * grow)
                        for grow in (1.12, 1.3))
        # Work on a small cut-out, because a mask the size of a phone photo is slow.
        x, y, w, h = cv2.boundingRect(np.round(outer).astype(np.int32))
        x, y = max(x, 0), max(y, 0)
        area = painted[y : y + h, x : x + w]
        if area.size == 0:
            continue
        masks = [cv2.fillPoly(np.zeros(area.shape[:2], np.uint8),
                              [np.round(c - [x, y]).astype(np.int32)], 1) for c in (inner, outer)]
        ring = (masks[1] == 1) & (masks[0] == 0)
        if ring.any():
            area[masks[0] == 1] = np.median(area[ring], axis=0)
    return painted
