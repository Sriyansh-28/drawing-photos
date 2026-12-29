"""Find the sheet of paper in a photo from its own edges, and view it straight from above.

This never uses the markers. They are painted over before the photo gets here.
"""

import cv2
import numpy as np

from drawing_photos.sheet import PAGE_MM

SEARCH_SIDE = 1000  # the page is searched on a small copy of the photo
REFINE_SIDE = 2500  # its corners are then improved on a larger one
OUTPUT_LONG_SIDE = 3800  # about the page's size when the drawing in it is 3200 pixels wide


def quad_from_mask(mask: np.ndarray) -> tuple[np.ndarray, float] | None:
    """The largest bright blob as four corners, and how well four corners describe it (0 to 1)."""
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    blobs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not blobs:
        return None
    blob = max(blobs, key=cv2.contourArea)
    hull = cv2.convexHull(blob)
    # Too small to be the sheet, or it fills the whole picture and so has no edges to find.
    if not 0.1 < cv2.contourArea(hull) / mask.size < 0.97:
        return None
    for tolerance in np.linspace(0.01, 0.1, 19):
        quad = cv2.approxPolyDP(hull, tolerance * cv2.arcLength(hull, True), True)
        if len(quad) == 4:
            # The guide asks for table on every side, so a sheet never touches the picture's edge.
            # A striped table can, once the brightness limit is low.
            low, high = quad.min(axis=(0, 1)), quad.max(axis=(0, 1))
            if (low < 5).any() or (high > np.array(mask.shape[::-1]) - 6).any():
                return None
            a, b = (cv2.fillPoly(np.zeros(mask.shape, np.uint8), [c], 1) == 1 for c in (blob, quad))
            return quad.reshape(4, 2).astype(float), float((a & b).sum() / (a | b).sum())
        if len(quad) < 4:
            return None
    return None


def edge_line(start: np.ndarray, end: np.ndarray, middle: np.ndarray, grey: np.ndarray
              ) -> np.ndarray | None:
    """A line fitted to the paper's edge near `start`, on the side that runs from start to end.

    Only the first 40% of the side is used. A folded sheet has a bend halfway along its long
    sides, and one line through both parts would miss the corners.
    """
    along = (end - start) / np.linalg.norm(end - start)
    outward = np.array([along[1], -along[0]])
    if outward @ (start - middle) < 0:
        outward = -outward
    points = []
    for t in np.linspace(0.03, 0.4, 40):
        line = start + t * (end - start) + np.arange(-20, 21)[:, None] * outward
        x, y = np.round(line).astype(int).T
        if x.min() < 0 or y.min() < 0 or x.max() >= grey.shape[1] or y.max() >= grey.shape[0]:
            continue
        drop = -np.diff(grey[y, x].astype(float))  # paper is brighter than the table outside it
        if drop.max() > 5:
            points.append(line[drop.argmax()] + 0.5 * outward)
    if len(points) < 10:
        return None
    fitted = cv2.fitLine(np.array(points, np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01)
    dx, dy, x0, y0 = fitted.ravel()
    return np.array([dy, -dx, dx * y0 - dy * x0])  # a x + b y + c = 0


def refine(quad: np.ndarray, grey: np.ndarray) -> np.ndarray:
    """Move each corner to where the two paper edges next to it really meet."""
    smooth = cv2.GaussianBlur(grey, (5, 5), 0)
    middle = quad.mean(axis=0)
    result = quad.copy()
    for i, corner in enumerate(quad):
        one = edge_line(corner, quad[(i + 1) % 4], middle, smooth)
        two = edge_line(corner, quad[i - 1], middle, smooth)
        if one is None or two is None:
            continue
        x, y, w = np.cross(one, two)
        better = np.array([x / w, y / w])
        if np.linalg.norm(better - corner) < 0.05 * max(grey.shape):
            result[i] = better
    return result


def find_page(photo: np.ndarray) -> np.ndarray | None:
    """The four corners of the paper in photo pixels, or None if no clear sheet is found.

    The paper is brighter than the table. One brightness limit fails when a shadow lies on the
    paper, so we try several and keep the blob that looks most like a four-sided sheet.
    """
    grey = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY)

    def copy_of_side(side: int) -> tuple[np.ndarray, float]:
        scale = side / max(grey.shape)
        return cv2.resize(grey, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA), scale

    small, small_scale = copy_of_side(SEARCH_SIDE)
    smooth = cv2.GaussianBlur(small, (7, 7), 0)
    otsu, _ = cv2.threshold(smooth, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    found = [quad_from_mask((smooth > otsu * share).astype(np.uint8))
             for share in (1.1, 1.0, 0.9, 0.8, 0.7, 0.6, 0.5)]
    good = [f for f in found if f is not None and f[1] > 0.9]
    if not good:
        return None
    # Among the clearly four-sided blobs take the largest: a shadow edge can make a smaller one.
    quad = max(good, key=lambda f: cv2.contourArea(f[0].astype(np.float32)) * f[1])[0]
    larger, scale = copy_of_side(REFINE_SIDE)
    quad = quad / small_scale * scale
    for _ in range(3):  # a sharp corner starts too far off for one pass to see the paper's edge
        quad = refine(quad, larger)
    corners: np.ndarray = quad / scale
    return corners


def straighten(photo: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """The page seen from straight above, and the matrix that takes photo points to it.

    The page's edges don't say which side is up, and from far to the side the long edges can look
    shorter than the short ones. So we trust the person who took the photo to hold the phone
    upright: the side nearest the top of the photo becomes the top.
    """
    corners = find_page(photo)
    if corners is None:
        return None
    if cv2.contourArea(corners.astype(np.float32), oriented=True) < 0:
        corners = corners[::-1]  # go round clockwise, or the page would be mirrored
    heights = (corners + np.roll(corners, -1, axis=0))[:, 1]  # of the middle of each side, doubled
    corners = np.roll(corners, -heights.argmin(), axis=0)
    width, height = OUTPUT_LONG_SIDE, round(OUTPUT_LONG_SIDE * PAGE_MM[1] / PAGE_MM[0])
    target = np.array([[0, 0], [width, 0], [width, height], [0, height]], np.float32)
    matrix = cv2.getPerspectiveTransform(corners.astype(np.float32), target)
    return cv2.warpPerspective(photo, matrix, (width, height), flags=cv2.INTER_AREA), matrix
