"""The printed page: one drawing on A4 landscape with ArUco markers around it.

All positions are in the drawing's own pixels, so the drawing is pasted in without resizing
and a box from the dataset needs no conversion before we map it to a photo. Points left of
or above the drawing simply have negative coordinates.
"""

from dataclasses import dataclass

import cv2
import numpy as np

PAGE_MM = (297.0, 210.0)
DRAWING_MM = (249.0, 166.0)  # largest space a drawing may fill
MARKER_MM = 13.0
EDGE_MM = 7.0  # gap from paper edge to marker, because home printers can't print to the edge
MARKERS_PER_SHEET = 16
# 250 different markers, so each sheet gets its own ids and a photo identifies its drawing.
DICTIONARY = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_250)


@dataclass
class Layout:
    page_origin: np.ndarray  # top left corner of the paper, in drawing pixels (negative)
    page_size: np.ndarray  # paper width and height in pixels
    marker_size: int
    marker_corners: dict[int, np.ndarray]  # id -> (4, 2): clockwise from top left
    number_corners: np.ndarray  # (4, 2): the area around the printed sheet number

    @property
    def page_corners(self) -> np.ndarray:
        (x, y), (w, h) = self.page_origin, self.page_size
        return np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], dtype=float)


def make_layout(sheet: int, width: int, height: int) -> Layout:
    """Where the paper and its 16 markers sit around a drawing of this size.

    Six markers along the top and bottom and two down each side. No marker sits on the middle
    of the page, so folding the sheet in half does not crease one.
    """
    px_per_mm = max(width / DRAWING_MM[0], height / DRAWING_MM[1])
    page = np.round(np.array(PAGE_MM) * px_per_mm).astype(int)
    origin = -((page - [width, height]) // 2)
    size, edge = round(MARKER_MM * px_per_mm), round(EDGE_MM * px_per_mm)

    left, top = origin + edge
    right, bottom = origin + page - edge - size
    columns = np.linspace(left, right, 6).round().astype(int)
    rows = np.linspace(top, bottom, 4).round().astype(int)[1:3]
    places = [(x, top) for x in columns] + [(x, bottom) for x in columns]
    places += [(left, y) for y in rows] + [(right, y) for y in rows]

    unit = np.array([[0, 0], [1, 0], [1, 1], [0, 1]]) * size
    first_id = sheet * MARKERS_PER_SHEET
    # OpenCV puts 0 in the middle of the first pixel, so a marker starts half a pixel before that.
    corners = {first_id + i: unit + place - 0.5 for i, place in enumerate(places)}
    number = np.array([[38, 8], [54, 8], [54, 18], [38, 18]]) * px_per_mm + origin
    return Layout(origin, page, size, corners, number)


def render_page(drawing: np.ndarray, sheet: int) -> np.ndarray:
    """A picture of the whole page, at the drawing's own resolution."""
    height, width = drawing.shape[:2]
    layout = make_layout(sheet, width, height)
    page = np.full((layout.page_size[1], layout.page_size[0], 3), 255, np.uint8)

    def paste(image: np.ndarray, x: int, y: int) -> None:
        x, y = x - layout.page_origin[0], y - layout.page_origin[1]
        page[y : y + image.shape[0], x : x + image.shape[1]] = image

    paste(drawing, 0, 0)
    for marker_id, corners in layout.marker_corners.items():
        marker = cv2.aruco.generateImageMarker(DICTIONARY, marker_id, layout.marker_size)
        x, y = (corners[0] + 0.5).astype(int)
        paste(cv2.cvtColor(marker, cv2.COLOR_GRAY2BGR), x, y)

    px_per_mm = layout.page_size[0] / PAGE_MM[0]
    place = (int(40 * px_per_mm), int(16 * px_per_mm))
    cv2.putText(page, f"{sheet}", place, cv2.FONT_HERSHEY_SIMPLEX, 0.22 * px_per_mm, (0, 0, 0),
                max(2, round(0.5 * px_per_mm)))
    return page
