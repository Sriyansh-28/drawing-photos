import cv2
import numpy as np
import pytest

from drawing_photos.sheet import DICTIONARY, MARKERS_PER_SHEET, make_layout, render_page

SIZES = [(2604, 1744), (1994, 1330), (3342, 2222)]  # real drawing sizes from OPEN100


@pytest.mark.parametrize("width,height", SIZES)
def test_markers_stay_on_the_page_and_off_the_drawing(width: int, height: int) -> None:
    layout = make_layout(3, width, height)
    assert len(layout.marker_corners) == MARKERS_PER_SHEET
    low, high = layout.page_origin, layout.page_origin + layout.page_size
    for corners in layout.marker_corners.values():
        assert (corners >= low).all() and (corners <= high).all()
        (x1, y1), (x2, y2) = corners[0], corners[2]
        assert x2 <= 0 or x1 >= width or y2 <= 0 or y1 >= height


def test_every_sheet_has_its_own_marker_ids() -> None:
    ids = [i for sheet in range(12) for i in make_layout(sheet, 2604, 1744).marker_corners]
    assert len(ids) == len(set(ids))
    assert max(ids) < 250


@pytest.mark.parametrize("width,height", SIZES)
def test_markers_are_found_where_the_layout_says(width: int, height: int) -> None:
    layout = make_layout(11, width, height)
    page = render_page(np.full((height, width, 3), 255, np.uint8), 11)
    found, ids, _ = cv2.aruco.ArucoDetector(DICTIONARY).detectMarkers(page)
    assert sorted(ids.ravel()) == sorted(layout.marker_corners)
    for corners, marker_id in zip(found, ids.ravel(), strict=True):
        expected = layout.marker_corners[marker_id] - layout.page_origin
        assert np.abs(corners[0] - expected).max() < 2
