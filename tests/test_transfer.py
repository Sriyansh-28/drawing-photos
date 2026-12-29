import cv2
import numpy as np
import pytest

from drawing_photos.sheet import make_layout
from drawing_photos.simulate import Shot, take_photo
from drawing_photos.straighten import find_page, straighten
from drawing_photos.transfer import (
    apply,
    find_markers,
    fit,
    hide_markers,
    leftover_error,
    move_boxes,
    sheet_number,
)

WIDTH, HEIGHT = 2604, 1744
KINDS = {
    "flat": {},
    "angle": {"tilt": 45, "turn": 10, "fill": 0.7},
    "shadow": {"shadow": True, "turn": -4},
    "far": {"fill": 0.45, "turn": 3},
    "folded": {"fold": 12, "tilt": 8},
}


def drawing() -> np.ndarray:
    image = np.full((HEIGHT, WIDTH, 3), 255, np.uint8)
    for x in range(100, WIDTH, 250):
        cv2.circle(image, (x, HEIGHT // 2), 30, (0, 0, 0), 2)
    cv2.rectangle(image, (30, 30), (WIDTH - 30, HEIGHT - 30), (0, 0, 0), 4)
    return image


def boxes() -> np.ndarray:
    low = np.random.default_rng(0).uniform(0, [WIDTH - 60, HEIGHT - 60], size=(200, 2))
    return np.hstack([low, low + 40])


@pytest.fixture(scope="module", params=KINDS)
def photo(request):  # type: ignore[no-untyped-def]
    picture, truth = take_photo(drawing(), 7, Shot(**KINDS[request.param]))
    return request.param, picture, truth


def test_boxes_land_where_they_should(photo) -> None:  # type: ignore[no-untyped-def]
    kind, picture, truth = photo
    markers = find_markers(cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY))
    assert sheet_number(markers) == 7
    assert len(markers) == 16
    layout = make_layout(7, WIDTH, HEIGHT)
    mapping = fit(layout, markers, folded=kind == "folded")
    moved = move_boxes(mapping, boxes())
    expected = truth(boxes()[:, [0, 1, 2, 1, 2, 3, 0, 3]].reshape(-1, 2)).reshape(-1, 4, 2)
    assert np.linalg.norm(moved - expected, axis=2).max() < 2
    assert max(leftover_error(layout, markers, kind == "folded").values()) < 0.3


def test_one_mapping_does_not_fit_a_folded_sheet() -> None:
    picture, _ = take_photo(drawing(), 7, Shot(**KINDS["folded"]))
    markers = find_markers(cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY))
    layout = make_layout(7, WIDTH, HEIGHT)
    one = max(leftover_error(layout, markers, folded=False).values())
    two = max(leftover_error(layout, markers, folded=True).values())
    assert one > 5 * two


def test_no_marker_is_left_after_painting(photo) -> None:  # type: ignore[no-untyped-def]
    kind, picture, _ = photo
    layout = make_layout(7, WIDTH, HEIGHT)
    markers = find_markers(cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY))
    hidden = hide_markers(picture, layout, fit(layout, markers, kind == "folded"))
    assert find_markers(cv2.cvtColor(hidden, cv2.COLOR_BGR2GRAY)) == {}


def test_the_page_is_found_without_markers(photo) -> None:  # type: ignore[no-untyped-def]
    kind, picture, truth = photo
    layout = make_layout(7, WIDTH, HEIGHT)
    markers = find_markers(cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY))
    hidden = hide_markers(picture, layout, fit(layout, markers, kind == "folded"))
    page = find_page(hidden)
    assert page is not None
    gaps = np.linalg.norm(page[:, None] - truth(layout.page_corners)[None], axis=2).min(axis=0)
    assert gaps.max() < 12  # in a picture 4000 pixels wide

    result = straighten(hidden)
    assert result is not None
    corners = apply(result[1], truth(layout.page_corners))
    height, width = result[0].shape[:2]
    frame = np.array([[0, 0], [width, 0], [width, height], [0, height]])
    assert np.abs(corners - frame).max() < 25  # upright, not upside down or mirrored


@pytest.mark.parametrize("tilt,turn,fold,shadow", [
    (50, -30, 0, False), (45, 80, 0, False), (30, 45, 0, True), (35, 100, 10, True),
])
def test_the_page_is_found_from_harder_viewpoints(
    tilt: float, turn: float, fold: float, shadow: bool
) -> None:
    picture, truth = take_photo(drawing(), 7, Shot(tilt=tilt, turn=turn, fold=fold, shadow=shadow,
                                                   fill=0.5))
    page = find_page(picture)
    assert page is not None
    corners = truth(make_layout(7, WIDTH, HEIGHT).page_corners)
    assert np.linalg.norm(page[:, None] - corners[None], axis=2).min(axis=0).max() < 12


def test_no_page_is_invented_on_an_empty_table() -> None:
    noise = np.random.default_rng(0).normal(60, 5, (3000, 4000, 3)).clip(0, 255).astype(np.uint8)
    assert find_page(noise) is None


def test_a_striped_table_is_not_taken_for_the_page() -> None:
    """Bright stripes that run off the picture used to win, because they cover the most area."""
    stripes = cv2.GaussianBlur(np.random.default_rng(0).normal(60, 60, (3000, 1)), (1, 9), 0)
    photo = np.repeat(stripes.clip(0, 255).astype(np.uint8), 4000, axis=1)
    photo = cv2.cvtColor(photo, cv2.COLOR_GRAY2BGR)
    sheet = np.array([[500, 400], [3500, 500], [3450, 2600], [450, 2500]])
    cv2.fillPoly(photo, [sheet], (200, 200, 200))
    page = find_page(photo)
    assert page is not None
    assert np.linalg.norm(page[:, None] - sheet[None], axis=2).min(axis=0).max() < 12


def test_the_true_places_include_the_bend_of_the_lens() -> None:
    picture, truth = take_photo(drawing(), 7, Shot(lens=0.003, turn=3))
    markers = find_markers(cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY))
    layout = make_layout(7, WIDTH, HEIGHT)
    gaps = [np.linalg.norm(truth(layout.marker_corners[i]) - seen, axis=1).max()
            for i, seen in markers.items()]
    assert max(gaps) < 1.5


def test_markers_are_not_seen_with_a_steady_offset() -> None:
    """Counting from a pixel's corner instead of its middle shifted every label by half a pixel."""
    picture, truth = take_photo(drawing(), 7, Shot(turn=3))
    layout = make_layout(7, WIDTH, HEIGHT)
    markers = find_markers(cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY))
    gaps = [seen - truth(layout.marker_corners[i]) for i, seen in markers.items()]
    assert np.abs(np.mean(gaps, axis=(0, 1))).max() < 0.2


def test_a_sheet_seen_from_far_to_the_side_is_not_turned() -> None:
    """Its long edges then look shorter than its short ones."""
    picture, truth = take_photo(drawing(), 7, Shot(tilt=50, side=0, fill=0.6))
    corners = make_layout(7, WIDTH, HEIGHT).page_corners
    result = straighten(picture)
    assert result is not None
    width, height = result[0].shape[1], result[0].shape[0]
    frame = np.array([[0, 0], [width, 0], [width, height], [0, height]])
    assert np.abs(apply(result[1], truth(corners)) - frame).max() < 25
