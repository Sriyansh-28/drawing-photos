import numpy as np

from drawing_photos.tiles import (
    STRIDE,
    boxes_in_window,
    boxes_to_sheet,
    crop,
    make_windows,
)

WIDTH, HEIGHT = 3200, 2136


def test_every_symbol_smaller_than_the_stride_is_whole_in_some_window() -> None:
    rng = np.random.default_rng(0)
    low = rng.uniform(0, [WIDTH - STRIDE, HEIGHT - STRIDE], size=(500, 2))
    boxes = np.hstack([low, low + rng.uniform(15, STRIDE - 8, size=(500, 2))])
    whole = np.zeros(500, dtype=bool)
    for left, top, side in make_windows(WIDTH, HEIGHT)[:-1]:
        inside = (boxes[:, :2] >= [left, top]) & (boxes[:, 2:] <= [left + side, top + side])
        whole |= inside.all(axis=1)
    assert whole.all()


def test_a_box_survives_the_trip_into_a_window_and_back() -> None:
    box = np.array([[1000.0, 900.0, 1050.0, 960.0]])
    for window in make_windows(WIDTH, HEIGHT)[:-1]:
        inside, _ = boxes_in_window(box, window)
        moved, keep = boxes_to_sheet(inside, window, WIDTH, HEIGHT)
        if keep.any():
            assert np.allclose(moved, box)


def test_a_symbol_cut_by_a_window_edge_is_dropped_but_one_at_the_sheet_edge_is_kept() -> None:
    at_left_edge = np.array([[0.0, 500.0, 60.0, 560.0]])
    assert not boxes_to_sheet(at_left_edge, (400, 0, 800), WIDTH, HEIGHT)[1].any()
    assert boxes_to_sheet(at_left_edge, (0, 0, 800), WIDTH, HEIGHT)[1].all()


def test_crop_pads_with_white() -> None:
    tile = crop(np.zeros((100, 100), np.uint8), (0, 0, 200))
    assert tile[10, 10] == 0 and tile[-10, -10] == 255
