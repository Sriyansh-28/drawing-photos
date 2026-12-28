import numpy as np

from drawing_photos.distort import distort


def test_boxes_follow_the_symbols() -> None:
    for seed in range(20):
        rng = np.random.default_rng(seed)
        boxes = np.array([[300.0, 300, 420, 380], [700, 600, 760, 720]])
        tile = np.full((1024, 1024), 255, np.uint8)
        for x1, y1, x2, y2 in boxes.astype(int):
            tile[y1:y2, x1:x2] = 0
        picture, moved = distort(tile, boxes, rng)
        assert picture.shape == tile.shape and picture.dtype == np.uint8
        for x1, y1, x2, y2 in moved.round().astype(int):
            middle = picture[(y1 + y2) // 2, (x1 + x2) // 2]
            assert middle < 60  # the box still sits on its black symbol
            assert picture[max(y1 - 25, 0), (x1 + x2) // 2] > middle


def test_a_window_without_symbols_is_fine() -> None:
    picture, boxes = distort(np.full((1024, 1024), 255, np.uint8), np.empty((0, 4)),
                             np.random.default_rng(0))
    assert boxes.shape == (0, 4) and picture.shape == (1024, 1024)
