from pathlib import Path

import cv2
import numpy as np
import pytest

pytest.importorskip("torch")

from drawing_photos.labels import Drawing  # noqa: E402
from scripts.train import RandomWindows  # noqa: E402


def test_distorted_windows_have_no_empty_boxes(tmp_path: Path) -> None:
    """Distortion pushes some symbols off the edge. Training stops on a box without height."""
    rng = np.random.default_rng(0)
    cv2.imwrite(str(tmp_path / "2.png"), np.full((2000, 3200), 255, np.uint8))
    corners = rng.uniform([0, 0], [3100, 1900], (300, 2))
    drawing = Drawing("2", tmp_path / "2.png", np.hstack([corners, corners + 40]), ["valve"] * 300)
    windows = RandomWindows([drawing], [drawing], 60, photo_like=True)
    for i in range(60):
        target = windows[i][1]
        boxes = target["boxes"]
        assert len(boxes) == len(target["labels"])
        assert (boxes[:, 2:] - boxes[:, :2] > 0).all()
        assert boxes.min() >= 0 and boxes.max() <= 1024
