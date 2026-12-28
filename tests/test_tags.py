import cv2
import numpy as np
import pytest

pytest.importorskip("rapidocr")

from rapidocr import RapidOCR  # noqa: E402

from drawing_photos.tags import cut_out, read, same  # noqa: E402
from scripts.read_tags import score  # noqa: E402


def test_reads_a_drawn_tag_upright_from_a_turned_picture() -> None:
    image = np.full((400, 400, 3), 255, np.uint8)
    cv2.circle(image, (200, 200), 60, (0, 0, 0), 2)
    cv2.putText(image, "PT", (175, 190), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    cv2.putText(image, "2048", (162, 230), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    # After half a turn, the symbol's own top left corner is at the bottom right.
    corners = np.array([[260, 260], [140, 260], [140, 140], [260, 140]])
    reader = RapidOCR(params={"Global.log_level": "error"})
    assert same("PT 2048", read(reader, cut_out(image[::-1, ::-1].copy(), corners)))


def test_only_the_exact_tag_counts() -> None:
    assert same("PT 1007A", "pt1007A")
    assert not same("PT 1007A", "PT 1007")
    assert not same("LIT 11858", "LIT 1858")


def test_share_right_is_per_version_and_photo_type() -> None:
    def row(version: str, kind: str, drawing: str, right: bool) -> dict[str, str]:
        return {"version": version, "photo_type": kind, "drawing": drawing, "right": str(right)}

    table = score([row("clean", "", "1", True), row("clean", "", "2", True),
                   row("raw", "flat", "1", True), row("raw", "far", "1", False)])
    shares = {(line[0], line[1]): line[2] for line in table}
    assert shares == {("clean", "all"): 1, ("raw", "all"): 0.5, ("raw", "flat"): 1,
                      ("raw", "far"): 0}
