import contextlib
import io

import numpy as np
import pytest

from drawing_photos.metrics import average_precision, iou_table, join, match, precision_recall


def test_iou_by_hand() -> None:
    a = np.array([[0.0, 0, 10, 10]])
    b = np.array([[5.0, 0, 15, 10], [20, 20, 30, 30], [0, 0, 10, 10]])
    assert np.allclose(iou_table(a, b), [[50 / 150, 0, 1]])


def test_a_second_hit_on_the_same_symbol_is_wrong() -> None:
    truth = np.array([[0.0, 0, 10, 10]])
    result = match(np.repeat(truth, 2, axis=0), np.array([0.6, 0.9]), truth)
    assert result.correct.tolist() == [True, False]
    assert precision_recall(result) == (0.5, 1.0)


def test_perfect_and_empty_detections() -> None:
    truth = np.array([[0.0, 0, 10, 10], [20, 20, 40, 40]])
    assert average_precision(match(truth, np.array([0.9, 0.8]), truth)) == 1.0
    assert average_precision(match(np.empty((0, 4)), np.empty(0), truth)) == 0.0


@pytest.mark.parametrize("seed", range(5))
def test_ap_equals_pycocotools(seed: int) -> None:
    coco_module = pytest.importorskip("pycocotools.coco")
    from pycocotools.cocoeval import COCOeval

    rng = np.random.default_rng(seed)
    ours, truths, found = [], [], []
    for image in range(1, 7):
        low = rng.uniform(0, 900, size=(20, 2))
        truth = np.hstack([low, low + rng.uniform(15, 60, size=(20, 2))])
        # At most 6 pixels of shift, so a 15 pixel box can't turn inside out. pycocotools
        # ignores such boxes, and the detector never produces them.
        shifted = truth[:15] + rng.uniform(-6, 6, size=(15, 4))
        noise = np.hstack([low[:8] + 300, low[:8] + 330])
        boxes, scores = np.vstack([shifted, noise]), rng.uniform(0.05, 1, 23)
        ours.append(match(boxes, scores, truth))
        for t in truth:
            w, h = t[2:] - t[:2]
            truths.append({"id": len(truths) + 1, "image_id": image, "category_id": 1,
                           "bbox": [t[0], t[1], w, h], "area": w * h, "iscrowd": 0})
        for b, s in zip(boxes, scores, strict=True):
            found.append({"image_id": image, "category_id": 1, "score": float(s),
                          "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]]})
    with contextlib.redirect_stdout(io.StringIO()):
        truth_set = coco_module.COCO()
        truth_set.dataset = {"images": [{"id": i} for i in range(1, 7)], "annotations": truths,
                             "categories": [{"id": 1}]}
        truth_set.createIndex()
        judge = COCOeval(truth_set, truth_set.loadRes(found), "bbox")
        judge.evaluate()
        judge.accumulate()
        judge.summarize()
    assert average_precision(join(ours)) == pytest.approx(judge.stats[1], abs=1e-6)
