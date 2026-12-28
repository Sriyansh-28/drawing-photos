"""Score detections: IoU, average precision, precision, recall, and ranges.

AP follows the COCO rule (precision read at 101 recall levels). A test checks that our numbers
equal those of pycocotools.
"""

from dataclasses import dataclass

import numpy as np

IOU_NEEDED = 0.5
SCORE_NEEDED = 0.5  # for precision and recall only; AP uses every score


def iou_table(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Overlap divided by union, for every box in a against every box in b."""
    low = np.maximum(a[:, None, :2], b[None, :, :2])
    high = np.minimum(a[:, None, 2:], b[None, :, 2:])
    overlap = (high - low).clip(0).prod(axis=2)
    area_a = (a[:, 2:] - a[:, :2]).prod(axis=1)
    area_b = (b[:, 2:] - b[:, :2]).prod(axis=1)
    table: np.ndarray = overlap / (area_a[:, None] + area_b[None, :] - overlap)
    return table


@dataclass
class Matches:
    """The detections of one class on one sheet, each marked right or wrong."""

    scores: np.ndarray
    correct: np.ndarray
    truths: int  # how many symbols of this class the sheet really has


def match(found: np.ndarray, scores: np.ndarray, truth: np.ndarray) -> Matches:
    """Best score first, each detection claims the free true box it overlaps most."""
    order = np.argsort(-scores, kind="stable")
    correct = np.zeros(len(order), dtype=bool)
    if len(truth) and len(found):
        table = iou_table(found[order], truth)
        for row in range(len(order)):
            best = int(table[row].argmax())
            if table[row, best] >= IOU_NEEDED:
                correct[row] = True
                table[:, best] = -1  # this symbol is taken, a second hit on it is wrong
    return Matches(scores[order], correct, len(truth))


def join(parts: list[Matches]) -> Matches:
    """Put the matches of several sheets together, best score first."""
    scores = np.concatenate([p.scores for p in parts])
    order = np.argsort(-scores, kind="stable")
    correct = np.concatenate([p.correct for p in parts])[order]
    return Matches(scores[order], correct, sum(p.truths for p in parts))


def average_precision(m: Matches) -> float:
    """Area under the precision-recall curve. NaN if there is nothing to find."""
    if m.truths == 0:
        return float("nan")
    if len(m.scores) == 0:
        return 0.0
    hits = np.cumsum(m.correct)
    recall = hits / m.truths
    precision = hits / np.arange(1, len(hits) + 1)
    precision = np.maximum.accumulate(precision[::-1])[::-1]  # best precision from here on
    index = np.searchsorted(recall, np.linspace(0, 1, 101), side="left")
    return float(np.append(precision, 0.0)[index].mean())


def precision_recall(m: Matches) -> tuple[float, float]:
    sure = m.scores >= SCORE_NEEDED
    hits = int(m.correct[sure].sum())
    precision = hits / int(sure.sum()) if sure.any() else float("nan")
    return precision, hits / m.truths if m.truths else float("nan")


def resample(drawings: int, rounds: int = 1000, seed: int = 0) -> np.ndarray:
    """Which drawings each round uses: whole drawings, drawn with replacement.

    Symbols on one sheet share a style, so they are not independent. Resampling single boxes
    would pretend we have over a thousand independent examples and give ranges too narrow.
    """
    return np.random.default_rng(seed).integers(0, drawings, size=(rounds, drawings))


def interval(values: np.ndarray) -> tuple[float, float]:
    """The middle 95% of the resampled values."""
    low, high = np.nanpercentile(values, [2.5, 97.5])
    return float(low), float(high)
