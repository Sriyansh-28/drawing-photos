"""Read symbol boxes from a PID2Graph .graphml file, and the class list we train on.

The class list was written after running scripts/list_labels.py on the real files
(see results/label_counts.csv). It was not guessed.
"""

from dataclasses import dataclass
from pathlib import Path

import cv2
import networkx as nx
import numpy as np

# Things a person would point at and call a symbol.
CLASSES = ["arrow", "general", "inlet/outlet", "instrumentation", "pump", "tank", "valve"]

# Not symbols: places where lines join or cross (fixed 8 pixel boxes) and the sheet's frame.
IGNORED = ["background", "connector", "crossing"]


@dataclass
class Drawing:
    name: str
    image_path: Path
    boxes: np.ndarray  # shape (n, 4): xmin, ymin, xmax, ymax in pixels
    labels: list[str]


def load_image(path: Path) -> np.ndarray:
    """Read an image, and fail loudly. cv2.imread just returns None when it can't."""
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(f"can't read image {path}")
    return image


def read_all_boxes(graphml: Path) -> tuple[np.ndarray, list[str]]:
    """Every labelled box in the file, including the ones we later ignore."""
    boxes, labels = [], []
    for _, node in nx.read_graphml(graphml).nodes(data=True):
        boxes.append([node["xmin"], node["ymin"], node["xmax"], node["ymax"]])
        labels.append(node["label"])
    return np.array(boxes, dtype=float).reshape(-1, 4), labels


def load_drawing(graphml: Path) -> Drawing:
    """The image path and symbol boxes of one drawing."""
    boxes, labels = read_all_boxes(graphml)
    unknown = set(labels) - set(CLASSES) - set(IGNORED)
    if unknown:
        raise ValueError(f"{graphml}: labels we have never seen: {sorted(unknown)}")
    keep = [i for i, label in enumerate(labels) if label in CLASSES]
    image = next(p for p in (graphml.with_suffix(s) for s in (".png", ".jpg")) if p.exists())
    return Drawing(graphml.stem, image, boxes[keep], [labels[i] for i in keep])


def load_folder(folder: Path) -> list[Drawing]:
    """All drawings in a folder, in number order."""
    return [load_drawing(p) for p in sorted(folder.glob("*.graphml"), key=lambda p: int(p.stem))]
