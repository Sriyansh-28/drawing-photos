"""Run the right fold's detector on images and save what it finds.

    python scripts/predict.py --weights runs/clean --images data/open100 --name clean

Each image is only ever shown to the detector that did not train on that drawing.
"""

import argparse
import json
from pathlib import Path

import cv2
import torch

from drawing_photos.detector import detect, load_model
from drawing_photos.folds import FOLDS, drawing_number, fold_of
from drawing_photos.labels import load_image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True, help="folder with fold1.pt, ...")
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--name", required=True, help="name of this measurement")
    parser.add_argument("--folds", type=int, nargs="+", default=list(FOLDS))
    parser.add_argument("--out", type=Path, default=Path("results/predictions"))
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = args.out / args.name
    out.mkdir(parents=True, exist_ok=True)
    images = sorted(p for p in args.images.iterdir() if p.suffix in (".png", ".jpg"))
    for fold in args.folds:
        mine = [p for p in images if fold_of(drawing_number(p)) == fold]
        if not mine:
            continue
        model = load_model(args.weights / f"fold{fold}.pt", device)
        for path in mine:
            grey = cv2.cvtColor(load_image(path), cv2.COLOR_BGR2GRAY)
            boxes, scores, labels = detect(model, grey, device)
            found = [{"label": label, "score": round(float(s), 4), "box": b.round(1).tolist()}
                     for label, s, b in zip(labels, scores, boxes, strict=True)]
            (out / f"{path.stem}.json").write_text(json.dumps(found))
            print(f"fold {fold} {path.name}: {len(found)} detections", flush=True)


if __name__ == "__main__":
    main()
