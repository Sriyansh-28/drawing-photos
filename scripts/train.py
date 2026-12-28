"""Train the detector for one fold: python scripts/train.py --fold 1 --out runs/clean

Half of every batch comes from the 8 real training drawings, half from generated ones. The
number of steps is fixed in advance and the last weights are used, so the test drawings never
influence when training stops.
"""

import argparse
import csv
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from drawing_photos.detector import build_model, to_tensor
from drawing_photos.distort import distort
from drawing_photos.folds import FOLDS, check_no_leak, train_drawings
from drawing_photos.labels import CLASSES, Drawing, load_drawing, load_folder, load_image
from drawing_photos.tiles import WINDOW, boxes_in_window, crop, to_sheet_size

Sample = tuple[torch.Tensor, dict[str, torch.Tensor]]


class RandomWindows(Dataset[Sample]):
    """Random windows from the training sheets."""

    def __init__(self, real: list[Drawing], generated: list[Drawing], length: int,
                 photo_like: bool) -> None:
        self.length = length
        self.photo_like = photo_like
        self.groups = [[self._load(d) for d in group] for group in (real, generated)]

    @staticmethod
    def _load(drawing: Drawing) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        grey = cv2.cvtColor(load_image(drawing.image_path), cv2.COLOR_BGR2GRAY)
        sheet, scale = to_sheet_size(grey)
        classes = np.array([CLASSES.index(label) + 1 for label in drawing.labels])
        return sheet, drawing.boxes * scale, classes

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> Sample:
        rng = random.Random(index)  # each index is always the same window, so runs repeat
        sheet, boxes, classes = rng.choice(self.groups[index % 2])
        height, width = sheet.shape
        if rng.random() < 0.15:
            window = (0, 0, max(width, height))
        else:
            # Sizes around the test window, placed so that a randomly picked symbol is inside.
            side = rng.randint(int(WINDOW * 0.7), int(WINDOW * 1.4))
            x, y = boxes[rng.randrange(len(boxes)), :2].astype(int)
            window = (x - rng.randint(0, side - 40), y - rng.randint(0, side - 40), side)
        tile = crop(sheet, window)
        kept, source = boxes_in_window(boxes, window)
        for _ in range(rng.randrange(4)):  # quarter turns
            tile = np.rot90(tile)
            x1, y1, x2, y2 = kept.T
            kept = np.stack([y1, tile.shape[0] - x2, y2, tile.shape[0] - x1], axis=1)
        if self.photo_like and rng.random() < 0.8:  # keep one in five clean
            tile, kept = distort(tile, kept, np.random.default_rng(index))
        target = {
            "boxes": torch.from_numpy(kept.copy()).float().reshape(-1, 4),
            "labels": torch.from_numpy(classes[source]).long(),
        }
        return to_tensor(tile.copy()), target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, choices=FOLDS, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--photo-like", action="store_true", help="for measurement 4")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    real = [load_drawing(args.data / f"open100/{n}.graphml") for n in train_drawings(args.fold)]
    check_no_leak([d.image_path for d in real],
                  [args.data / f"open100/{n}.png" for n in FOLDS[args.fold]])
    generated = [d for part in ("synthetic", "dataset_pid") for d in load_folder(args.data / part)]
    print(f"fold {args.fold}: {len(real)} real and {len(generated)} generated drawings, {device}")

    windows = RandomWindows(real, generated, args.steps * args.batch, args.photo_like)
    loader = DataLoader(windows, args.batch, num_workers=args.workers,
                        collate_fn=lambda samples: tuple(zip(*samples, strict=True)))
    model = build_model().train().to(device)
    trained = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(trained, lr=0.01, momentum=0.9, weight_decay=1e-4)
    warmup = min(500, args.steps // 4)
    schedule = torch.optim.lr_scheduler.SequentialLR(optimizer, [
        torch.optim.lr_scheduler.LinearLR(optimizer, 0.01, total_iters=warmup),
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.steps - warmup),
    ], milestones=[warmup])
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")

    args.out.mkdir(parents=True, exist_ok=True)
    started, recent = time.time(), []
    with open(args.out / f"fold{args.fold}_log.csv", "w", newline="") as file:
        log = csv.writer(file)
        log.writerow(["step", "loss", "learning_rate", "minutes"])
        for step, (images, targets) in enumerate(loader, start=1):
            with torch.autocast(device, enabled=device == "cuda"):
                losses = model([i.to(device) for i in images],
                               [{k: v.to(device) for k, v in t.items()} for t in targets])
                loss = torch.stack(list(losses.values())).sum()
            optimizer.zero_grad()
            scaler.scale(loss).backward()  # type: ignore[no-untyped-call]
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trained, 10)
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            recent.append(loss.item())
            if step % 100 == 0 or step == args.steps:
                minutes = (time.time() - started) / 60
                row = [step, round(float(np.mean(recent)), 4), schedule.get_last_lr()[0],
                       round(minutes, 1)]
                log.writerow(row)
                file.flush()
                print("fold", args.fold, *row, flush=True)
                recent = []
    # Half precision halves the file and changes the scores by next to nothing.
    torch.save({k: v.half() if v.is_floating_point() else v for k, v in
                model.state_dict().items()}, args.out / f"fold{args.fold}.pt")


if __name__ == "__main__":
    main()
