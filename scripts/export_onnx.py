"""Export one fold's detector to ONNX, check it against PyTorch, and time both on the CPU.

    python scripts/export_onnx.py --weights weights/clean/fold1.pt --drawing 5

Writes the model next to the weights and the timings to results/onnx.csv. One window is timed,
because a whole sheet is just the same work done for every window.
"""

import argparse
import csv
import os
import platform
import time
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import onnxruntime
import torch

from drawing_photos.detector import load_model, to_tensor
from drawing_photos.labels import load_image
from drawing_photos.tiles import crop, make_windows, to_sheet_size

ROUNDS = 10  # timed runs per engine
CHECKED = 6  # windows compared between the two engines


def median_seconds(run: Callable[[], object]) -> float:
    run()  # the first call also sets things up, so it does not count
    times = []
    for _ in range(ROUNDS):
        start = time.perf_counter()
        run()
        times.append(time.perf_counter() - start)
    return float(np.median(times))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--drawing", type=int, required=True)
    parser.add_argument("--data", type=Path, default=Path("data"))
    args = parser.parse_args()

    model = load_model(args.weights, "cpu")
    grey = cv2.cvtColor(load_image(args.data / f"open100/{args.drawing}.png"), cv2.COLOR_BGR2GRAY)
    sheet, _ = to_sheet_size(grey)
    windows = make_windows(sheet.shape[1], sheet.shape[0])
    tile = to_tensor(crop(sheet, windows[len(windows) // 2])).contiguous()

    path = args.weights.with_suffix(".onnx")
    torch.onnx.export(model, ([tile],), str(path), opset_version=18, dynamo=False,
                      input_names=["image"], output_names=["boxes", "labels", "scores"])
    session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    inputs = {"image": tile.numpy()}

    difference = 0.0  # largest difference in any box side (pixels) or score
    for window in windows[:: len(windows) // CHECKED]:
        other = to_tensor(crop(sheet, window)).contiguous()
        with torch.no_grad():
            wanted = model([other])[0]
        boxes, labels, scores = session.run(None, {"image": other.numpy()})
        if not np.array_equal(labels, wanted["labels"].numpy()):
            raise SystemExit(f"ONNX and PyTorch find different symbols in window {window}")
        for ours, theirs in ((boxes, wanted["boxes"]), (scores, wanted["scores"])):
            difference = max(difference, float(np.abs(ours - theirs.numpy()).max(initial=0)))
        print(f"window {window}: the same {len(labels)} detections", flush=True)

    with torch.no_grad():
        timings = {"PyTorch": median_seconds(lambda: model([tile])),
                   "ONNX Runtime": median_seconds(lambda: session.run(None, inputs))}
    out = Path("results/onnx.csv")
    with open(out, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["engine", "seconds_per_window", "windows_per_sheet", "seconds_per_sheet",
                         "largest_difference", "processor", "threads"])
        for engine, seconds in timings.items():
            writer.writerow([engine, round(seconds, 2), len(windows),
                             round(seconds * len(windows), 1),
                             round(difference, 4), platform.processor(), os.cpu_count()])
    print(out.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
