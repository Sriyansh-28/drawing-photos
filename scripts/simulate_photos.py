"""Make 60 simulated phone photos: 12 sheets, each flat, at an angle, in shadow, far and folded.

    python scripts/simulate_photos.py

Writes photos/simulated/images/05_flat.jpg (not in git, run this to get them back) and
photos/simulated/truth/05_flat.json, the exact place of every box, which real photos can't have.
The same drawing and photo type always give the same picture.
"""

import json
from pathlib import Path

import cv2
import numpy as np

from drawing_photos.labels import load_folder, load_image
from drawing_photos.simulate import KINDS, random_shot, take_photo
from drawing_photos.transfer import box_corners


def main() -> None:
    images, truths = Path("photos/simulated/images"), Path("photos/simulated/truth")
    images.mkdir(parents=True, exist_ok=True)
    truths.mkdir(parents=True, exist_ok=True)
    for drawing in load_folder(Path("data/open100")):
        page = load_image(drawing.image_path)
        for i, kind in enumerate(KINDS):
            number = int(drawing.name)
            seed = number * len(KINDS) + i
            shot = random_shot(kind, np.random.default_rng(seed))
            photo, truth = take_photo(page, number, shot, seed)
            name = f"{number:02d}_{kind}"
            cv2.imwrite(str(images / f"{name}.jpg"), photo, [cv2.IMWRITE_JPEG_QUALITY, 95])
            corners = truth(box_corners(drawing.boxes).reshape(-1, 2)).reshape(-1, 4, 2)
            (truths / f"{name}.json").write_text(json.dumps(corners.round(1).tolist()))
            print(name, f"tilt {shot.tilt:.0f}, fold {shot.fold:.0f} degrees", flush=True)


if __name__ == "__main__":
    main()
