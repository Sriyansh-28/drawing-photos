"""Bring phone photos in: photos/raw/<type>/anything.jpg -> photos/images/05_flat.jpg

The markers say which drawing a photo shows. Only the pixels are copied, so location, time,
phone model and every other piece of metadata stay behind.
"""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from drawing_photos.transfer import find_markers, sheet_number

TYPES = ["flat", "angle", "shadow", "far", "folded"]
RAW, OUT = Path("photos/raw"), Path("photos/images")


def read_upright(path: Path) -> np.ndarray:
    """Pixels as BGR. Phones store sideways pictures plus a note to turn them, so we turn them."""
    with Image.open(path) as image:
        return cv2.cvtColor(np.asarray(ImageOps.exif_transpose(image).convert("RGB")),
                            cv2.COLOR_RGB2BGR)


def save_clean(photo: np.ndarray, path: Path) -> None:
    """Write a JPEG made only from pixels, then make sure no metadata is in it."""
    cv2.imwrite(str(path), photo, [cv2.IMWRITE_JPEG_QUALITY, 95])
    with Image.open(path) as check:
        if len(check.getexif()) or {"exif", "xmp", "comment", "icc_profile"} & set(check.info):
            path.unlink()
            raise RuntimeError(f"{path} still had metadata, so it was deleted")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    seen: dict[str, Path] = {}
    for kind in TYPES:
        for path in sorted((RAW / kind).glob("*")):
            if path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                print(f"SKIPPED {path}: not a JPEG or PNG")
                continue
            photo = read_upright(path)
            markers = find_markers(cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY))
            if len(markers) < 8:
                print(f"RETAKE  {path}: only {len(markers)} of 16 markers found")
                continue
            name = f"{sheet_number(markers):02d}_{kind}.jpg"
            if name in seen:
                print(f"SKIPPED {path}: {seen[name].name} is already {name}")
                continue
            seen[name] = path
            save_clean(photo, OUT / name)
            height, width = photo.shape[:2]
            print(f"ok      {path.name} -> {name}  {width}x{height}, {len(markers)} markers")
    print(f"{len(seen)} of 60 photos imported")


if __name__ == "__main__":
    main()
