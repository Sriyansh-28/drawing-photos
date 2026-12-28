"""Find location, time, phone model or any other metadata in a picture."""

from pathlib import Path

from PIL import Image


def has_metadata(path: Path) -> bool:
    with Image.open(path) as image:
        return bool(len(image.getexif())
                    or {"exif", "xmp", "comment", "icc_profile"} & set(image.info))
