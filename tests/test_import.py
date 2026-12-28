import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, "scripts")
from import_photos import read_upright, save_clean  # noqa: E402


def test_location_and_other_metadata_are_gone_and_the_photo_is_upright(tmp_path: Path) -> None:
    exif = Image.Exif()
    exif[0x0112] = 6  # stored sideways
    exif[0x0110] = "Some Phone"
    exif.get_ifd(0x8825)[2] = (31.0, 23.0, 0.0)  # latitude
    Image.new("RGB", (400, 300), "white").save(tmp_path / "in.jpg", exif=exif)
    assert b"Some Phone" in (tmp_path / "in.jpg").read_bytes()

    photo = read_upright(tmp_path / "in.jpg")
    assert photo.shape == (400, 300, 3)
    save_clean(photo, tmp_path / "out.jpg")
    data = (tmp_path / "out.jpg").read_bytes()
    assert b"Exif" not in data and b"Some Phone" not in data
    with Image.open(tmp_path / "out.jpg") as clean:
        assert not clean.getexif()
        assert np.asarray(clean).shape == (400, 300, 3)
