from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from drawing_photos.detector import build_model, load_model  # noqa: E402


def test_a_saved_model_loads_back_and_gives_the_same_features(tmp_path: Path) -> None:
    torch.manual_seed(0)
    model = build_model(pretrained=False).eval()
    torch.save(model.state_dict(), tmp_path / "fold1.pt")
    again = load_model(tmp_path / "fold1.pt", "cpu")
    image = torch.from_numpy(np.random.default_rng(0).random((1, 3, 256, 256), dtype=np.float32))
    with torch.no_grad():
        for a, b in zip(model.backbone(image).values(), again.backbone(image).values(),
                        strict=True):
            assert torch.equal(a, b)
