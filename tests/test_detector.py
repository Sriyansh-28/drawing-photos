from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from drawing_photos.detector import build_model, load_model, save_model  # noqa: E402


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


def test_saving_keeps_the_tiny_variances_of_the_coco_weights(tmp_path: Path) -> None:
    """Half precision turned them into zeros once. Dividing by zero left no detections at all."""
    model = build_model(pretrained=False)
    variance = model.backbone.body.bn1.running_var
    variance.fill_(4e-16)  # the size of the smallest ones in the COCO weights
    save_model(model, tmp_path / "fold1.pt")
    again = load_model(tmp_path / "fold1.pt", "cpu")
    assert torch.equal(again.backbone.body.bn1.running_var, variance)
    with torch.no_grad():
        features = again.backbone.body.bn1(torch.ones(1, 64, 2, 2))
    assert torch.isfinite(features).all()
