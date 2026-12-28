"""The detector: a Faster R-CNN from torchvision, started from COCO weights.

It is ordinary on purpose. torchvision is BSD-3 licensed, so this repo can stay MIT.
"""

from pathlib import Path

import numpy as np
import torch
from torchvision.models.detection import FasterRCNN, FasterRCNN_ResNet50_FPN_Weights
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.ops import FrozenBatchNorm2d, batched_nms

from drawing_photos.labels import CLASSES
from drawing_photos.tiles import NET_SIDE, boxes_to_sheet, crop, make_windows, to_sheet_size


def build_model(pretrained: bool = True) -> FasterRCNN:
    """COCO weights with a new last layer for our classes and anchors half the usual size.

    The network is assembled by hand, because torchvision's shortcut picks a different
    normalisation layer when no weights are requested, and a saved model would not load back.
    """
    # The usual anchors start at 32 pixels. Our arrows are about 22 pixels in a window.
    anchors = AnchorGenerator(
        sizes=((16,), (32,), (64,), (128,), (256,)), aspect_ratios=((0.5, 1.0, 2.0),) * 5
    )
    backbone = resnet_fpn_backbone(backbone_name="resnet50", weights=None, trainable_layers=3)
    model = FasterRCNN(backbone, num_classes=91, rpn_anchor_generator=anchors,
                       min_size=NET_SIDE, max_size=NET_SIDE, box_detections_per_img=300)
    for layer in model.modules():
        if isinstance(layer, FrozenBatchNorm2d):
            layer.eps = 0.0  # the COCO weights were trained with this value
    if pretrained:
        model.load_state_dict(FasterRCNN_ResNet50_FPN_Weights.DEFAULT.get_state_dict())
    features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(features, len(CLASSES) + 1)  # 0: background
    return model


def save_model(model: FasterRCNN, path: Path) -> None:
    """Save at half precision, which halves the file. The frozen normalisation variances stay
    at full precision: some are near 1e-16, and half precision would turn them into zeros."""
    torch.save({k: v if k.endswith("running_var") or not v.is_floating_point() else v.half()
                for k, v in model.state_dict().items()}, path)


def load_model(weights: Path, device: str) -> FasterRCNN:
    model = build_model(pretrained=False)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return model.float().eval().to(device)


def to_tensor(grey: np.ndarray) -> torch.Tensor:
    """A grey image as the three equal channels the COCO weights expect, from 0 to 1."""
    return (torch.from_numpy(grey).float() / 255).expand(3, -1, -1)


@torch.no_grad()
def detect(model: FasterRCNN, grey: np.ndarray, device: str
           ) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Find symbols on a whole sheet. Boxes come back in the pixels of the given image."""
    sheet, scale = to_sheet_size(grey)
    height, width = sheet.shape
    windows = make_windows(width, height)
    batch = 8 if device == "cuda" else 1  # a laptop has little memory to spare
    boxes, scores, classes = [], [], []
    for start in range(0, len(windows), batch):
        part = windows[start : start + batch]
        results = model([to_tensor(crop(sheet, w)).to(device) for w in part])
        for window, result in zip(part, results, strict=True):
            moved, keep = boxes_to_sheet(result["boxes"].cpu().numpy(), window, width, height)
            boxes.append(moved[keep])
            scores.append(result["scores"].cpu().numpy()[keep])
            classes.append(result["labels"].cpu().numpy()[keep])
    all_boxes, all_scores = np.concatenate(boxes), np.concatenate(scores)
    all_classes = np.concatenate(classes)
    # Windows overlap, so most symbols are found several times. Keep the best box of each.
    best = batched_nms(
        torch.from_numpy(all_boxes).float(), torch.from_numpy(all_scores).float(),
        torch.from_numpy(all_classes), iou_threshold=0.5,
    ).numpy()
    names = [CLASSES[c - 1] for c in all_classes[best]]
    return all_boxes[best] / scale, all_scores[best], names
