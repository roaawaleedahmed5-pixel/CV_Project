"""COCO-pretrained Mask R-CNN (ResNet-50 FPN) with new two-class heads.

What is pretrained, frozen or new:
* Backbone ResNet-50: COCO weights. The stem and layer1 are frozen,
  layer2-layer4 are fine-tuned (trainable_backbone_layers=3, torchvision's
  default). All batch-norm layers are frozen (FrozenBatchNorm2d), because
  batches of 2 photos are far too small to estimate batch statistics.
* FPN, RPN, RoIAlign box and mask heads: COCO weights, fine-tuned.
* Final box classifier/regressor and mask predictor: NEW, randomly
  initialised for 2 classes (0 = background, 1 = pet). COCO's 91 outputs are dropped.

The network is always built the same way, so a checkpoint reloaded with
pretrained=False has exactly the architecture that was trained. Plain
torchvision builders would silently switch to trainable BatchNorm without weights.
"""
import torch
from torchvision.models import resnet50
from torchvision.models.detection import MaskRCNN, MaskRCNN_ResNet50_FPN_Weights
from torchvision.models.detection._utils import overwrite_eps
from torchvision.models.detection.backbone_utils import _resnet_fpn_extractor
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from torchvision.ops.misc import FrozenBatchNorm2d

NUM_CLASSES = 2  # background + pet
WEIGHTS = MaskRCNN_ResNet50_FPN_Weights.COCO_V1


def build_model(pretrained: bool = True, min_size: int = 800, max_size: int = 1333,
                trainable_backbone_layers: int = 3) -> torch.nn.Module:
    """min_size/max_size: Mask R-CNN resizes each photo so its short side is
    min_size (long side at most max_size) before the network, and maps the
    predictions back to the original photo size afterwards."""
    backbone = _resnet_fpn_extractor(resnet50(weights=None, norm_layer=FrozenBatchNorm2d),
                                     trainable_backbone_layers)
    model = MaskRCNN(backbone, num_classes=len(WEIGHTS.meta["categories"]),
                     min_size=min_size, max_size=max_size)
    if pretrained:
        model.load_state_dict(WEIGHTS.get_state_dict(progress=True, check_hash=True))
    overwrite_eps(model, 0.0)  # the COCO_V1 weights were trained with batch-norm eps = 0
    box_in = model.roi_heads.box_predictor.cls_score.in_features      # 1024
    model.roi_heads.box_predictor = FastRCNNPredictor(box_in, NUM_CLASSES)
    mask_in = model.roi_heads.mask_predictor.conv5_mask.in_channels   # 256
    model.roi_heads.mask_predictor = MaskRCNNPredictor(mask_in, 256, NUM_CLASSES)
    return model


def count_parameters(model: torch.nn.Module) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    new = sum(p.numel() for m in (model.roi_heads.box_predictor, model.roi_heads.mask_predictor)
              for p in m.parameters())
    return {"total": total, "trainable": trainable, "frozen": total - trainable, "new_heads": new}
