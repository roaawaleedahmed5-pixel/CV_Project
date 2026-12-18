"""A compact U-Net with ResNet-18 or ResNet-34 skip features and a three-logit head."""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet18_Weights, ResNet34_Weights, resnet18, resnet34


def block(inputs, outputs):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, padding=1, bias=False),
        nn.BatchNorm2d(outputs), nn.ReLU(inplace=True),
        nn.Conv2d(outputs, outputs, 3, padding=1, bias=False),
        nn.BatchNorm2d(outputs), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, pretrained=True, depth=18):
        super().__init__()
        if depth not in (18, 34):
            raise ValueError("Supported encoder depths are 18 and 34")
        factory, weights = ((resnet18, ResNet18_Weights) if depth == 18
                            else (resnet34, ResNet34_Weights))
        r = factory(weights=weights.IMAGENET1K_V1 if pretrained else None)
        self.encoder = nn.ModuleList([
            nn.Sequential(r.conv1, r.bn1, r.relu),
            nn.Sequential(r.maxpool, r.layer1), r.layer2, r.layer3, r.layer4])
        self.decoder = nn.ModuleList([block(512+256, 128), block(128+128, 64),
                                      block(64+64, 48), block(48+64, 32)])
        self.head = nn.Conv2d(32, 3, 1)

    def forward(self, x):
        skips = []
        for layer in self.encoder:
            x = layer(x)
            skips.append(x)
        for layer, skip in zip(self.decoder, reversed(skips[:-1])):
            x = F.interpolate(x, scale_factor=2, mode="nearest")
            x = layer(torch.cat((x, skip), dim=1))
        return F.interpolate(self.head(x), scale_factor=2, mode="bilinear", align_corners=False)
