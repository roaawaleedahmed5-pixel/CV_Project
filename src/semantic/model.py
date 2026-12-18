"""A compact U-Net with ResNet skip features and a three-logit head."""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet18_Weights, ResNet34_Weights, ResNet50_Weights, resnet18, resnet34, resnet50


def block(inputs, outputs):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, padding=1, bias=False),
        nn.BatchNorm2d(outputs), nn.ReLU(inplace=True),
        nn.Conv2d(outputs, outputs, 3, padding=1, bias=False),
        nn.BatchNorm2d(outputs), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, pretrained=True, depth=18, full_res=False):
        super().__init__()
        options = {18: (resnet18, ResNet18_Weights.IMAGENET1K_V1),
                   34: (resnet34, ResNet34_Weights.IMAGENET1K_V1),
                   50: (resnet50, ResNet50_Weights.IMAGENET1K_V2)}
        if depth not in options:
            raise ValueError("Supported encoder depths are 18, 34 and 50")
        factory, weights = options[depth]
        r = factory(weights=weights if pretrained else None)
        self.encoder = nn.ModuleList([
            nn.Sequential(r.conv1, r.bn1, r.relu),
            nn.Sequential(r.maxpool, r.layer1), r.layer2, r.layer3, r.layer4])
        self.decoder = nn.ModuleList([block(512+256, 128), block(128+128, 64),
                                      block(64+64, 48), block(48+64, 32)])
        # Bottleneck ResNet stages emit four times as many channels as basic blocks.
        self.adapters = nn.ModuleList(
            nn.Sequential(nn.Conv2d(4*c, c, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU())
            for c in (64, 128, 256, 512)) if depth == 50 else None
        self.refine = block(32 + 3, 16) if full_res else None
        self.head = nn.Conv2d(16 if full_res else 32, 3, 1)

    def forward(self, x):
        rgb = x
        skips = []
        for layer in self.encoder:
            x = layer(x)
            skips.append(x)
        if self.adapters is not None:
            skips[1:] = [a(y) for a, y in zip(self.adapters, skips[1:])]
            x = skips[-1]
        for layer, skip in zip(self.decoder, reversed(skips[:-1])):
            x = F.interpolate(x, scale_factor=2, mode="nearest")
            x = layer(torch.cat((x, skip), dim=1))
        if self.refine is not None:
            x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
            return self.head(self.refine(torch.cat([x, rgb.to(x.dtype)], dim=1)))
        return F.interpolate(self.head(x), scale_factor=2, mode="bilinear", align_corners=False)
