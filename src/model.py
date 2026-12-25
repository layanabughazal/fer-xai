"""Models for 48x48 grayscale expression recognition.

EmotionCNN   -- compact CNN from Milestone 2 (unchanged architecture).
ResNet18FER  -- Milestone 3 comparison: ImageNet-pretrained ResNet-18 adapted to FER2013.
build_model  -- factory used by every script, so checkpoints are always rebuilt the same way.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def conv_block(cin, cout, pool):
    layers = [
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=False),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=False),
    ]
    if pool:
        layers.append(nn.MaxPool2d(2))
    return nn.Sequential(*layers)


class EmotionCNN(nn.Module):
    """4 conv blocks (32-64-128-256). Pooling only after blocks 1-2, so the last
    feature map is 12x12 -- finer than 6x6 and therefore better for Grad-CAM."""

    def __init__(self, num_classes=7, drop_conv=0.25, drop_fc=0.5):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(1, 32, True), nn.Dropout2d(drop_conv),     # 48 -> 24
            conv_block(32, 64, True), nn.Dropout2d(drop_conv),    # 24 -> 12
            conv_block(64, 128, False), nn.Dropout2d(drop_conv),  # 12
            conv_block(128, 256, False),                          # 12  <- Grad-CAM target
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(256, 128), nn.ReLU(inplace=False),
            nn.Dropout(drop_fc), nn.Linear(128, num_classes),
        )

    @property
    def gradcam_layer(self):
        return self.features[-1]

    def cam_layer(self, name="block4"):
        """Grad-CAM can target block 3 or block 4 (both 12x12)."""
        return {"block3": self.features[4], "block4": self.features[6]}[name]

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))


class ResNet18FER(nn.Module):
    """ImageNet ResNet-18 for 48x48 gray faces.
    The gray image is upsampled to 96x96, copied to 3 channels and ImageNet-normalised.
    The stem max-pool is removed so layer4 is 6x6 (instead of 3x3), giving Grad-CAM a usable map."""

    MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    def __init__(self, num_classes=7, pretrained=True):
        super().__init__()
        from torchvision.models import resnet18, ResNet18_Weights
        self.pretrained_loaded = False
        net = None
        if pretrained:
            try:
                net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
                self.pretrained_loaded = True
            except Exception as e:  # no internet -> say so loudly, never pretend
                print(f"WARNING: could not load ImageNet weights ({e}); training ResNet-18 from scratch")
        if net is None:
            net = resnet18(weights=None)
        net.maxpool = nn.Identity()
        net.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(512, num_classes))
        self.net = net
        self.register_buffer("mean", self.MEAN.clone())
        self.register_buffer("std", self.STD.clone())

    @property
    def gradcam_layer(self):
        return self.net.layer4

    def cam_layer(self, name="block4"):
        return {"block3": self.net.layer3, "block4": self.net.layer4}[name]

    def forward(self, x):
        x = F.interpolate(x, size=(96, 96), mode="bilinear", align_corners=False).repeat(1, 3, 1, 1)
        return self.net((x - self.mean) / self.std)


def build_model(name="cnn", pretrained=True):
    if name == "cnn":
        return EmotionCNN()
    if name == "resnet18":
        return ResNet18FER(pretrained=pretrained)
    raise ValueError(f"unknown model {name}")
