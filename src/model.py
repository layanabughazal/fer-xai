"""Compact CNN for 48x48 grayscale expression recognition."""
import torch.nn as nn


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

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))
