"""Custom CNN written for this project and trained from random initialisation."""
import math

import torch
from torch import nn


class ECA(nn.Module):
    """Efficient Channel Attention (Wang et al., CVPR 2020)."""

    def __init__(self, channels):
        super().__init__()
        k = int(abs((math.log2(channels) + 1) / 2))
        k = k if k % 2 else k + 1
        self.conv = nn.Conv1d(1, 1, k, padding=k // 2, bias=False)

    def forward(self, x):
        w = x.mean(dim=(2, 3))
        w = torch.sigmoid(self.conv(w.unsqueeze(1))).squeeze(1)
        return x * w[:, :, None, None]


def conv_bn(in_ch, out_ch, stride=1):
    return nn.Sequential(nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False), nn.BatchNorm2d(out_ch))


class ResidualBlock(nn.Module):
    def __init__(self, in_ch, out_ch, attention=False):
        super().__init__()
        self.conv1 = conv_bn(in_ch, out_ch, stride=2)
        self.conv2 = conv_bn(out_ch, out_ch)
        self.shortcut = nn.Sequential(nn.AvgPool2d(2), nn.Conv2d(in_ch, out_ch, 1, bias=False),
                                      nn.BatchNorm2d(out_ch))
        self.attention = ECA(out_ch) if attention else nn.Identity()
        self.act = nn.SiLU()

    def forward(self, x):
        y = self.conv2(self.act(self.conv1(x)))
        return self.act(self.attention(y) + self.shortcut(x))


class AidNet(nn.Module):
    """Stem followed by four residual stages, global average pooling and a linear classifier."""

    def __init__(self, num_classes=4, widths=(32, 64, 128, 192, 256), attention=False, dropout=0.3):
        super().__init__()
        self.stem = nn.Sequential(conv_bn(3, widths[0], stride=2), nn.SiLU())
        self.stages = nn.Sequential(*[ResidualBlock(a, b, attention) for a, b in zip(widths, widths[1:])])
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout),
                                  nn.Linear(widths[-1], num_classes))
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x):
        return self.head(self.stages(self.stem(x)))


def build_model(cfg):
    return AidNet(widths=tuple(cfg["widths"]), attention=cfg["attention"], dropout=cfg["dropout"])


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
