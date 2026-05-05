"""
1-D ResNet for PTB-XL multi-label ECG classification.

Architecture follows Strodthoff et al. (2021) arXiv:2004.13701, Table 2.
Original ResNet paper: He et al. (2016) arXiv:1512.03385.

Input shape:  (batch, 12, 1000)  — 12 leads × 1000 time steps @ 100 Hz
Output shape: (batch, 5)         — raw logits; apply sigmoid at inference
"""
import torch
import torch.nn as nn

from src.models.registry import register

SUPERCLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]


class ResBlock1D(nn.Module):
    """
    Conv, BN, ReLU, Dropout (rec 0.2),Conv,BN
    """

    def __init__(
        self,
        in_channels:  int,
        out_channels: int,
        kernel_size:  int = 7,
        stride:       int = 1,
        dropout:      float = 0.2,
    ) -> None:
        super().__init__()
        pad = kernel_size // 2

        self.block = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size,
                      stride=stride, padding=pad, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Conv1d(out_channels, out_channels, kernel_size,
                      stride=1, padding=pad, bias=False),
            nn.BatchNorm1d(out_channels),
        )

        self.shortcut = (
            nn.Sequential(
                nn.Conv1d(in_channels, out_channels,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels),
            )
            if in_channels != out_channels or stride != 1
            else nn.Identity()
        )

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.block(x) + self.shortcut(x))


class ResNet1D(nn.Module):

    def __init__(
        self,
        in_channels:  int   = 12,
        base_filters: int   = 64,
        n_classes:    int   = 5,
        kernel_size:  int   = 7,
        dropout:      float = 0.2, # less than 0.1 and regularisation effect is too small
    ) -> None:
        super().__init__()
        f = base_filters

        # Stem
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, f, kernel_size=7,
                      stride=2, padding=3, bias=False),
            nn.BatchNorm1d(f),
            nn.ReLU(inplace=True),
        )

        # Stages
        self.stage1 = self._make_stage(f,    f,    kernel_size, stride=1, dropout=dropout)
        self.stage2 = self._make_stage(f,    f*2,  kernel_size, stride=2, dropout=dropout)
        self.stage3 = self._make_stage(f*2,  f*4,  kernel_size, stride=2, dropout=dropout)
        self.stage4 = self._make_stage(f*4,  f*8,  kernel_size, stride=2, dropout=dropout)

        self.head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(f * 8, n_classes),
        )

    @staticmethod
    def _make_stage(
        in_channels:  int,
        out_channels: int,
        kernel_size:  int,
        stride:       int,
        dropout:      float,
        n_blocks:     int = 2,
    ) -> nn.Sequential:

        blocks = [
            ResBlock1D(in_channels, out_channels,
                       kernel_size, stride=stride, dropout=dropout)
        ]
        for _ in range(n_blocks - 1):
            blocks.append(
                ResBlock1D(out_channels, out_channels,
                           kernel_size, stride=1, dropout=dropout)
            )
        return nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        return self.head(x)


@register("baseline_resnet")
def build_baseline_resnet(config: dict) -> ResNet1D:
    """Factory registered under 'baseline_resnet' in MODEL_REGISTRY."""
    return ResNet1D(
        in_channels  = 12,
        base_filters = config.get("base_filters", 64),
        n_classes    = len(SUPERCLASSES),
        kernel_size  = config.get("kernel_size", 7),
        dropout      = config.get("dropout", 0.2),
    )
