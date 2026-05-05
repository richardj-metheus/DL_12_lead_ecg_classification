"""
1-D ResNet + Attention

I need to test the effect of attention on the baseline resnet model. I want to do that using two attention mechanisms - SE attention for channel attention and 
Multihead attention for temporal features. I think that ultimately a combination of both might be the best because that's how 
doctors make the diagnoses.

"se": Squeeze-and-Excitation
"mhsa": Multi-Head Self-Attention
Both modules are placed after every stage (4 total), before the classification head.

"""

import torch
import torch.nn as nn

from src.models.registry import register
from src.models.resnet import ResBlock1D

SUPERCLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]


# ---------------------------------------------------------------------------
# Attention modules
# ---------------------------------------------------------------------------

class SEBlock1D(nn.Module):

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        bottleneck = max(channels //reduction, 1) 

        self.squeeze = nn.AdaptiveAvgPool1d(1)
        self.excite = nn.Sequential(
            nn.Flatten(),
            nn.Linear(channels, bottleneck, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(bottleneck, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = self.excite(self.squeeze(x)) 

        return x * gate.unsqueeze(-1)


class TemporalMHSA1D(nn.Module):

    def __init__(
        self,
        channels:  int,
        num_heads: int   = 8,
        attn_drop: float = 0.0,
    ) -> None:
        super().__init__()
        if channels % num_heads != 0:
            raise ValueError(
                f"channels ({channels}) must be divisible by num_heads ({num_heads}). "
                f"head_dim would be {channels}/{num_heads} = {channels/num_heads:.1f}."
            )

        self.norm = nn.LayerNorm(channels)

        self.attn = nn.MultiheadAttention(
            embed_dim   = channels,
            num_heads   = num_heads,
            dropout     = attn_drop,
            batch_first = True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_t = x.permute(0, 2, 1) 
        x_norm = self.norm(x_t)  
        attn_out, _ = self.attn(x_norm, x_norm, x_norm)
        return (x_t + attn_out).permute(0, 2, 1)


def _build_attention(
    attention_type: str,
    channels:       int,
    se_reduction:   int,
    mhsa_heads:     int,
) -> nn.Module:
    """
    Construct the right attention block for a given channel width.

    Having a single dispatch function means adding a third attention type
    later only requires touching this function and the config schema.
    """
    if attention_type == "se":
        return SEBlock1D(channels, reduction=se_reduction)
    if attention_type == "mhsa":
        return TemporalMHSA1D(channels, num_heads=mhsa_heads)
    raise ValueError(
        f"Unknown attention_type '{attention_type}'. Valid options: 'se', 'mhsa'."
    )


class ResNet1DAttention(nn.Module):

    def __init__(
        self,
        in_channels:    int   = 12,
        base_filters:   int   = 64,
        n_classes:      int   = 5,
        kernel_size:    int   = 7,
        dropout:        float = 0.2,
        attention_type: str   = "se",
        se_reduction:   int   = 8,
        mhsa_heads:     int   = 8,
    ) -> None:
        super().__init__()
        f = base_filters
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, f, kernel_size=7,
                      stride=2, padding=3, bias=False),
            nn.BatchNorm1d(f),
            nn.ReLU(inplace=True),
        )

        def attn(channels: int) -> nn.Module:
            return _build_attention(attention_type, channels, se_reduction, mhsa_heads)

        self.stage1 = self._make_stage(f,    f,    kernel_size, stride=1, dropout=dropout)
        self.attn1  = attn(f)

        self.stage2 = self._make_stage(f,    f*2,  kernel_size, stride=2, dropout=dropout)
        self.attn2  = attn(f*2)

        self.stage3 = self._make_stage(f*2,  f*4,  kernel_size, stride=2, dropout=dropout)
        self.attn3  = attn(f*4)

        self.stage4 = self._make_stage(f*4,  f*8,  kernel_size, stride=2, dropout=dropout)
        self.attn4  = attn(f*8)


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
        x = self.attn1(self.stage1(x))
        x = self.attn2(self.stage2(x))
        x = self.attn3(self.stage3(x))
        x = self.attn4(self.stage4(x))
        return self.head(x)


@register("resnet_attention")
def build_resnet_attention(config: dict) -> ResNet1DAttention:

    return ResNet1DAttention(
        in_channels    = 12,
        base_filters   = config.get("base_filters",   64),
        n_classes      = len(SUPERCLASSES),
        kernel_size    = config.get("kernel_size",    7),
        dropout        = config.get("dropout",        0.2),
        attention_type = config.get("attention_type", "se"),
        se_reduction   = config.get("se_reduction",   8),
        mhsa_heads     = config.get("mhsa_heads",     8),
    )
