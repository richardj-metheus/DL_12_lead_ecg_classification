"""
Three attention-augmented variants of xresnet1d101.

Model 1 – xresnet1d101_eca
    Every bottleneck block gains an ECA (Efficient Channel Attention) gate
    applied after the final conv/BN and before the residual addition.

Model 2 – xresnet1d101_eca_crosslead
    Same as Model 1, plus a CrossLeadAttention module inserted after each of
    the four residual stages (layer1–4).  CrossLeadAttention is multi-head
    self-attention over the time dimension so the network can mix information
    across temporal positions (and, implicitly, across the 12 ECG leads whose
    signal is distributed across channels at that depth).

Model 3 – xresnet1d101_attnpool
    Identical to the original xresnet1d101 (no ECA, no cross-lead attention),
    but the final AdaptiveAvgPool1d(1) is replaced by AttentionPooling: a
    learnable query vector attends to all time-step tokens via 8-head
    cross-attention, producing a single C-dimensional summary without
    discarding positional nuance.
"""

import math
import torch
import torch.nn as nn

from src.models.registry import register


class ECA(nn.Module):
    """Efficient Channel Attention
    Default gamma=2, b=1 as seen in strodthoff
    """

    def __init__(self, channels: int, gamma: int = 2, b: int = 1):
        super().__init__()
        t = int(abs(math.log2(channels) / gamma + b / gamma))
        k = t if t % 2 else t + 1          # ensure odd kernel
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        # Conv along channel axis (transposed view): (B, 1, C) → (B, 1, C)
        self.conv = nn.Conv1d(1, 1, kernel_size=k, padding=k // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.avg_pool(x)           
        y = y.squeeze(-1).unsqueeze(1) 
        y = self.conv(y)               
        y = y.squeeze(1).unsqueeze(-1) 
        y = self.sigmoid(y)
        return x * y     


class CrossLeadAttention(nn.Module):

    def __init__(self, channels: int, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(channels)
        self.attn = nn.MultiheadAttention(
            embed_dim=channels,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x : (B, C, T)
        x_t = x.permute(0, 2, 1)               # (B, T, C)
        normed = self.norm(x_t)
        attn_out, _ = self.attn(normed, normed, normed)
        x_t = x_t + self.drop(attn_out)         # residual
        return x_t.permute(0, 2, 1)             # (B, C, T)


class AttentionPooling(nn.Module):


    def __init__(self, channels: int, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(channels)
        # Learnable aggregate query: shape (1, 1, C), broadcast over batch
        self.query = nn.Parameter(torch.empty(1, 1, channels))
        nn.init.trunc_normal_(self.query, std=0.02)
        self.attn = nn.MultiheadAttention(
            embed_dim=channels,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x : (B, C, T)
        B = x.size(0)
        kv = x.permute(0, 2, 1)
        kv = self.norm(kv)
        q = self.query.expand(B, -1, -1) 
        out, _ = self.attn(q, kv, kv) 
        return out.squeeze(1)                

class XresBlock(nn.Module):
    """Original xresnet1d101 bottleneck block"""

    def __init__(self, in_channels: int, out_channel: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channel, kernel_size=1, bias=False)
        self.bn1   = nn.BatchNorm1d(out_channel)

        self.conv2 = nn.Conv1d(
            out_channel, out_channel, kernel_size=3,
            stride=stride, padding=1, bias=False,
        )
        self.bn2     = nn.BatchNorm1d(out_channel)
        self.dropout = nn.Dropout(0.2)

        self.conv3 = nn.Conv1d(out_channel, out_channel * 4, kernel_size=1, bias=False)
        self.bn3   = nn.BatchNorm1d(out_channel * 4)
        self.relu  = nn.ReLU(inplace=True)

        self.downsample = self._build_downsample(in_channels, out_channel, stride)

    @staticmethod
    def _build_downsample(in_channels, out_channel, stride):
        if stride == 1 and in_channels == out_channel * 4:
            return None
        if stride != 1:
            return nn.Sequential(
                nn.AvgPool1d(kernel_size=2, stride=2, ceil_mode=True),
                nn.Conv1d(in_channels, out_channel * 4, kernel_size=1, stride=1, bias=False),
                nn.BatchNorm1d(out_channel * 4),
            )
        return nn.Sequential(
            nn.Conv1d(in_channels, out_channel * 4, kernel_size=1, bias=False),
            nn.BatchNorm1d(out_channel * 4),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.downsample(x) if self.downsample is not None else x

        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.dropout(out)
        out = self.bn3(self.conv3(out))
        out = out + identity
        return self.relu(out)

class XresBlockECA(nn.Module):
    """Bottleneck block with ECA applied after conv3/BN3, before residual add."""

    def __init__(self, in_channels: int, out_channel: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channel, kernel_size=1, bias=False)
        self.bn1   = nn.BatchNorm1d(out_channel)

        self.conv2 = nn.Conv1d(
            out_channel, out_channel, kernel_size=3,
            stride=stride, padding=1, bias=False,
        )
        self.bn2     = nn.BatchNorm1d(out_channel)
        self.dropout = nn.Dropout(0.2)

        self.conv3 = nn.Conv1d(out_channel, out_channel * 4, kernel_size=1, bias=False)
        self.bn3   = nn.BatchNorm1d(out_channel * 4)
        self.eca   = ECA(out_channel * 4)        # ← channel recalibration
        self.relu  = nn.ReLU(inplace=True)

        self.downsample = XresBlock._build_downsample(in_channels, out_channel, stride)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.downsample(x) if self.downsample is not None else x

        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.dropout(out)
        out = self.bn3(self.conv3(out))
        out = self.eca(out)
        out = out + identity
        return self.relu(out)

def _build_stem(in_channels: int, out_channel: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv1d(in_channels, out_channel, kernel_size=3, stride=2, padding=1, bias=False),
        nn.BatchNorm1d(out_channel),
        nn.ReLU(inplace=True),

        nn.Conv1d(out_channel, out_channel, kernel_size=3, stride=1, padding=1, bias=False),
        nn.BatchNorm1d(out_channel),
        nn.ReLU(inplace=True),

        nn.Conv1d(out_channel, out_channel * 2, kernel_size=3, stride=1, padding=1, bias=False),
        nn.BatchNorm1d(out_channel * 2),
        nn.ReLU(inplace=True),

        nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
    )


def _make_layer(block_cls, in_channels, out_channel, stride, block_size):
    layers = [block_cls(in_channels, out_channel, stride)]
    for _ in range(1, block_size):
        layers.append(block_cls(out_channel * 4, out_channel, 1))
    return nn.Sequential(*layers)

class xresnet1d101_eca(nn.Module):
    """xresnet1d101 with ECA at every bottleneck block.
    """

    def __init__(self, in_channels: int = 12, out_channel: int = 32, num_classes: int = 5):
        super().__init__()
        self.stem   = _build_stem(in_channels, out_channel)
        self.layer1 = _make_layer(XresBlockECA,  64, 64,  stride=1, block_size=3)
        self.layer2 = _make_layer(XresBlockECA, 256, 128, stride=2, block_size=4)
        self.layer3 = _make_layer(XresBlockECA, 512, 256, stride=2, block_size=23)
        self.layer4 = _make_layer(XresBlockECA, 1024, 512, stride=2, block_size=3)
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.linear  = nn.Linear(512 * 4, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.linear(x)


@register("xresnet1d101_eca")
def build_xresnet1d101_eca(config: dict) -> xresnet1d101_eca:
    return xresnet1d101_eca(
        in_channels=12,
        out_channel=32,
        num_classes=int(config.get("num_classes", 5)),
    )

class xresnet1d101_eca_crosslead(nn.Module):
    """xresnet1d101 with ECA at every block + CrossLeadAttention after each stage.
    """

    def __init__(
        self,
        in_channels: int = 12,
        out_channel: int = 32,
        num_classes: int = 5,
        num_heads: int = 4,
    ):
        super().__init__()
        self.stem = _build_stem(in_channels, out_channel)

        self.layer1 = _make_layer(XresBlockECA,  64,  64,  stride=1, block_size=3)
        self.cla1   = CrossLeadAttention(256,  num_heads=num_heads)

        self.layer2 = _make_layer(XresBlockECA, 256, 128, stride=2, block_size=4)
        self.cla2   = CrossLeadAttention(512,  num_heads=num_heads)

        self.layer3 = _make_layer(XresBlockECA, 512, 256, stride=2, block_size=23)
        self.cla3   = CrossLeadAttention(1024, num_heads=num_heads)

        self.layer4 = _make_layer(XresBlockECA, 1024, 512, stride=2, block_size=3)
        self.cla4   = CrossLeadAttention(2048, num_heads=num_heads)

        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.linear  = nn.Linear(512 * 4, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.cla1(self.layer1(x))
        x = self.cla2(self.layer2(x))
        x = self.cla3(self.layer3(x))
        x = self.cla4(self.layer4(x))
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.linear(x)


@register("xresnet1d101_eca_crosslead")
def build_xresnet1d101_eca_crosslead(config: dict) -> xresnet1d101_eca_crosslead:
    return xresnet1d101_eca_crosslead(
        in_channels=12,
        out_channel=32,
        num_classes=int(config.get("num_classes", 5)),
        num_heads=int(config.get("num_heads", 4)),
    )

class xresnet1d101_attnpool(nn.Module):
    """xresnet1d101 with learned-query attention pooling replacing avg pool.
    """

    def __init__(
        self,
        in_channels: int = 12,
        out_channel: int = 32,
        num_classes: int = 5,
        num_heads: int = 8,
    ):
        super().__init__()
        self.stem   = _build_stem(in_channels, out_channel)
        self.layer1 = _make_layer(XresBlock,  64,  64,  stride=1, block_size=3)
        self.layer2 = _make_layer(XresBlock, 256, 128,  stride=2, block_size=4)
        self.layer3 = _make_layer(XresBlock, 512, 256,  stride=2, block_size=23)
        self.layer4 = _make_layer(XresBlock, 1024, 512, stride=2, block_size=3)
        # Drop-in replacement for AdaptiveAvgPool1d(1)
        self.attn_pool = AttentionPooling(512 * 4, num_heads=num_heads)
        self.linear    = nn.Linear(512 * 4, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.attn_pool(x)   # (B, 2048) — already flat, no flatten needed
        return self.linear(x)


@register("xresnet1d101_attnpool")
def build_xresnet1d101_attnpool(config: dict) -> xresnet1d101_attnpool:
    return xresnet1d101_attnpool(
        in_channels=12,
        out_channel=32,
        num_classes=int(config.get("num_classes", 5)),
        num_heads=int(config.get("num_heads", 8)),
    )

class xresnet1d101_eca_attnpool(nn.Module):
    """xresnet1d101 with ECA at every block *and* attention pooling at the head.

    Combines the two orthogonal attention mechanisms from Models 1 and 3:

    """

    def __init__(
        self,
        in_channels: int = 12,
        out_channel: int = 32,
        num_classes: int = 5,
        num_heads: int = 8,
    ):
        super().__init__()
        self.stem   = _build_stem(in_channels, out_channel)
        self.layer1 = _make_layer(XresBlockECA,  64,  64,  stride=1, block_size=3)
        self.layer2 = _make_layer(XresBlockECA, 256, 128,  stride=2, block_size=4)
        self.layer3 = _make_layer(XresBlockECA, 512, 256,  stride=2, block_size=23)
        self.layer4 = _make_layer(XresBlockECA, 1024, 512, stride=2, block_size=3)
        # Learned-query attention pool replaces AdaptiveAvgPool1d(1)
        self.attn_pool = AttentionPooling(512 * 4, num_heads=num_heads)
        self.linear    = nn.Linear(512 * 4, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.attn_pool(x)   # (B, 2048) — already flat, no flatten needed
        return self.linear(x)


@register("xresnet1d101_eca_attnpool")
def build_xresnet1d101_eca_attnpool(config: dict) -> xresnet1d101_eca_attnpool:
    return xresnet1d101_eca_attnpool(
        in_channels=12,
        out_channel=32,
        num_classes=int(config.get("num_classes", 5)),
        num_heads=int(config.get("num_heads", 8)),
    )

if __name__ == "__main__":
    batch = torch.randn(4, 12, 1000)

    for cls in (
        xresnet1d101_eca,
        xresnet1d101_eca_crosslead,
        xresnet1d101_attnpool,
        xresnet1d101_eca_attnpool,
    ):
        model = cls()
        model.eval()
        with torch.no_grad():
            out = model(batch)
        n_params = sum(p.numel() for p in model.parameters()) / 1e6
        print(f"{cls.__name__:40s}  output={tuple(out.shape)}  params={n_params:.1f}M")
