import torch
import torch.nn as nn

from src.models.registry import register

class XresBlock(nn.Module):
    def __init__(self, in_channels, out_channel, stride=1):
        super().__init__()

        self.conv1 = nn.Conv1d(in_channels, out_channel, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channel)

        self.conv2 = nn.Conv1d(out_channel, out_channel, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channel)

        self.dropout = nn.Dropout(0.2)

        self.conv3 = nn.Conv1d(out_channel, out_channel*4, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm1d(out_channel * 4)

        self.relu = nn.ReLU(inplace=True)

        self.downsample = None
        if stride != 1 or in_channels != out_channel * 4:
            if stride != 1:
                self.downsample = nn.Sequential(
                    nn.AvgPool1d(kernel_size=2, stride=2, ceil_mode=True),
                    nn.Conv1d(in_channels, out_channel * 4, kernel_size=1, stride=1, bias=False),
                    nn.BatchNorm1d(out_channel * 4)
                )
            else:
                self.downsample = nn.Sequential(
                    nn.Conv1d(in_channels, out_channel * 4, kernel_size=1, bias=False),
                    nn.BatchNorm1d(out_channel * 4)
                )
    def forward(self, x):
        out = None
        identity = x
        if self.downsample is not None:
            identity = self.downsample(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.dropout(out)

        out = self.conv3(out)
        out = self.bn3(out)

        out += identity

        out = self.relu(out)
        return out


class xresnet1d101(nn.Module):
    def __init__(self, in_channels=12, out_channel=32, num_classes=5):
        super().__init__()

        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, out_channel, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm1d(out_channel),
            nn.ReLU(inplace=True),

            nn.Conv1d(out_channel, out_channel, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm1d(out_channel),
            nn.ReLU(inplace=True),

            nn.Conv1d(out_channel, out_channel * 2, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm1d(out_channel*2),
            nn.ReLU(inplace=True),

            nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
        )

        self.layer1 = self.make_layer(in_channels=64, out_channel=64, stride=1, block_size=3)
        self.layer2 = self.make_layer(in_channels=256, out_channel=128, stride=2, block_size=4)
        self.layer3 = self.make_layer(in_channels=512, out_channel=256, stride=2, block_size=23)
        self.layer4 = self.make_layer(in_channels=1024, out_channel=512, stride=2, block_size=3)

        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.linear = nn.Linear(512 * 4, num_classes)

    def make_layer(self, in_channels, out_channel, stride, block_size):
        layers = []
        layers.append(XresBlock(in_channels, out_channel, stride))
        for i in range(1, block_size):
            layers.append(XresBlock(out_channel*4, out_channel, 1))
        return nn.Sequential(*layers)


    def forward(self, x):
        out = self.stem(x)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.avgpool(out)
        out = torch.flatten(out, 1)
        out = self.linear(out)
        return out


@register("xresnet1d101")
def build_xresnet1d101(config: dict) -> xresnet1d101:
    """Factory registered under 'xresnet1d101' in MODEL_REGISTRY."""
    return xresnet1d101(
        in_channels=12,
        out_channel=32,
        num_classes=int(config.get("num_classes", 5)),
    )

if __name__ == "__main__":
    model = xresnet1d101()
    input = torch.randn(16, 12, 1000)
    output = model(input)

    # Expected: [16, 5]
    print(f"Output shape: {output.shape}")