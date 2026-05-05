"""
LSTM classifier with temporal attention pooling for PTB-XL ECG classification.
"""
from __future__ import annotations

import torch
from torch import nn

from src.models.registry import register


class ECGClassifierLSTMAttention(nn.Module):
    def __init__(self, config: dict):
        super().__init__()
        cfg = self._resolve_model_config(config)
        num_classes = self._infer_num_classes(cfg, config)

        input_size = int(cfg.get("input_size", 12))
        hidden_size = int(cfg.get("hidden_size", 128))
        num_layers = int(cfg.get("num_layers", 2))
        dropout = float(cfg.get("dropout", 0.2))
        bidirectional = bool(cfg.get("bidirectional", True))
        classifier_hidden_dim = int(cfg.get("classifier_hidden_dim", hidden_size))
        lstm_dropout = dropout if num_layers > 1 else 0.0
        output_size = hidden_size * (2 if bidirectional else 1)
        attention_dim = int(cfg.get("attention_dim", output_size))

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=lstm_dropout,
            bidirectional=bidirectional,
        )
        self.attention = nn.Sequential(
            nn.Linear(output_size, attention_dim),
            nn.Tanh(),
            nn.Linear(attention_dim, 1),
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(output_size),
            nn.Linear(output_size, classifier_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(classifier_hidden_dim, num_classes),
        )

    @staticmethod
    def _resolve_model_config(config: dict) -> dict:
        if isinstance(config.get("model"), dict):
            return config["model"]
        if isinstance(config.get("lstm_attention"), dict):
            return config["lstm_attention"]
        return config

    @staticmethod
    def _infer_num_classes(model_cfg: dict, full_config: dict) -> int:
        feature_cfg = full_config.get("features", {})
        default_num_classes = len(feature_cfg.get("superclasses", [])) or 5
        return int(model_cfg.get("num_classes", default_num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"Expected input shape (batch, channels, time), got {tuple(x.shape)}")

        x = x.transpose(1, 2)
        outputs, _ = self.lstm(x)
        weights = torch.softmax(self.attention(outputs).squeeze(-1), dim=1)
        features = torch.sum(outputs * weights.unsqueeze(-1), dim=1)

        return self.classifier(features)


@register("lstm_attention")
def build_lstm_attention(config: dict) -> nn.Module:
    return ECGClassifierLSTMAttention(config)
