from __future__ import annotations

LABEL_NAMES: tuple[str, ...] = ("NORM", "MI", "STTC", "CD", "HYP")
LABEL_COLUMNS: tuple[str, ...] = tuple(f"label_{label}" for label in LABEL_NAMES)
