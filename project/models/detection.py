from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class ObjectDetection:
    frame_id: str
    label: str
    color: str
    bbox: dict[str, float]
    confidence: float
    center: dict[str, float]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_id": self.frame_id,
            "label": self.label,
            "color": self.color,
            "bbox": self.bbox,
            "confidence": self.confidence,
            "center": self.center,
            "metadata": self.metadata,
        }
