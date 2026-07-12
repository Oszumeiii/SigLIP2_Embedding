from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(slots=True)
class FrameRecord:
    frame_id: str
    video_id: str
    frame_path: str
    frame_name: str
    timestamp: float
    fps: float | None = None
    embedding_model: str = ""
    embedding_dim: int = 0
    embedding: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def frame_path_obj(self) -> Path:
        return Path(self.frame_path)

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_id": self.frame_id,
            "video_id": self.video_id,
            "frame_path": self.frame_path,
            "frame_name": self.frame_name,
            "timestamp": self.timestamp,
            "fps": self.fps,
            "embedding_model": self.embedding_model,
            "embedding_dim": self.embedding_dim,
            "metadata": self.metadata,
        }
