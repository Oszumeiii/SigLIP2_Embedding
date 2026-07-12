from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class AppConfig:
    project_root: Path = Path(__file__).resolve().parent.parent
    data_dir: Path = project_root / "data"
    logs_dir: Path = project_root / "logs"
    milvus_uri: str = "./milvus.db"
    milvus_collection_frames: str = "frame_embeddings"
    milvus_collection_objects: str = "object_metadata"
    siglip_model_name: str = "google/siglip2-base-patch16-224"
    object_model_name: str = "microsoft/conditional-detr-resnet-50"
    batch_size: int = 16
    object_detection_batch_size: int = 8
    frame_step: int = 1
    object_threshold: float = 0.5
    embedding_dim: int = 768
    log_level: int = logging.INFO


def configure_logging(level: int | None = None) -> None:
    log_level = level if level is not None else AppConfig().log_level
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
