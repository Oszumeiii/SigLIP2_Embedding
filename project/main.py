from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from project.config import AppConfig, configure_logging
from project.database.MilvusManager import MilvusManager
from project.detection.ObjectDetector import ObjectDetector
from project.embedding.SigLIPEngine import SigLIPEngine
from project.loaders.FrameLoader import FrameLoader
from project.models.frame import FrameRecord
from project.services.IndexService import IndexService
from project.services.SearchService import SearchService

logger = logging.getLogger(__name__)


def build_pipeline(config: AppConfig) -> tuple[FrameLoader, SigLIPEngine, ObjectDetector, MilvusManager, IndexService, SearchService]:
    frame_loader = FrameLoader(frame_step=config.frame_step)
    siglip_engine = SigLIPEngine(model_name=config.siglip_model_name)
    object_detector = ObjectDetector(model_name=config.object_model_name, threshold=config.object_threshold)
    milvus_manager = MilvusManager(
        uri=config.milvus_uri,
        frame_collection=config.milvus_collection_frames,
        object_collection=config.milvus_collection_objects,
    )
    index_service = IndexService(
        siglip_engine=siglip_engine,
        object_detector=object_detector,
        milvus_manager=milvus_manager,
        batch_size=config.batch_size,
        object_detection_batch_size=config.object_detection_batch_size,
    )
    search_service = SearchService(siglip_engine=siglip_engine, milvus_manager=milvus_manager)
    return frame_loader, siglip_engine, object_detector, milvus_manager, index_service, search_service


def run_indexing(source: str | Path, video_id: str = "video") -> None:
    config = AppConfig()
    configure_logging(config.log_level)
    frame_loader, _, _, _, index_service, _ = build_pipeline(config)
    frames = frame_loader.load(source, video_id=video_id)
    loaded_frames: list[FrameRecord] = []
    for record in frames:
        if record.metadata.get("np_array") is not None:
            loaded_frames.append(record)

    index_service.index_frames(loaded_frames)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Production-ready video event retrieval pipeline")
    parser.add_argument("--source", required=True, help="Path to a frame directory or zip archive")
    parser.add_argument("--video-id", default="video", help="Identifier for the video")
    args = parser.parse_args()
    run_indexing(args.source, video_id=args.video_id)


if __name__ == "__main__":
    main()
