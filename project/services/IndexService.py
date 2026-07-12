from __future__ import annotations

import logging
from typing import Any

import numpy as np

from project.database.MilvusManager import MilvusManager
from project.detection.ObjectDetector import ObjectDetector
from project.embedding.SigLIPEngine import SigLIPEngine
from project.models.detection import ObjectDetection
from project.models.frame import FrameRecord

logger = logging.getLogger(__name__)


class IndexService:
    """Coordinate loading, embedding, detection, and Milvus indexing."""

    def __init__(
        self,
        siglip_engine: SigLIPEngine,
        object_detector: ObjectDetector,
        milvus_manager: MilvusManager,
        batch_size: int = 16,
        object_detection_batch_size: int = 8,
    ) -> None:
        self.siglip_engine = siglip_engine
        self.object_detector = object_detector
        self.milvus_manager = milvus_manager
        self.batch_size = batch_size
        self.object_detection_batch_size = object_detection_batch_size

    def index_frames(self, frame_records: list[FrameRecord]) -> tuple[int, int]:
        if not frame_records:
            raise ValueError("No frame records provided")

        logger.info("Building embeddings for %d frames", len(frame_records))
        frame_arrays: list[np.ndarray] = []
        for frame in frame_records:
            array = frame.metadata.get("np_array")
            if array is None:
                raise ValueError("Each frame record must include a numpy array in metadata['np_array']")
            frame_arrays.append(np.array(array))
        valid_frames = frame_arrays

        embeddings, _meta = self.siglip_engine.embed_frames(valid_frames, batch_size=self.batch_size)

        for record, embedding in zip(frame_records, embeddings, strict=False):
            record.embedding = embedding.astype(np.float32)
            record.embedding_model = self.siglip_engine.model_name
            record.embedding_dim = int(embedding.shape[0])

        logger.info("Detecting objects for %d frames", len(frame_records))
        detections_per_frame = self.object_detector.detect(valid_frames, batch_size=self.object_detection_batch_size)

        frame_collection = self.milvus_manager.ensure_frame_collection(dim=embeddings.shape[1])
        object_collection = self.milvus_manager.ensure_object_collection()

        for frame_record, embedding in zip(frame_records, embeddings, strict=False):
            frame_record.embedding = embedding.astype(np.float32)

        self.milvus_manager.insert_frames(frame_collection, frame_records)

        object_rows: list[ObjectDetection] = []
        for frame_record, frame_detections in zip(frame_records, detections_per_frame, strict=False):
            for det in frame_detections:
                object_rows.append(
                    ObjectDetection(
                        frame_id=frame_record.frame_id,
                        label=det["label"],
                        color=det["color"],
                        bbox=det["bbox"],
                        confidence=det["confidence"],
                        center=det["center"],
                    )
                )

        self.milvus_manager.insert_objects(object_collection, object_rows)
        return len(frame_records), len(object_rows)
