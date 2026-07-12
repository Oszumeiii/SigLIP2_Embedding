from __future__ import annotations

import logging
from typing import Any

import numpy as np
from pymilvus import Collection, CollectionSchema, DataType, FieldSchema, connections, utility

logger = logging.getLogger(__name__)


class MilvusManager:
    """Manage frame embeddings and object metadata in Milvus."""

    def __init__(self, uri: str, frame_collection: str, object_collection: str) -> None:
        self.uri = uri
        self.frame_collection_name = frame_collection
        self.object_collection_name = object_collection
        self._connect()

    def _connect(self) -> None:
        logger.info("Connecting to Milvus at %s", self.uri)
        connections.connect(alias="default", uri=self.uri)

    def ensure_frame_collection(self, dim: int) -> Collection:
        if utility.has_collection(self.frame_collection_name):
            logger.info("Frame collection already exists: %s", self.frame_collection_name)
            return Collection(name=self.frame_collection_name, using="default")

        fields = [
            FieldSchema(name="frame_id", dtype=DataType.VARCHAR, max_length=100, is_primary=True),
            FieldSchema(name="video_id", dtype=DataType.VARCHAR, max_length=100),
            FieldSchema(name="frame_path", dtype=DataType.VARCHAR, max_length=500),
            FieldSchema(name="frame_name", dtype=DataType.VARCHAR, max_length=200),
            FieldSchema(name="timestamp", dtype=DataType.FLOAT),
            FieldSchema(name="fps", dtype=DataType.FLOAT),
            FieldSchema(name="embedding_model", dtype=DataType.VARCHAR, max_length=200),
            FieldSchema(name="embedding_dim", dtype=DataType.INT64),
            FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=dim),
        ]
        schema = CollectionSchema(fields=fields, description="Frame embeddings")
        collection = Collection(name=self.frame_collection_name, schema=schema, using="default")
        index_params = {
            "metric_type": "COSINE",
            "index_type": "IVF_FLAT",
            "params": {"nlist": 128},
        }
        collection.create_index(field_name="embedding", index_params=index_params)
        collection.load()
        return collection

    def ensure_object_collection(self) -> Collection:
        if utility.has_collection(self.object_collection_name):
            logger.info("Object collection already exists: %s", self.object_collection_name)
            return Collection(name=self.object_collection_name, using="default")

        fields = [
            FieldSchema(name="object_id", dtype=DataType.INT64, is_primary=True, auto_id=True),
            FieldSchema(name="frame_id", dtype=DataType.VARCHAR, max_length=100),
            FieldSchema(name="label", dtype=DataType.VARCHAR, max_length=200),
            FieldSchema(name="color", dtype=DataType.VARCHAR, max_length=100),
            FieldSchema(name="bbox", dtype=DataType.JSON),
            FieldSchema(name="confidence", dtype=DataType.FLOAT),
            FieldSchema(name="center", dtype=DataType.JSON),
        ]
        schema = CollectionSchema(fields=fields, description="Object metadata")
        collection = Collection(name=self.object_collection_name, schema=schema, using="default")
        collection.load()
        return collection

    def insert_frames(self, collection: Collection, frame_records: list[Any]) -> None:
        if not frame_records:
            return
        logger.info("Inserting %d frame embeddings into Milvus", len(frame_records))
        data = [
            [record.frame_id for record in frame_records],
            [record.video_id for record in frame_records],
            [record.frame_path for record in frame_records],
            [record.frame_name for record in frame_records],
            [record.timestamp for record in frame_records],
            [record.fps if record.fps is not None else 0.0 for record in frame_records],
            [record.embedding_model for record in frame_records],
            [record.embedding_dim for record in frame_records],
            [record.embedding.astype(np.float32).tolist() for record in frame_records],
        ]
        collection.insert(data)
        collection.flush()

    def insert_objects(self, collection: Collection, objects: list[Any]) -> None:
        if not objects:
            return
        logger.info("Inserting %d object metadata rows into Milvus", len(objects))
        data = [
            [obj.frame_id for obj in objects],
            [obj.label for obj in objects],
            [obj.color for obj in objects],
            [obj.bbox for obj in objects],
            [obj.confidence for obj in objects],
            [obj.center for obj in objects],
        ]
        collection.insert(data)
        collection.flush()

    def search_similar_frames(self, embedding: np.ndarray, limit: int = 10) -> list[dict[str, Any]]:
        collection = Collection(name=self.frame_collection_name, using="default")
        collection.load()
        search_params = {"metric_type": "COSINE", "params": {"nprobe": 16}}
        results = collection.search(
            data=[embedding.astype(np.float32).tolist()],
            anns_field="embedding",
            param=search_params,
            limit=limit,
            output_fields=["frame_id", "video_id", "frame_path", "frame_name", "timestamp"],
        )
        hits: list[dict[str, Any]] = []
        for hit in results[0]:
            hits.append({
                "frame_id": hit.entity.get("frame_id"),
                "video_id": hit.entity.get("video_id"),
                "frame_path": hit.entity.get("frame_path"),
                "frame_name": hit.entity.get("frame_name"),
                "timestamp": hit.entity.get("timestamp"),
                "score": hit.score,
            })
        return hits
