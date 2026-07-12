from __future__ import annotations

import logging
from typing import Any

import numpy as np

from project.database.MilvusManager import MilvusManager
from project.embedding.SigLIPEngine import SigLIPEngine

logger = logging.getLogger(__name__)


class SearchService:
    """Semantic search over frame embeddings."""

    def __init__(self, siglip_engine: SigLIPEngine, milvus_manager: MilvusManager) -> None:
        self.siglip_engine = siglip_engine
        self.milvus_manager = milvus_manager

    def search_by_image(self, image: np.ndarray, limit: int = 10) -> list[dict[str, Any]]:
        embedding = self.siglip_engine.embed_images([image], batch_size=1)[0]
        return self.milvus_manager.search_similar_frames(embedding, limit=limit)

    def search_by_text(self, text: str, limit: int = 10) -> list[dict[str, Any]]:
        raise NotImplementedError("Text-to-image search is not implemented yet")
