from __future__ import annotations

import logging
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch import nn
from tqdm import tqdm
from transformers import AutoModel, AutoProcessor

logger = logging.getLogger(__name__)


class SigLIPEngine:
    """Generate normalized image embeddings with SigLIP2."""

    def __init__(self, model_name: str, device: str | torch.device | None = None) -> None:
        self.model_name = model_name
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        logger.info("Loading SigLIP2 model: %s", model_name)
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device).eval()

    def _extract_features(self, outputs: Any) -> torch.Tensor:
        if isinstance(outputs, torch.Tensor):
            return outputs

        if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
            return outputs.pooler_output

        if isinstance(outputs, dict):
            for key in ("pooler_output", "last_hidden_state"):
                value = outputs.get(key)
                if value is not None:
                    return value

        if hasattr(outputs, "last_hidden_state") and outputs.last_hidden_state is not None:
            features = outputs.last_hidden_state
            if features.ndim == 3:
                return features[:, 0, :]
            return features

        raise TypeError(f"Unsupported model output type: {type(outputs)!r}")

    def _prepare_inputs(self, images: list[Image.Image] | list[np.ndarray], batch_size: int = 16) -> list[np.ndarray]:
        embeddings: list[np.ndarray] = []
        for start in range(0, len(images), batch_size):
            batch = images[start:start + batch_size]
            pil_images = [Image.fromarray(img) if isinstance(img, np.ndarray) else img for img in batch]
            inputs = self.processor(images=pil_images, return_tensors="pt", padding=True)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.no_grad():
                features = self._extract_features(self.model.get_image_features(**inputs))
                features = nn.functional.normalize(features, dim=-1)
            embeddings.append(features.cpu().numpy())
        return embeddings

    def embed_images(self, images: list[Image.Image] | list[np.ndarray], batch_size: int = 16) -> np.ndarray:
        if not images:
            raise ValueError("No images provided for embedding")

        logger.info("Building embeddings for %d images", len(images))
        chunk_embeddings = []
        for start in range(0, len(images), batch_size):
            batch = images[start:start + batch_size]
            pil_images = [Image.fromarray(img) if isinstance(img, np.ndarray) else img for img in batch]
            inputs = self.processor(images=pil_images, return_tensors="pt", padding=True)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.no_grad():
                features = self._extract_features(self.model.get_image_features(**inputs))
                features = nn.functional.normalize(features, dim=-1)
            chunk_embeddings.append(features.cpu().numpy())

        return np.vstack(chunk_embeddings).astype(np.float32)

    def embed_frames(self, frames: list[np.ndarray], batch_size: int = 16) -> tuple[np.ndarray, list[dict[str, Any]]]:
        pil_images = [Image.fromarray(frame).convert("RGB") for frame in frames]
        embeddings = self.embed_images(pil_images, batch_size=batch_size)
        return embeddings, [{"model": self.model_name, "dim": int(embeddings.shape[1])} for _ in range(len(frames))]
