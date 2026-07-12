from __future__ import annotations

import logging
from typing import Any

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoModelForObjectDetection

logger = logging.getLogger(__name__)


class ObjectDetector:
    """Run Co-DETR object detection on a batch of frames."""

    def __init__(self, model_name: str, device: str | torch.device | None = None, threshold: float = 0.5) -> None:
        self.model_name = model_name
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.threshold = threshold
        logger.info("Loading Co-DETR model: %s", model_name)
        self.processor = AutoImageProcessor.from_pretrained(model_name)
        self.model = AutoModelForObjectDetection.from_pretrained(model_name).to(self.device).eval()

    def _nearest_color_name(self, rgb_values: tuple[int, int, int]) -> str:
        r, g, b = [int(v) for v in rgb_values]
        color_map = {
            "black": (0, 0, 0),
            "white": (255, 255, 255),
            "red": (255, 0, 0),
            "green": (0, 128, 0),
            "blue": (0, 0, 255),
            "yellow": (255, 255, 0),
            "orange": (255, 165, 0),
            "purple": (128, 0, 128),
            "pink": (255, 192, 203),
            "brown": (165, 42, 42),
            "gray": (128, 128, 128),
            "cyan": (0, 255, 255),
        }
        best_name = "unknown"
        best_distance = float("inf")
        for name, color in color_map.items():
            distance = np.linalg.norm(np.array(color) - np.array([r, g, b]))
            if distance < best_distance:
                best_distance = distance
                best_name = name
        return best_name

    def _detect_object_color(self, frame: np.ndarray, box: dict[str, float]) -> str:
        h, w = frame.shape[:2]
        xmin = max(0, min(w - 1, int(box["xmin"])))
        ymin = max(0, min(h - 1, int(box["ymin"])))
        xmax = max(0, min(w, int(box["xmax"])))
        ymax = max(0, min(h, int(box["ymax"])))
        if xmax <= xmin or ymax <= ymin:
            return "unknown"
        patch = frame[ymin:ymax, xmin:xmax]
        if patch.size == 0:
            return "unknown"
        mean_rgb = np.mean(patch, axis=(0, 1)).astype(int)
        return self._nearest_color_name(tuple(mean_rgb))

    def _parse_detections(self, results: Any, frame: np.ndarray) -> list[dict[str, Any]]:
        if isinstance(results, dict):
            scores = results.get("scores")
            labels = results.get("labels")
            boxes = results.get("boxes")
            if scores is None or labels is None or boxes is None:
                return []

            if torch.is_tensor(scores):
                scores = scores.detach().cpu().tolist()
            if torch.is_tensor(labels):
                labels = labels.detach().cpu().tolist()
            if torch.is_tensor(boxes):
                boxes = boxes.detach().cpu().tolist()

            detections: list[dict[str, Any]] = []
            for score, label_id, box in zip(scores, labels, boxes):
                score_value = float(score)
                if score_value < self.threshold:
                    continue
                label_id = int(label_id)
                label_name = self.model.config.id2label.get(label_id, str(label_id))
                box_dict = {
                    "xmin": float(box[0]),
                    "ymin": float(box[1]),
                    "xmax": float(box[2]),
                    "ymax": float(box[3]),
                }
                detections.append(
                    {
                        "label": label_name,
                        "confidence": score_value,
                        "bbox": box_dict,
                        "color": self._detect_object_color(frame, box_dict),
                        "center": {
                            "x": float((box_dict["xmin"] + box_dict["xmax"]) / 2.0),
                            "y": float((box_dict["ymin"] + box_dict["ymax"]) / 2.0),
                        },
                    }
                )
            return detections

        if isinstance(results, (list, tuple)):
            detections: list[dict[str, Any]] = []
            for result in results:
                if not isinstance(result, dict):
                    continue
                label_id = result.get("label")
                score = result.get("score")
                box = result.get("box")
                if label_id is None or score is None or box is None:
                    continue
                label_id = int(label_id)
                label_name = self.model.config.id2label.get(label_id, str(label_id))
                box_dict = {
                    "xmin": float(box["xmin"]),
                    "ymin": float(box["ymin"]),
                    "xmax": float(box["xmax"]),
                    "ymax": float(box["ymax"]),
                }
                detections.append(
                    {
                        "label": label_name,
                        "confidence": float(score),
                        "bbox": box_dict,
                        "color": self._detect_object_color(frame, box_dict),
                        "center": {
                            "x": float((box_dict["xmin"] + box_dict["xmax"]) / 2.0),
                            "y": float((box_dict["ymin"] + box_dict["ymax"]) / 2.0),
                        },
                    }
                )
            return detections

        return []

    def detect(self, frames: list[np.ndarray], batch_size: int = 8) -> list[list[dict[str, Any]]]:
        all_results: list[list[dict[str, Any]]] = []
        logger.info("Detecting objects for %d frames", len(frames))
        for start in range(0, len(frames), batch_size):
            batch = frames[start:start + batch_size]
            batch_results: list[dict[str, Any]] = []
            for frame in batch:
                image = Image.fromarray(frame).convert("RGB")
                inputs = self.processor(images=image, return_tensors="pt")
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                with torch.no_grad():
                    outputs = self.model(**inputs)
                target_sizes = torch.tensor([image.size[::-1]], device=self.device)
                results = self.processor.post_process_object_detection(
                    outputs,
                    threshold=self.threshold,
                    target_sizes=target_sizes,
                )[0]

                detections = self._parse_detections(results, frame)
                batch_results.append(detections)

            all_results.extend(batch_results)

        return all_results
