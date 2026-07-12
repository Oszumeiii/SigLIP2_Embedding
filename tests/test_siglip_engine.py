import unittest

import numpy as np
import torch
from PIL import Image
from transformers.modeling_outputs import BaseModelOutputWithPooling

from project.detection.ObjectDetector import ObjectDetector
from project.embedding.SigLIPEngine import SigLIPEngine


class DummyProcessor:
    def __call__(self, images, return_tensors, padding):
        return {"pixel_values": torch.ones(len(images), 3, 4, 4)}


class DummyModel:
    def to(self, device):
        return self

    def eval(self):
        return self

    def get_image_features(self, **kwargs):
        return BaseModelOutputWithPooling(
            pooler_output=torch.randn(1, 8),
            last_hidden_state=torch.randn(1, 1, 8),
        )


class DummyObjectProcessor:
    def __call__(self, images, return_tensors):
        return {"pixel_values": torch.ones(1, 3, 4, 4)}

    def post_process_object_detection(self, outputs, threshold, target_sizes):
        return [
            {
                "scores": torch.tensor([0.95]),
                "labels": torch.tensor([2]),
                "boxes": torch.tensor([[0.0, 0.0, 1.0, 1.0]]),
            }
        ]


class DummyObjectModel:
    def __init__(self):
        self.config = type("Config", (), {"id2label": {2: "car"}})()

    def to(self, device):
        return self

    def eval(self):
        return self

    def __call__(self, **kwargs):
        return {"logits": torch.zeros(1, 1, 1)}


class SigLIPEngineTest(unittest.TestCase):
    def test_embed_images_extracts_pooler_output(self):
        engine = SigLIPEngine.__new__(SigLIPEngine)
        engine.device = torch.device("cpu")
        engine.model_name = "dummy/model"
        engine.processor = DummyProcessor()
        engine.model = DummyModel()

        embeddings = engine.embed_images([Image.new("RGB", (32, 32), "red")], batch_size=1)

        self.assertEqual(embeddings.shape, (1, 8))

    def test_object_detector_parses_dict_output(self):
        detector = ObjectDetector.__new__(ObjectDetector)
        detector.device = torch.device("cpu")
        detector.threshold = 0.5
        detector.processor = DummyObjectProcessor()
        detector.model = DummyObjectModel()

        frame = np.zeros((32, 32, 3), dtype=np.uint8)
        detections = detector.detect([frame], batch_size=1)[0]

        self.assertEqual(len(detections), 1)
        self.assertEqual(detections[0]["label"], "car")
        self.assertGreaterEqual(detections[0]["confidence"], 0.9)


if __name__ == "__main__":
    unittest.main()
