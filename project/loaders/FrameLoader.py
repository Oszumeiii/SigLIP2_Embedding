from __future__ import annotations

import logging
import zipfile
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image
from tqdm import tqdm

from project.models.frame import FrameRecord

logger = logging.getLogger(__name__)


class FrameLoader:
    """Load frames from a directory or a zip archive."""

    def __init__(self, frame_step: int = 1) -> None:
        self.frame_step = frame_step
        self.supported_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    def load_from_directory(self, frame_dir: str | Path, video_id: str = "video") -> list[FrameRecord]:
        frame_dir = Path(frame_dir).expanduser().resolve()
        if not frame_dir.exists() or not frame_dir.is_dir():
            raise FileNotFoundError(f"Frame directory not found: {frame_dir}")

        image_paths = sorted(frame_dir.glob("*"))
        image_paths = [p for p in image_paths if p.is_file() and p.suffix.lower() in self.supported_exts]
        if not image_paths:
            raise ValueError(f"No images found in directory: {frame_dir}")

        records: list[FrameRecord] = []
        logger.info("Loading frames from directory: %s", frame_dir)
        for idx, image_path in enumerate(tqdm(image_paths, desc="Loading frames")):
            if idx % self.frame_step != 0:
                continue
            image = Image.open(image_path).convert("RGB")
            frame = np.array(image)
            record = FrameRecord(
                frame_id=f"{video_id}_{idx:06d}",
                video_id=video_id,
                frame_path=str(image_path),
                frame_name=image_path.name,
                timestamp=float(idx),
                fps=None,
                embedding_model="",
                embedding_dim=0,
                metadata={"source": "directory"},
            )
            record.metadata["np_array"] = frame
            records.append(record)

        return records

    def load_from_zip(self, zip_path: str | Path, video_id: str = "video") -> list[FrameRecord]:
        zip_path = Path(zip_path).expanduser().resolve()
        if not zip_path.exists() or not zip_path.is_file():
            raise FileNotFoundError(f"Zip archive not found: {zip_path}")

        records: list[FrameRecord] = []
        logger.info("Loading frames from zip: %s", zip_path)
        with zipfile.ZipFile(zip_path, "r") as archive:
            image_names = sorted(
                [name for name in archive.namelist() if Path(name).suffix.lower() in self.supported_exts]
            )
            if not image_names:
                raise ValueError(f"No images found in zip archive: {zip_path}")

            for idx, name in enumerate(tqdm(image_names, desc="Loading frames from zip")):
                if idx % self.frame_step != 0:
                    continue
                with archive.open(name) as handle:
                    image = Image.open(handle).convert("RGB")
                    frame = np.array(image)
                    record = FrameRecord(
                        frame_id=f"{video_id}_{idx:06d}",
                        video_id=video_id,
                        frame_path=str(zip_path),
                        frame_name=Path(name).name,
                        timestamp=float(idx),
                        fps=None,
                        embedding_model="",
                        embedding_dim=0,
                        metadata={"source": "zip", "archive": str(zip_path)},
                    )
                    record.metadata["np_array"] = frame
                    records.append(record)

        return records

    def load(self, source: str | Path, video_id: str = "video") -> list[FrameRecord]:
        source = Path(source).expanduser().resolve()
        if source.is_dir():
            return self.load_from_directory(source, video_id=video_id)
        if source.is_file() and source.suffix.lower() == ".zip":
            return self.load_from_zip(source, video_id=video_id)
        raise ValueError(f"Unsupported frame source: {source}")
