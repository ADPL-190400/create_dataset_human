from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path

import cv2
import yaml

logger = logging.getLogger(__name__)


class DatasetWriter:
    def __init__(self, dataset_dir: str | Path, classes: list[str], image_ext: str = ".jpg", jpeg_quality: int = 95):
        self.dataset_dir = Path(dataset_dir)
        self.images_dir = self.dataset_dir / "images"
        self.labels_dir = self.dataset_dir / "labels"
        self.classes = classes
        self.image_ext = image_ext
        self.jpeg_quality = jpeg_quality

        self.images_dir.mkdir(parents=True, exist_ok=True)
        self.labels_dir.mkdir(parents=True, exist_ok=True)
        self._write_data_yaml()

    def _write_data_yaml(self) -> None:
        data_yaml_path = self.dataset_dir / "data.yaml"
        content = {
            "path": str(self.dataset_dir.resolve()),
            "train": "images",
            "val": "images",
            "names": {i: name for i, name in enumerate(self.classes)},
        }
        with open(data_yaml_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(content, f, allow_unicode=True, sort_keys=False)

    def save_sample(self, image, yolo_boxes: list[tuple[int, float, float, float, float]], camera_name: str) -> tuple[Path, Path]:
        """Luu 1 anh + 1 file label YOLO tuong ung.

        yolo_boxes: list cac tuple (class_id, cx, cy, w, h) da chuan hoa [0,1]
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        stem = f"{camera_name}_{timestamp}"

        image_path = self.images_dir / f"{stem}{self.image_ext}"
        label_path = self.labels_dir / f"{stem}.txt"

        params = [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality] if self.image_ext.lower() in (".jpg", ".jpeg") else []
        cv2.imwrite(str(image_path), image, params)

        with open(label_path, "w", encoding="utf-8") as f:
            for class_id, cx, cy, w, h in yolo_boxes:
                f.write(f"{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")

        logger.info("Da luu %s (%d box)", stem, len(yolo_boxes))
        return image_path, label_path
