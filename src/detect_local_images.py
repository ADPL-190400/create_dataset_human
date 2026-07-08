from __future__ import annotations

import argparse
import logging
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2

from config import load_config
from dataset_writer import DatasetWriter
from head_detector import build_model, compute_upper_body_yolo_boxes, detect_heads

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


def iter_images(source_dir: Path, recursive: bool):
    pattern = "**/*" if recursive else "*"
    for p in sorted(source_dir.glob(pattern)):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            yield p


def move_to_processed(image_path: Path, source_dir: Path, processed_dir: Path) -> None:
    rel = image_path.relative_to(source_dir)
    dest = processed_dir / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(image_path), str(dest))


def main() -> None:
    parser = argparse.ArgumentParser(description="Detect head + tao label YOLO tu thu muc anh co san (khong phai RTSP)")
    parser.add_argument("--config", default="config.yaml", help="Duong dan file config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    local_cfg = cfg.get("local_images")
    if not local_cfg:
        raise SystemExit("Config thieu muc 'local_images'. Xem config.yaml de biet cau hinh mau.")

    source_dir = Path(local_cfg["source_dir"])
    processed_dir = Path(local_cfg.get("processed_dir", "raw_images_processed"))
    recursive = local_cfg.get("recursive", True)
    save_empty_detections = local_cfg.get("save_empty_detections", True)

    if not source_dir.exists():
        raise SystemExit(f"Khong tim thay thu muc nguon: {source_dir}")
    processed_dir.mkdir(parents=True, exist_ok=True)

    model = build_model(cfg["model"])
    writer = DatasetWriter(
        dataset_dir=cfg["output"]["dataset_dir"],
        classes=cfg["classes"],
        image_ext=cfg["output"].get("image_ext", ".jpg"),
        jpeg_quality=cfg["output"].get("jpeg_quality", 95),
    )

    image_paths = list(iter_images(source_dir, recursive))
    logger.info("Tim thay %d anh trong %s", len(image_paths), source_dir)

    n_saved = 0
    n_with_detection = 0
    n_unreadable = 0

    for image_path in image_paths:
        image = cv2.imread(str(image_path))
        if image is None:
            logger.warning("Khong doc duoc anh, bo qua (khong di chuyen): %s", image_path)
            n_unreadable += 1
            continue

        img_h, img_w = image.shape[:2]
        head_boxes = detect_heads(model, image, cfg["model"])

        if head_boxes:
            n_with_detection += 1
        elif not save_empty_detections:
            move_to_processed(image_path, source_dir, processed_dir)
            continue

        yolo_boxes = compute_upper_body_yolo_boxes(head_boxes, img_w, img_h, cfg["bbox_expansion"])
        source_tag = f"local_{image_path.stem}"
        writer.save_sample(image, yolo_boxes, source_tag)
        n_saved += 1

        move_to_processed(image_path, source_dir, processed_dir)

    logger.info(
        "Hoan tat: %d anh quet duoc | %d anh co detect head | %d anh da luu vao dataset | %d anh loi khong doc duoc",
        len(image_paths), n_with_detection, n_saved, n_unreadable,
    )


if __name__ == "__main__":
    main()
