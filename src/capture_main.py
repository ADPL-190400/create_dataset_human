from __future__ import annotations

import argparse
import logging
import signal
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from camera_reader import CameraReader
from config import load_config
from dataset_writer import DatasetWriter
from head_detector import build_model, compute_upper_body_yolo_boxes, detect_heads

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def process_frame(frame, camera_name, model, model_cfg, expansion_cfg, writer, save_only_if_detection) -> None:
    img_h, img_w = frame.shape[:2]
    head_boxes = detect_heads(model, frame, model_cfg)

    if not head_boxes and save_only_if_detection:
        return

    yolo_boxes = compute_upper_body_yolo_boxes(head_boxes, img_w, img_h, expansion_cfg)
    writer.save_sample(frame, yolo_boxes, camera_name)


def main() -> None:
    parser = argparse.ArgumentParser(description="Tao dataset YOLO (upper-body) tu camera IP")
    parser.add_argument("--config", default="config.yaml", help="Duong dan file config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)

    model = build_model(cfg["model"])
    writer = DatasetWriter(
        dataset_dir=cfg["output"]["dataset_dir"],
        classes=cfg["classes"],
        image_ext=cfg["output"].get("image_ext", ".jpg"),
        jpeg_quality=cfg["output"].get("jpeg_quality", 95),
    )

    readers: dict[str, CameraReader] = {}
    for cam in cfg["cameras"]:
        reader = CameraReader(
            name=cam["name"],
            url=cam["url"],
            reconnect_delay_sec=cfg["capture"].get("reconnect_delay_sec", 5),
        ).start()
        readers[cam["name"]] = reader

    stop_flag = {"stop": False}

    def handle_sigint(signum, frame):
        logger.info("Nhan tin hieu dung, dang thoat...")
        stop_flag["stop"] = True

    signal.signal(signal.SIGINT, handle_sigint)

    interval_sec = cfg["capture"].get("interval_sec", 5)
    last_run = {name: 0.0 for name in readers}

    logger.info("Bat dau capture voi %d camera, interval=%ss", len(readers), interval_sec)

    try:
        while not stop_flag["stop"]:
            now = time.time()
            for name, reader in readers.items():
                if now - last_run[name] < interval_sec:
                    continue
                last_run[name] = now
                frame = reader.get_frame()
                if frame is None:
                    logger.debug("[%s] Chua co frame, bo qua", name)
                    continue
                try:
                    process_frame(
                        frame,
                        name,
                        model,
                        cfg["model"],
                        cfg["bbox_expansion"],
                        writer,
                        cfg["output"].get("save_only_if_detection", True),
                    )
                except Exception:
                    logger.exception("[%s] Loi khi xu ly frame", name)
            time.sleep(0.5)
    finally:
        for reader in readers.values():
            reader.stop()
        logger.info("Da dung tat ca camera")


if __name__ == "__main__":
    main()
