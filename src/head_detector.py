from __future__ import annotations

from bbox_utils import expand_head_to_upper_body, xyxy_to_yolo


def build_model(model_cfg: dict):
    from ultralytics import YOLO

    return YOLO(model_cfg["path"])


def detect_heads(model, frame, model_cfg: dict) -> list[tuple[float, float, float, float]]:
    results = model.predict(
        frame,
        conf=model_cfg.get("conf_threshold", 0.4),
        device=model_cfg.get("device", "cpu"),
        verbose=False,
    )
    head_class_id = model_cfg.get("head_class_id", 0)
    boxes = []
    if not results or results[0].boxes is None:
        return boxes
    r = results[0]
    for xyxy, cls_id in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist()):
        if int(cls_id) == head_class_id:
            boxes.append(tuple(xyxy))
    return boxes


def compute_upper_body_yolo_boxes(
    head_boxes: list[tuple[float, float, float, float]],
    img_w: int,
    img_h: int,
    expansion_cfg: dict,
) -> list[tuple[int, float, float, float, float]]:
    """Mo rong tung head-box thanh upper-body-box va tra ve o dinh dang YOLO.

    Dataset hien chi co 1 class ("upper_body"), nen class_id luon la 0.
    """
    yolo_boxes = []
    for head_box in head_boxes:
        upper_box = expand_head_to_upper_body(
            head_box,
            img_w,
            img_h,
            width_scale=expansion_cfg["width_scale"],
            height_scale=expansion_cfg["height_scale"],
            clip_to_frame=expansion_cfg.get("clip_to_frame", True),
        )
        cx, cy, w, h = xyxy_to_yolo(upper_box, img_w, img_h)
        yolo_boxes.append((0, cx, cy, w, h))
    return yolo_boxes
