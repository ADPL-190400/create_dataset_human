from __future__ import annotations

from typing import Tuple

Box = Tuple[float, float, float, float]  # (x1, y1, x2, y2) toa do pixel


def expand_head_to_upper_body(
    head_box: Box,
    img_w: int,
    img_h: int,
    width_scale: float,
    height_scale: float,
    clip_to_frame: bool = True,
) -> Box:
    """Mo rong head bbox thanh upper-body bbox.

    Gia dinh: chieu rong nguoi (vai) ~ width_scale lan chieu rong dau,
    va nua than tren (dau + than tren toi that lung) ~ height_scale lan
    chieu cao dau. Box moi giu nguyen tam ngang cua head box va neo tu
    dinh dau (top) mo rong xuong duoi.
    """
    x1, y1, x2, y2 = head_box
    head_w = x2 - x1
    head_h = y2 - y1
    cx = (x1 + x2) / 2.0

    new_w = head_w * width_scale
    new_h = head_h * height_scale

    nx1 = cx - new_w / 2.0
    nx2 = cx + new_w / 2.0
    ny1 = y1
    ny2 = y1 + new_h

    if clip_to_frame:
        nx1 = max(0.0, nx1)
        ny1 = max(0.0, ny1)
        nx2 = min(float(img_w), nx2)
        ny2 = min(float(img_h), ny2)

    return (nx1, ny1, nx2, ny2)


def xyxy_to_yolo(box: Box, img_w: int, img_h: int) -> tuple[float, float, float, float]:
    """Chuyen (x1,y1,x2,y2) pixel sang (cx,cy,w,h) chuan hoa YOLO."""
    x1, y1, x2, y2 = box
    w = x2 - x1
    h = y2 - y1
    cx = x1 + w / 2.0
    cy = y1 + h / 2.0
    return (cx / img_w, cy / img_h, w / img_w, h / img_h)


def yolo_to_xyxy(line: tuple[float, float, float, float], img_w: int, img_h: int) -> Box:
    """Chuyen (cx,cy,w,h) chuan hoa YOLO sang (x1,y1,x2,y2) pixel."""
    cx, cy, w, h = line
    x1 = (cx - w / 2.0) * img_w
    y1 = (cy - h / 2.0) * img_h
    x2 = (cx + w / 2.0) * img_w
    y2 = (cy + h / 2.0) * img_h
    return (x1, y1, x2, y2)
