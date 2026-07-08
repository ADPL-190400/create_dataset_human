from __future__ import annotations

from pathlib import Path

import yaml


def load_config(path: str | Path) -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Khong tim thay file config: {path}")
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    _validate(cfg)
    return cfg


def _validate(cfg: dict) -> None:
    required_top = ["model", "cameras", "capture", "output", "bbox_expansion", "classes"]
    for key in required_top:
        if key not in cfg:
            raise ValueError(f"Config thieu muc bat buoc: '{key}'")
    if not cfg["cameras"]:
        raise ValueError("Config phai co it nhat 1 camera trong muc 'cameras'")
    for cam in cfg["cameras"]:
        if "name" not in cam or "url" not in cam:
            raise ValueError(f"Camera khai bao thieu 'name' hoac 'url': {cam}")
