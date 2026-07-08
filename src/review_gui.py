from __future__ import annotations

import argparse
import shutil
import sys
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

import cv2
import yaml
from PIL import Image, ImageTk

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bbox_utils import xyxy_to_yolo, yolo_to_xyxy  # noqa: E402

MAX_CANVAS_W = 1100
MAX_CANVAS_H = 760
HANDLE_RADIUS = 7
MIN_BOX_SIZE = 6  # pixel canvas, box nho hon se bi huy khi tao moi

PALETTE = [
    "#ff5555", "#50fa7b", "#8be9fd", "#ffb86c",
    "#bd93f9", "#f1fa8c", "#ff79c6", "#6272a4",
]


def load_classes(dataset_dir: Path) -> list[str]:
    data_yaml = dataset_dir / "data.yaml"
    if data_yaml.exists():
        with open(data_yaml, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        names = data.get("names")
        if isinstance(names, dict):
            return [names[i] for i in sorted(names)]
        if isinstance(names, list):
            return names
    return ["upper_body"]


class BBoxEditorApp(tk.Tk):
    def __init__(self, dataset_dir: Path):
        super().__init__()
        self.title("YOLO Dataset Reviewer")
        self.geometry(f"{MAX_CANVAS_W + 260}x{MAX_CANVAS_H + 80}")

        self.dataset_dir = dataset_dir
        self.images_dir = dataset_dir / "images"
        self.labels_dir = dataset_dir / "labels"
        self.discard_images_dir = dataset_dir / "discarded" / "images"
        self.discard_labels_dir = dataset_dir / "discarded" / "labels"
        self.discard_images_dir.mkdir(parents=True, exist_ok=True)
        self.discard_labels_dir.mkdir(parents=True, exist_ok=True)

        self.classes = load_classes(dataset_dir)
        self.image_paths = sorted(
            p for p in self.images_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")
        )
        if not self.image_paths:
            messagebox.showwarning("Trong", f"Khong tim thay anh nao trong {self.images_dir}")

        self.index = 0
        self.boxes: list[dict] = []  # {class_id, x1,y1,x2,y2} - toa do goc anh
        self.selected = -1
        self.drag_mode = None  # "move" | "resize" | "create"
        self.drag_corner = None  # "tl","tr","bl","br"
        self.drag_start = (0, 0)
        self.drag_box_orig = None
        self.scale = 1.0
        self.img_w = 0
        self.img_h = 0
        self.photo_image = None
        self.dirty = False

        self._build_ui()
        self.bind("<Left>", lambda e: self.go_prev())
        self.bind("<Right>", lambda e: self.go_next())
        self.bind("<Delete>", lambda e: self.delete_selected_box())
        self.bind("<BackSpace>", lambda e: self.delete_selected_box())
        self.bind("s", lambda e: self.save_current())
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        if self.image_paths:
            self.load_image(0)

    # ---------- UI ----------
    def _build_ui(self):
        main = ttk.Frame(self)
        main.pack(fill=tk.BOTH, expand=True)

        self.canvas = tk.Canvas(main, bg="#222222", width=MAX_CANVAS_W, height=MAX_CANVAS_H, cursor="tcross")
        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.canvas.bind("<ButtonPress-1>", self.on_mouse_down)
        self.canvas.bind("<B1-Motion>", self.on_mouse_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_mouse_up)

        side = ttk.Frame(main, width=250)
        side.pack(side=tk.RIGHT, fill=tk.Y)

        self.status_label = ttk.Label(side, text="", wraplength=230, justify=tk.LEFT)
        self.status_label.pack(pady=8, padx=8, anchor="w")

        ttk.Label(side, text="Class hien tai (khi tao box moi):").pack(padx=8, anchor="w")
        self.class_var = tk.StringVar(value=self.classes[0] if self.classes else "")
        self.class_combo = ttk.Combobox(side, textvariable=self.class_var, values=self.classes, state="readonly")
        self.class_combo.pack(padx=8, pady=4, fill=tk.X)
        self.class_combo.bind("<<ComboboxSelected>>", self.on_class_change)

        ttk.Separator(side).pack(fill=tk.X, pady=8)

        ttk.Button(side, text="<< Anh truoc (Left)", command=self.go_prev).pack(padx=8, pady=3, fill=tk.X)
        ttk.Button(side, text="Anh sau (Right) >>", command=self.go_next).pack(padx=8, pady=3, fill=tk.X)
        ttk.Button(side, text="Luu (S)", command=self.save_current).pack(padx=8, pady=3, fill=tk.X)
        ttk.Button(side, text="Xoa box da chon (Del)", command=self.delete_selected_box).pack(padx=8, pady=3, fill=tk.X)
        ttk.Separator(side).pack(fill=tk.X, pady=8)
        ttk.Button(side, text="Loai anh nay (-> discarded/)", command=self.discard_current).pack(padx=8, pady=3, fill=tk.X)

        ttk.Separator(side).pack(fill=tk.X, pady=8)
        help_text = (
            "Huong dan:\n"
            "- Keo tren vung trong de tao box moi\n"
            "- Keo giua box de di chuyen\n"
            "- Keo goc box de resize\n"
            "- Click box de chon, doi class o combobox\n"
            "- Del/Backspace: xoa box da chon\n"
            "- Left/Right: doi anh (tu dong luu)\n"
            "- S: luu label thu cong"
        )
        ttk.Label(side, text=help_text, wraplength=230, justify=tk.LEFT, foreground="#555555").pack(
            padx=8, pady=8, anchor="w"
        )

    # ---------- Data loading ----------
    def label_path_for(self, image_path: Path) -> Path:
        return self.labels_dir / f"{image_path.stem}.txt"

    def load_image(self, index: int):
        if not (0 <= index < len(self.image_paths)):
            return
        self.index = index
        image_path = self.image_paths[index]
        bgr = cv2.imread(str(image_path))
        if bgr is None:
            messagebox.showerror("Loi", f"Khong doc duoc anh: {image_path}")
            return
        self.img_h, self.img_w = bgr.shape[:2]

        scale = min(MAX_CANVAS_W / self.img_w, MAX_CANVAS_H / self.img_h)
        self.scale = scale
        disp_w, disp_h = int(self.img_w * scale), int(self.img_h * scale)

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb).resize((disp_w, disp_h), Image.BILINEAR)
        self.photo_image = ImageTk.PhotoImage(pil_img)

        self.canvas.config(width=disp_w, height=disp_h)

        self.boxes = self._load_boxes(image_path)
        self.selected = -1
        self.dirty = False
        self._redraw()
        self._update_status()

    def _load_boxes(self, image_path: Path) -> list[dict]:
        label_path = self.label_path_for(image_path)
        boxes = []
        if label_path.exists():
            with open(label_path, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) != 5:
                        continue
                    class_id = int(parts[0])
                    cx, cy, w, h = map(float, parts[1:])
                    x1, y1, x2, y2 = yolo_to_xyxy((cx, cy, w, h), self.img_w, self.img_h)
                    boxes.append({"class_id": class_id, "x1": x1, "y1": y1, "x2": x2, "y2": y2})
        return boxes

    # ---------- Drawing ----------
    def to_canvas(self, x, y):
        return x * self.scale, y * self.scale

    def to_image(self, x, y):
        return x / self.scale, y / self.scale

    def _class_color(self, class_id: int) -> str:
        return PALETTE[class_id % len(PALETTE)]

    def _redraw(self):
        self.canvas.delete("all")
        if self.photo_image is not None:
            self.canvas.create_image(0, 0, anchor=tk.NW, image=self.photo_image)

        for i, box in enumerate(self.boxes):
            x1, y1 = self.to_canvas(box["x1"], box["y1"])
            x2, y2 = self.to_canvas(box["x2"], box["y2"])
            color = self._class_color(box["class_id"])
            width = 3 if i == self.selected else 2
            self.canvas.create_rectangle(x1, y1, x2, y2, outline=color, width=width)
            class_name = self.classes[box["class_id"]] if box["class_id"] < len(self.classes) else str(box["class_id"])
            self.canvas.create_text(x1 + 3, y1 - 10, anchor=tk.NW, text=class_name, fill=color)
            if i == self.selected:
                for hx, hy in [(x1, y1), (x2, y1), (x1, y2), (x2, y2)]:
                    self.canvas.create_rectangle(
                        hx - HANDLE_RADIUS / 2, hy - HANDLE_RADIUS / 2,
                        hx + HANDLE_RADIUS / 2, hy + HANDLE_RADIUS / 2,
                        fill=color, outline="white",
                    )

    def _update_status(self):
        image_path = self.image_paths[self.index] if self.image_paths else None
        name = image_path.name if image_path else "-"
        text = f"Anh {self.index + 1}/{len(self.image_paths)}\n{name}\nSo box: {len(self.boxes)}"
        if self.dirty:
            text += "\n(chua luu)"
        self.status_label.config(text=text)

    # ---------- Mouse handling ----------
    def _hit_corner(self, cx, cy):
        for i, box in enumerate(self.boxes):
            x1, y1 = self.to_canvas(box["x1"], box["y1"])
            x2, y2 = self.to_canvas(box["x2"], box["y2"])
            corners = {"tl": (x1, y1), "tr": (x2, y1), "bl": (x1, y2), "br": (x2, y2)}
            for corner, (hx, hy) in corners.items():
                if abs(cx - hx) <= HANDLE_RADIUS and abs(cy - hy) <= HANDLE_RADIUS:
                    return i, corner
        return None, None

    def _hit_box(self, cx, cy):
        best_i, best_area = -1, None
        for i, box in enumerate(self.boxes):
            x1, y1 = self.to_canvas(box["x1"], box["y1"])
            x2, y2 = self.to_canvas(box["x2"], box["y2"])
            if x1 <= cx <= x2 and y1 <= cy <= y2:
                area = (x2 - x1) * (y2 - y1)
                if best_area is None or area < best_area:
                    best_area = area
                    best_i = i
        return best_i

    def on_mouse_down(self, event):
        cx, cy = event.x, event.y

        if self.selected != -1:
            i, corner = self._hit_corner(cx, cy)
            if i == self.selected and corner is not None:
                self.drag_mode = "resize"
                self.drag_corner = corner
                self.drag_box_orig = dict(self.boxes[i])
                self.drag_start = (cx, cy)
                return

        hit = self._hit_box(cx, cy)
        if hit != -1:
            self.selected = hit
            self.drag_mode = "move"
            self.drag_box_orig = dict(self.boxes[hit])
            self.drag_start = (cx, cy)
            self._redraw()
            return

        self.selected = -1
        self.drag_mode = "create"
        self.drag_start = (cx, cy)
        self.drag_box_orig = None
        self._redraw()

    def on_mouse_drag(self, event):
        cx = max(0, min(event.x, int(self.img_w * self.scale)))
        cy = max(0, min(event.y, int(self.img_h * self.scale)))

        if self.drag_mode == "move" and self.selected != -1:
            dx = (cx - self.drag_start[0]) / self.scale
            dy = (cy - self.drag_start[1]) / self.scale
            orig = self.drag_box_orig
            w = orig["x2"] - orig["x1"]
            h = orig["y2"] - orig["y1"]
            nx1 = min(max(orig["x1"] + dx, 0), self.img_w - w)
            ny1 = min(max(orig["y1"] + dy, 0), self.img_h - h)
            box = self.boxes[self.selected]
            box["x1"], box["y1"] = nx1, ny1
            box["x2"], box["y2"] = nx1 + w, ny1 + h
            self.dirty = True
            self._redraw()

        elif self.drag_mode == "resize" and self.selected != -1:
            ix, iy = self.to_image(cx, cy)
            box = self.boxes[self.selected]
            if self.drag_corner == "tl":
                box["x1"], box["y1"] = min(ix, box["x2"] - 1), min(iy, box["y2"] - 1)
            elif self.drag_corner == "tr":
                box["x2"], box["y1"] = max(ix, box["x1"] + 1), min(iy, box["y2"] - 1)
            elif self.drag_corner == "bl":
                box["x1"], box["y2"] = min(ix, box["x2"] - 1), max(iy, box["y1"] + 1)
            elif self.drag_corner == "br":
                box["x2"], box["y2"] = max(ix, box["x1"] + 1), max(iy, box["y1"] + 1)
            self.dirty = True
            self._redraw()

        elif self.drag_mode == "create":
            self._redraw()
            x0, y0 = self.drag_start
            self.canvas.create_rectangle(x0, y0, cx, cy, outline="#ffffff", dash=(4, 2), width=2)

    def on_mouse_up(self, event):
        cx = max(0, min(event.x, int(self.img_w * self.scale)))
        cy = max(0, min(event.y, int(self.img_h * self.scale)))

        if self.drag_mode == "create":
            x0, y0 = self.drag_start
            if abs(cx - x0) >= MIN_BOX_SIZE and abs(cy - y0) >= MIN_BOX_SIZE:
                ix1, iy1 = self.to_image(min(x0, cx), min(y0, cy))
                ix2, iy2 = self.to_image(max(x0, cx), max(y0, cy))
                class_id = self.classes.index(self.class_var.get()) if self.class_var.get() in self.classes else 0
                self.boxes.append({"class_id": class_id, "x1": ix1, "y1": iy1, "x2": ix2, "y2": iy2})
                self.selected = len(self.boxes) - 1
                self.dirty = True

        self.drag_mode = None
        self.drag_corner = None
        self.drag_box_orig = None
        self._redraw()
        self._update_status()

    def on_class_change(self, event=None):
        if self.selected != -1 and self.class_var.get() in self.classes:
            self.boxes[self.selected]["class_id"] = self.classes.index(self.class_var.get())
            self.dirty = True
            self._redraw()

    # ---------- Actions ----------
    def delete_selected_box(self):
        if self.selected != -1:
            del self.boxes[self.selected]
            self.selected = -1
            self.dirty = True
            self._redraw()
            self._update_status()

    def save_current(self):
        if not self.image_paths:
            return
        image_path = self.image_paths[self.index]
        label_path = self.label_path_for(image_path)
        lines = []
        for box in self.boxes:
            cx, cy, w, h = xyxy_to_yolo((box["x1"], box["y1"], box["x2"], box["y2"]), self.img_w, self.img_h)
            lines.append(f"{box['class_id']} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
        with open(label_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + ("\n" if lines else ""))
        self.dirty = False
        self._update_status()

    def discard_current(self):
        if not self.image_paths:
            return
        image_path = self.image_paths[self.index]
        label_path = self.label_path_for(image_path)

        shutil.move(str(image_path), str(self.discard_images_dir / image_path.name))
        if label_path.exists():
            shutil.move(str(label_path), str(self.discard_labels_dir / label_path.name))

        del self.image_paths[self.index]
        if self.index >= len(self.image_paths):
            self.index = len(self.image_paths) - 1
        if self.image_paths:
            self.load_image(self.index)
        else:
            self.canvas.delete("all")
            self.boxes = []
            self._update_status()

    def go_next(self):
        self.save_current()
        if self.index + 1 < len(self.image_paths):
            self.load_image(self.index + 1)

    def go_prev(self):
        self.save_current()
        if self.index - 1 >= 0:
            self.load_image(self.index - 1)

    def _on_close(self):
        self.save_current()
        self.destroy()


def main():
    parser = argparse.ArgumentParser(description="Xem va sua label YOLO truoc khi train")
    parser.add_argument("--dataset_dir", default="dataset", help="Thu muc dataset (chua images/ va labels/)")
    args = parser.parse_args()

    dataset_dir = Path(args.dataset_dir)
    if not (dataset_dir / "images").exists():
        raise SystemExit(f"Khong tim thay {dataset_dir / 'images'}. Hay chay capture truoc hoac kiem tra --dataset_dir")

    app = BBoxEditorApp(dataset_dir)
    app.mainloop()


if __name__ == "__main__":
    main()
