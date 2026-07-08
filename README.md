# GET_DATASET_ — Tao dataset YOLO (upper-body) tu camera IP

Chuong trinh: ket noi nhieu camera RTSP -> dinh ky lay frame -> chay model
YOLO detect head -> mo rong bbox head thanh bbox upper-body -> luu anh +
label chuan YOLO -> GUI don gian de xem lai/sua label truoc khi train.

## Cai dat

```bash
pip install -r requirements.txt
```

Yeu cau Python 3.9+ (khuyen nghi 3.10+).

## Cau truc thu muc

```
config.yaml           # cau hinh camera, model, ty le mo rong bbox
models/                # dat file model head .pt vao day
raw_images/             # (tuy chon) bo anh co san can gan nhan, xem muc 3
raw_images_processed/   # anh trong raw_images/ da xu ly xong duoc chuyen vao day
dataset/
  images/               # anh da chup/import, phat hien co head (hoac luu tay)
  labels/               # label YOLO tuong ung (class cx cy w h)
  discarded/             # anh/label bi loai qua GUI review (khong xoa vinh vien)
  data.yaml              # file cau hinh dataset chuan ultralytics, tu sinh
src/
  config.py             # doc/validate config.yaml
  camera_reader.py       # doc frame RTSP lien tuc trong thread rieng
  bbox_utils.py           # cong thuc mo rong head-box -> upper-body-box
  head_detector.py         # load model + detect head + tinh upper-body-box (dung chung)
  dataset_writer.py       # luu anh + label YOLO
  capture_main.py         # entrypoint 1: chay capture RTSP + detect + save
  detect_local_images.py   # entrypoint 2: quet thu muc anh co san + detect + save
  review_gui.py            # GUI Tkinter xem/sua/them label
```

## 1. Cau hinh

Sua `config.yaml`:

- `model.path`: duong dan file `.pt` model detect head cua ban (Ultralytics YOLOv8/v11).
- `model.head_class_id`: class id cua "head" trong model (thuong la 0 neu model chi co 1 class).
- `cameras`: danh sach camera, moi camera co `name` va `url` (RTSP).
- `capture.interval_sec`: bao nhieu giay lay 1 frame / camera.
- `bbox_expansion.width_scale` / `height_scale`: ty le mo rong tu head-box
  sang upper-body-box (mac dinh width x3, height x4.5 tinh tu dinh dau).
  Chinh lai neu thay bbox upper-body qua to/nho so voi thuc te.

## 2. Chay capture + tao dataset

```bash
python src/capture_main.py --config config.yaml
```

Chuong trinh chay lien tuc, tu dong ket noi lai neu mat ket noi camera.
Nhan `Ctrl+C` de dung. Anh + label duoc luu vao `dataset/images` va
`dataset/labels`, dat ten theo `{camera_name}_{timestamp}`.

Neu `output.save_only_if_detection: true` (mac dinh), frame khong phat
hien duoc head nao se khong duoc luu.

## 3. Import them anh co san (khong phai RTSP)

Ngoai luong RTSP, ban co the bo sung anh tu nguon khac (anh chup tay, anh
tai ve, v.v.) de tang du lieu:

1. Copy anh (`.jpg/.jpeg/.png/.bmp`) vao thu muc `raw_images/` (co the tao
   thu muc con neu muon, `local_images.recursive: true` se quet ca ben trong).
2. Chay:

   ```bash
   python src/detect_local_images.py --config config.yaml
   ```

3. Script se detect head + mo rong bbox + luu vao `dataset/images` va
   `dataset/labels` giong het luong RTSP (dung chung `head_detector.py`).
   Anh sau khi xu ly duoc **chuyen** (khong con nam trong `raw_images/`)
   sang `raw_images_processed/` de biet anh nao da xong, chay lai script
   nhieu lan se khong xu ly trung anh cu.
4. Voi `local_images.save_empty_detections: true` (mac dinh), ca anh
   **khong phat hien duoc head nao** cung duoc luu vao dataset voi label
   rong — muc dich la de ban mo `review_gui.py` va tu ve bbox bang tay
   (keo-tha, xem muc 4) cho nhung truong hop model bo sot.

## 4. Xem lai va sua label

```bash
python src/review_gui.py --dataset_dir dataset
```

- Left / Right: chuyen anh truoc/sau (tu dong luu label anh hien tai)
- Keo tren vung trong: tao bbox moi (theo class dang chon o combobox)
- Keo giua bbox: di chuyen bbox
- Keo goc bbox: resize bbox
- Click vao bbox: chon (highlight), doi class qua combobox
- Delete / Backspace: xoa bbox dang chon
- Nut "Loai anh nay": chuyen anh + label sang `dataset/discarded/`
  (khong xoa vinh vien, co the phuc hoi thu cong)
- `S`: luu thu cong (ngoai ra tu dong luu khi chuyen anh hoac dong cua so)

## 5. Train

`dataset/data.yaml` da duoc sinh san theo dinh dang Ultralytics (dung
chung `images/` cho train/val — ban nen tu chia train/val truoc khi train
mo hinh chinh thuc). Vi du train nhanh:

```bash
yolo detect train data=dataset/data.yaml model=yolov8n.pt epochs=50
```
