from __future__ import annotations

import threading
import logging

import cv2

logger = logging.getLogger(__name__)


class CameraReader:
    """Doc frame lien tuc tu 1 camera RTSP trong background thread.

    Doc lien tuc (khong cho) de flush buffer cua RTSP stream, tranh tinh
    trang frame lay ra bi tre (lag) so voi thoi diem thuc te. Vong lap
    ben ngoai chi can goi get_frame() de lay frame moi nhat.
    """

    def __init__(self, name: str, url: str, reconnect_delay_sec: float = 5.0):
        self.name = name
        self.url = url
        self.reconnect_delay_sec = reconnect_delay_sec

        self._cap: cv2.VideoCapture | None = None
        self._frame = None
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run, name=f"cam-{name}", daemon=True)
        self._fail_count = 0

    def start(self) -> "CameraReader":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop_event.set()
        self._thread.join(timeout=5)
        if self._cap is not None:
            self._cap.release()

    def get_frame(self):
        with self._lock:
            return None if self._frame is None else self._frame.copy()

    def _open(self) -> bool:
        cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        if not cap.isOpened():
            cap.release()
            return False
        self._cap = cap
        return True

    def _run(self) -> None:
        while not self._stop_event.is_set():
            if self._cap is None or not self._cap.isOpened():
                logger.info("[%s] Dang ket noi toi %s", self.name, self.url)
                if not self._open():
                    logger.warning(
                        "[%s] Ket noi that bai, thu lai sau %.0fs",
                        self.name,
                        self.reconnect_delay_sec,
                    )
                    self._stop_event.wait(self.reconnect_delay_sec)
                    continue
                logger.info("[%s] Ket noi thanh cong", self.name)
                self._fail_count = 0

            ok, frame = self._cap.read()
            if not ok or frame is None:
                self._fail_count += 1
                if self._fail_count % 20 == 0:
                    logger.warning("[%s] Doc frame that bai %d lan lien tiep", self.name, self._fail_count)
                self._cap.release()
                self._cap = None
                self._stop_event.wait(self.reconnect_delay_sec)
                continue

            self._fail_count = 0
            with self._lock:
                self._frame = frame
