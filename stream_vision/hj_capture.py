"""HJ USB 相機（V4L2 / GStreamer）的 capture 轉接層。

讓 manager/camera_controller.py 可以把 HJ 相機當成跟 HikCamera 一樣的 capture 物件用：
isOpened() / read() / release()，以及海康專屬的參數介面（HJ 相機不支援，一律不做事，不丟例外）。

偵測方式：Camera.find_usb_camera() 找得到 USB 相機就當作 HJ，找不到就當作海康（見 CameraController._open）。
"""
from __future__ import annotations

from typing import Optional

from loguru import logger

from stream_vision.HJ_camera import Camera

# 取像解析度，照 ztest_hj_cam.py 的範例
HJ_FRAME_WH = (2592, 1944)


def find_hj_device() -> Optional[str]:
    """找得到 HJ（USB）相機回傳裝置路徑，找不到回 None；不丟例外。"""
    try:
        return Camera.find_usb_camera()
    except Exception as e:
        logger.warning(f"[HJ] 偵測 USB 相機失敗，當作沒有 HJ 相機: {e!r}")
        return None


class HJCapture:
    """包 Camera（背景執行緒 + queue），對外是 HikCamera 風格的 capture 介面。"""

    is_hj = True   # CameraController 開機 log 用來分辨相機種類

    def __init__(self, wh=HJ_FRAME_WH):
        self._cam = Camera(wh)
        self._cam.start()                    # 開不起來會丟 ValueError，跟 HikCamera 一樣往外丟
        self.device_path = self._cam.device_path
        self.frame_wh = tuple(wh)

    # ---- CameraController 會用到的 capture 介面 ----
    def isOpened(self) -> bool:
        return bool(self._cam._is_running and self._cam.capture is not None)

    def read(self):
        """回傳 (ok, 整張原始影像)；queue 裡暫時沒有新畫面就回 (False, None)。"""
        ok, (origin, _frame) = self._cam.get_latest_frame()
        if not ok or origin is None:
            return False, None
        return True, origin

    def release(self) -> None:
        self._cam.stop()

    # ---- 海康專屬介面：HJ 相機沒有這些參數，不做事（只記一筆警告），避免 MQTT 指令讓程式出錯 ----
    def set_camera_parameters(self, params=None, display=True):
        logger.warning("[HJ] HJ 相機不支援設定相機參數，略過")

    def reset_camera_parameters(self):
        logger.warning("[HJ] HJ 相機不支援重設相機參數，略過")

    def _save_camera_config(self):
        pass

    def export_camera_features(self, xml_path):
        return False, "HJ 相機不支援匯出相機參數"
