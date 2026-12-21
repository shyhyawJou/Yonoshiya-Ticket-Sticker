import cv2
import shutil
import subprocess
import re
import numpy as np
import threading
import queue
from collections.abc import Iterable
from loguru import logger



class Camera:
    def __init__(self, wh=(640, 480), crop_area=[], max_fake_frames=10, rotate180=False):
        """
        :param wh: Tuple (width, height)
        :param crop_area: Tuple (x1, y1, x2, y2) or None
        """
        assert isinstance(crop_area, Iterable), f'crop_area should be python List but get {crop_area}'

        self.width = wh[0]
        self.height = wh[1]
        self.crop_area = np.array(crop_area)
        self.crop_coords = None
        self.device_path = ""
        self.is_first_frame = True
        self.max_fake_frames = max_fake_frames
        self.n_fake_frame = 0
        self.rotate180 = rotate180
        
        # Threading & Queue
        self.frame_queue = queue.Queue(maxsize=1)
        self._is_running = False
        self._thread = None
        self.capture = None

        logger.info(f'set crop area: {self.crop_area}')

    def start(self):
        """開啟影片"""
        self._open()
        self._is_running = True
        self._thread = threading.Thread(target=self._update_loop, daemon=True)
        self._thread.start()
        logger.info("Camera background thread started.")

    def get_latest_frame(self):
        """外部呼叫此方法取得最新畫面"""
        try:
            origin, frame = self.frame_queue.get(timeout=0.1)
        except queue.Empty:
            return False, (None, None)
        return True, (origin, frame)

    def stop(self):
        """停止執行緒並釋放"""
        self._is_running = False
        if self._thread:
            self._thread.join(1.)

    def set_crop(self, x1, y1, x2, y2):
        old = self.crop_area
        self.crop_area = np.array([x1, y1, x2, y2])
        self.crop_coords = None  # reset
        logger.success(f'set crop area from {old} to {self.crop_area} !')

    @staticmethod
    def find_usb_camera():
        """找 USB 相機的裝置路徑（例如 /dev/video0）；找不到、或機器上沒有 v4l2-ctl 回 None，不丟例外。

        判斷方式：`v4l2-ctl --list-devices` 的裝置名稱同時含 'USB' 與 'Camera'，取它底下第一個 video 節點。
        """
        if shutil.which('v4l2-ctl') is None:
            logger.info('找不到 v4l2-ctl，略過 HJ USB 相機偵測（要用 HJ 相機的機器需安裝 v4l-utils）')
            return None
        try:
            result = subprocess.run(['v4l2-ctl', '--list-devices'], capture_output=True, text=True, timeout=5)
        except Exception as e:
            logger.warning(f'v4l2-ctl --list-devices 執行失敗: {e!r}')
            return None
        camera_ids = []
        is_usb_cam = False
        for s in result.stdout.split('\n'):
            if 'USB' in s and 'Camera' in s:
                is_usb_cam = True
            elif is_usb_cam and 'video' in s:
                res = re.findall(r'\d+', s)
                if res:
                    camera_ids.append(int(res[0]))
                else:
                    break
        if not camera_ids:
            return None
        return f'/dev/video{camera_ids[0]}'

    def _find_usb_camera(self):
        path = self.find_usb_camera()
        if path is None:
            raise ValueError('Cannot find any USB camera!')
        return path

    def _open(self):
        self.device_path = self._find_usb_camera()
        gst_str = (
            f'v4l2src device={self.device_path} ! '
            f'image/jpeg,width={self.width},height={self.height},framerate=30/1 ! '
            f'jpegdec ! videoconvert ! appsink drop=true max-buffers=1'
        )

        self.capture = cv2.VideoCapture(gst_str, cv2.CAP_GSTREAMER)
        if not self.capture.isOpened():
            raise ValueError(f"Failed to open camera: {self.device_path}")

        logger.info(f"Camera initialized: {self.device_path} at {self.width}x{self.height}")

    def _raw_read(self):
        """底層讀取硬體影像並進行裁切"""
        if self.capture is None:
            return False, (None, None)
        
        ret, origin = self.capture.read()
        if self.rotate180:
            origin = cv2.rotate(origin, cv2.ROTATE_180)
        if not ret:
            self.n_fake_frame += 1
            return False if self.n_fake_frame == self.max_fake_frames else None, (None, None)

        # 重置
        self.n_fake_frame = 0

        frame = origin
        if len(self.crop_area) > 0:
            if self.crop_coords is None:
                self.crop_coords = self._cal_crop_region(*origin.shape[:2])
            x1, y1, x2, y2 = self.crop_coords
            frame = origin[y1:y2, x1:x2].copy()

        if self.is_first_frame:
            logger.info(f'frame (h, w): {(frame.shape[:2])}')
            self.is_first_frame = False

        return True, (origin, frame)

    def _update_loop(self):
        """背景執行緒迴圈：確保 queue 永遠存有最新的一張圖"""
        while self._is_running:
            ret, (origin, frame) = self._raw_read()
            if ret:
                # 若 queue 已滿，移除舊幀放入新幀，確保處理延遲最低
                if self.frame_queue.full():
                    try:
                        self.frame_queue.get_nowait()
                    except queue.Empty:
                        pass
                self.frame_queue.put_nowait((origin, frame))
        
        # 釋放資源
        self._release()
    
    def _release(self):
        if self.capture:
            self.capture.release()
            logger.success(f"Camera {self.device_path} and camera thread are released.")
            self.capture = None

    def get_crop_region(self, origin_hw):
        """ 回傳裁切範圍 (原圖像素 x1, y1, x2, y2); 沒設定 crop_area 則回傳 None (代表沒裁切) """
        if len(self.crop_area) == 0:
            return None
        if self.crop_coords is not None:
            return tuple(int(v) for v in self.crop_coords)
        return tuple(int(v) for v in self._cal_crop_region(*origin_hw))

    def _cal_crop_region(self, img_h, img_w):
        crop_area = self.crop_area * [img_w, img_h, img_w, img_h]
        return crop_area.astype(int)