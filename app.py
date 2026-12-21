from __future__ import annotations

import fcntl
import os
import sys
import signal
import time
import threading
import traceback
from pathlib import Path
import numpy as np

import cv2
from loguru import logger

from utils.clip_video import Clip, PeriodicClipRecorder
from utils.frame_writer import AsyncFrameWriter, full_screen_tag
from utils.frame_labeler import AsyncFrameLabelWriter
from utils.ocr_rec_writer import AsyncRecCropWriter
from utils import clock_guard, dla_guard
from utils.disk_guard import DiskGuard
from utils.perf_stats import LOOP_PROFILER, ocr_done_line

from stream_vision.streamer import Mjpeg_Streamer
from depth import ORBBEC_CAMERA

from manager.camera_controller import CameraController
from manager.task_context import TaskContext
from manager.overlay_renderer import OverlayRenderer
from utils.canvas import Canvas
from manager.command_dispatcher import CommandDispatcher
from manager.cloud_uploader import CloudUploader
from manager.status_screen import (StatusScreen, read_stream_settings, draw_center_warning,
                                   CLOCK_WARNING_TEXT, RED as STATUS_RED, NOTICE_ACCENT)
from logic.auto_roi_calibrator import AutoRoiCalibrator
from config import PresetRoiCfg

PROJECT_DIR = Path(__file__).resolve().parent

# 所有落地資料的共同基準路徑：影片、全螢幕/裁切圖、CSV 與 log 都掛在
# <RECORD_ROOT>/<YYYYMMDD>/<類別>/ 底下，同一筆訂單的素材才會待在一起。
RECORD_ROOT = Path("/mnt/reserved/record/stream")

# log 在日期資料夾底下的子目錄名。刻意跟 csv_logs 一樣用獨立子目錄，
# 因為 rclone 夜間搬檔要能用 --exclude "<這個名字>/**" 把「今天還開著的檔」
# 排除掉（見 install_crontab.sh 的說明）。
LOG_SUBDIR = "stream_log"


class StreamManager:
    """
    協調者：組裝 CameraController / TaskContext / OverlayRenderer /
    CommandDispatcher，並負責跑主迴圈 (stream_frames)。

    不再自己實作相機 thread、指令分派、畫面繪製的細節 —— 那些邏輯
    都下沉到 manager/ 底下對應的類別裡，這裡只保留「串起整條流水線」
    的協調邏輯。
    """

    def __init__(self, task: str, ver: str, streamer: Mjpeg_Streamer | None = None,
                 clock_warning: bool = False):
        """streamer：main() 開機時已經建好、等待期間推狀態畫面的那個（見 manager/status_screen.py）。
        沒給就自己建。clock_warning：時間未校正時畫面中央要不要畫連網提醒（config.yaml status_screen.clock_warning）。"""
        self.base_dir = Path(__file__).resolve().parent
        self.clock_warning = bool(clock_warning)

        self.data_lock = threading.RLock()

        # --- Flag vars ---
        self.show_box: bool = True
        self.show_fps: bool = True
        self.camera_alone: bool = True
        self._running: bool = False

        # --- 主迴圈共享狀態 ---
        self.ocr_data = None
        self.tmp_frame = None
        self.tmp_frame_ts = 0.0      # tmp_frame 從相機拿到的時間（time.time()），訂單照片組的時間差用
        self.tmp_detections = []     # 跟 tmp_frame 同一輪的 mmrotate 偵測結果，full_screen 的標註檔要用

        # --- 錄影 ---
        self.save_dir = RECORD_ROOT
        self.video_record_size = (1280, 960)
        self.event_record_max_seconds = 600 # 600 秒如果 event 都沒觸發 stop 就主動觸發（載入設定後會依 order_guard 調整）
        self._event_record_start_time = None
        self.event_recorder = Clip(
            root_dir=str(self.save_dir),      # 跟 fullscreen/ocr 同一層基準路徑
            enable=True,
            tag="event",
            category="event",
            crf=23,
            bitrate=4,
            fps=15,
            frame_size=None,
            preroll_frames=20,
            postroll_frames=20,
        )

        self.continuous_recorder = PeriodicClipRecorder(
            clip=Clip(
                root_dir=str(self.save_dir),  # 同一個 root_dir
                enable=True,
                tag="continuous",
                category="continuous",
                crf=23,
                bitrate=4,
                fps=15,
                frame_size=None,
                preroll_frames=0,
                postroll_frames=0,
            ),
            # 時段由 config.yaml 的 continuous_record.periods 決定（每小時切一支檔案），
            # config 載入後才設定，見下面 load_continuous_record_periods；開不開看 continuous_record.enabled
            periods=[],
        )

        # 人工錄影
        self.manual_recorder = Clip(
            root_dir=str(self.save_dir),
            enable=True,
            tag="record",
            category="record",
            crf=23,
            bitrate=4,
            fps=15,
            frame_size=None,
            preroll_frames=0,
            postroll_frames=0,
        )

        # --- 殘留錄影掃描 ---
        # 沒成功轉成影片的 JPEG 資料夾（被 kill、斷電、encode 被跳過）以前會一直
        # 卡在當日資料夾裡等人工清。這裡開機先掃一次，之後每隔一段時間在背景補掃。
        self.orphan_scan_interval = 1800    # 30 分鐘
        self._last_orphan_scan = None    # time.monotonic() 的值；None = 還沒掃過
        self._orphan_scan_thread = None

        # --- 存圖 ---
        self.frame_writer = AsyncFrameWriter(max_queue_size=30)

        # --- 任務相關物件 (cfg/mmr/logic/ocr/bus) ---
        self.task = TaskContext(self.base_dir)
        self.task.load_task(
            task,
            on_recording_start=self.start_event_recording,
            on_recording_stop=self.stop_event_recording,
            get_video_filename=self.get_event_video_filename,
            save_frame=self._save_full_screen,      # 醬料包判定時存全幀（見 TrayStateMachine.resolve_known_class_items）
            # 每筆訂單的照片組（config 的 order_photo，見 manager/order_photo.py）
            save_photo=self._save_full_screen,
            frame_time=lambda: self.tmp_frame_ts,
        )
        self.task.bus.on_command(self._handle_cmd)

        # 連續錄影開關：啟動時讀 config.yaml 的 continuous_record.enabled（沒寫 = 關閉）。
        # 執行中由 MQTT cmd/continuous_record 切換（CommandDispatcher 只改這個旗標並寫回
        # config.yaml，真正的停錄由主迴圈自己做，避免跟 feed() 在不同執行緒互搶）
        from config import describe_hour_periods, load_continuous_record_enabled, load_continuous_record_periods
        self.continuous_enabled = load_continuous_record_enabled(self.task.cfg)
        continuous_periods = load_continuous_record_periods(self.task.cfg)
        self.continuous_recorder.set_periods(continuous_periods)
        logger.info(f"[continuous_recorder] 連續錄影{'開啟' if self.continuous_enabled else '關閉'}，"
                    f"時段 {describe_hour_periods(continuous_periods)}（config.yaml continuous_record）")

        # --- 全幀的 mmrotate 標籤檔（X-AnyLabeling JSON）：存 full_screen 的當下，在圖旁邊輸出同檔名的 .json ---
        # 見 utils/frame_labeler.py
        self.frame_labeler = AsyncFrameLabelWriter(self.task.cfg.frame_label)

        # --- 每筆訂單的 rec 小圖：rec 實際讀的每個框 + 最終辨識結果畫在小圖上，存到 <日期>/ocr_rec/<訂單>/ ---
        # 見 utils/ocr_rec_writer.py。關閉時 OCR 引擎也不把小圖帶回主迴圈
        self.ocr_rec_writer = AsyncRecCropWriter(self.task.cfg.ocr_rec_save, PROJECT_DIR)
        if getattr(self.task, "ocr", None) is not None:
            self.task.ocr.keep_rec_crops = self.ocr_rec_writer.enabled

        # 錄影 watchdog 只是保險：訂單本身有 order_guard.timeout_sec 超時收尾
        # （寫 CSV + 重置 + 停錄影），這裡刻意多留 30 秒，正常情況一定是訂單先收。
        # 以前只有這一道、而且只停影片不收訂單，超時後的訂單全部進不了 CSV。
        order_timeout = float(self.task.cfg.order_guard.timeout_sec or 0)
        if order_timeout > 0:
            self.event_record_max_seconds = order_timeout + 30

        # --- 相機 ---
        self.camera = self._build_camera_controller()
        self.depth_cam = ORBBEC_CAMERA(self.task.cfg.runtime.depth_cam.cfg)

        # --- preset_roi 自動校正（開機一次性，見 logic/auto_roi_calibrator.py）---
        self.roi_calibrators = self._build_roi_calibrators()

        # --- 畫面繪製 ---
        self.overlay = OverlayRenderer(self.task)

        # --- 設定模式偵測回報（events/detection_snapshot）---
        # App 開相機設定面板時送 cmd/mode_setting setting，主迴圈就每 det_report_interval 秒
        # 把最新一幀的偵測結果送給 App；detect 或 app/online 0 停止。沒有逾時。
        # 只有 CommandDispatcher（MQTT 執行緒）會改、主迴圈只讀，單一屬性賦值不需要鎖。
        self.det_report_enabled = False
        self.det_report_interval = 0.5      # 秒
        self.det_report_next_at = 0.0       # time.monotonic()；開機時可能還沒校時，不用牆上時間
        self._det_report_err_at = None      # 上次記錯誤 log 的 monotonic 時間（限流）

        # --- 指令分派 ---
        self.commands = CommandDispatcher(self)
        # App crash / 斷線時 broker 代發 app/online 0，偵測回報跟著停（重連時 MqttBus 自動重新訂閱）
        self.task.bus.subscribe("app/online", self.commands.on_app_online)

        # --- 串流 ---
        self.stream_mode = "detect"
        self.stream_size = self.task.cfg.runtime.stream.stream_size
        if streamer is not None:
            # 開機時就建好的那個接著用（等校時 / 載模型期間它在推狀態畫面）
            self.streamer = streamer
            if streamer.port != self.task.cfg.runtime.stream.port:
                logger.warning(f"[狀態畫面] 開機串流用 port {streamer.port}，"
                               f"跟 config 的 {self.task.cfg.runtime.stream.port} 不同，沿用 {streamer.port}")
        else:
            self.streamer = Mjpeg_Streamer(
                route='/meal',
                port=self.task.cfg.runtime.stream.port,
                size=self.stream_size,
                quality=40
            )
            self.streamer.start()

        # 開機先補一次上次沒收尾乾淨的錄影（丟到背景做，不擋啟動）
        self._schedule_orphan_scan(time.monotonic())

        # --- 雲端上傳（config 的 cloud_upload；不阻塞，失敗只停用上傳）---
        self.cloud_uploader = CloudUploader(
            self.task.cfg.cloud_upload, self.task.cfg.csv_log, self.base_dir
        )
        self.cloud_uploader.start()

        # --- 磁碟用量監控：/mnt/reserved 滿了 log/影片/CSV 會一起寫不進去，快滿先警告 ---
        self.disk_guard = DiskGuard(mount_path=RECORD_ROOT.parents[1], record_root=RECORD_ROOT)
        self.disk_guard.start()

        logger.info(f"StreamManager v{ver} 初始化成功!")

    def _build_camera_controller(self) -> CameraController:
        """
        建立要用的 CameraController。

        獨立成一個方法是為了讓子類別（例如離線測試用的
        OfflineStreamManager）可以覆寫成回傳不同的 CameraController
        子類別（例如換掉取像來源），不用整個重寫 __init__。
        """
        return CameraController(
            cfg=self.task.cfg,
            bus=self.task.bus,
            camera_alone=self.camera_alone,
            video_record_size=self.video_record_size,
        )
    
    def _build_roi_calibrators(self) -> dict:
        """
        為設定檔裡每一個 preset_roi 區域各準備一個自動校正器。

        該 ROI 的 source == "auto" 時開機就 arm，一次性跑完就停；
        source == "manual" 時仍然建立物件（只是不啟動），這樣現場想臨時
        自動對一次，發 cmd/preset_roi {"action": "auto", "name": "..."}
        就能觸發，不用改設定檔重開。

        每個 ROI 各自一份、各自盯自己設定的類別（auto.class_name），
        所以以後 packing_roi 想用別的標記物自動對位，不用動這裡的程式。
        """
        preset_roi = getattr(self.task.cfg, "preset_roi", None)
        if preset_roi is None:
            return {}

        calibrators = {}
        for roi_name in PresetRoiCfg.ROI_FIELDS:
            roi = getattr(preset_roi, roi_name, None)
            if roi is None:
                continue

            calibrators[roi_name] = AutoRoiCalibrator(
                frame_width=self.task.cfg.runtime.camera.width,
                frame_height=self.task.cfg.runtime.camera.height,
                class_name=roi.auto.class_name,
                roi_name=roi_name,
                padding_ratio=roi.auto.padding_ratio,
                confirm_frames=roi.auto.confirm_frames,
                stable_iou=roi.auto.stable_iou,
                timeout_frames=roi.auto.timeout_frames,
            )
            if roi.source == "auto":
                calibrators[roi_name].arm()
            else:
                logger.info(f"[AUTO ROI] {roi_name}.source = manual，沿用設定檔既有的座標")

        return calibrators

    def apply_preset_roi(self, name: str, points, color=None, persist: bool = True,
                         source: str = "mqtt") -> bool:
        """
        套用一組 preset_roi 座標（App 的 cmd/preset_roi 或自動校正都走這裡）。

        實際邏輯在 TaskContext（它才擁有 cfg 與 logic），這裡只負責上
        data_lock —— 呼叫端可能是 MQTT callback thread，而 logic 正被主迴圈用著。
        """
        with self.data_lock:
            roi = self.task.apply_preset_roi(
                name=name, points=points, color=color, persist=persist, source=source
            )
        return roi is not None

    def _feed_roi_calibrators(self, detections) -> None:
        """把這一幀的偵測結果餵給還在跑的校正器；定案後直接套用並寫回設定檔。"""
        for roi_name, calibrator in self.roi_calibrators.items():
            if not calibrator.is_active:
                continue

            try:
                points = calibrator.feed(detections)
            except Exception:
                logger.error(
                    f"[AUTO ROI] {roi_name} 校正失敗，停止自動校正:\n{traceback.format_exc()}"
                )
                calibrator.cancel()
                continue

            if points is None:
                continue

            roi = getattr(self.task.cfg.preset_roi, roi_name, None)
            self.apply_preset_roi(
                name=roi_name,
                points=points,
                persist=roi.auto.persist if roi is not None else True,
                source=f"auto:{calibrator.class_name}",
            )

    def arm_roi_calibration(self, name: str = "ticket_roi", reason: str = "") -> None:
        calibrator = self.roi_calibrators.get(name)
        if calibrator is None:
            logger.error(
                f"[AUTO ROI] 設定檔的 preset_roi 底下沒有 '{name}'，無法自動校正"
                f"（現有的: {sorted(self.roi_calibrators)}）"
            )
            return
        logger.info(f"[AUTO ROI] 收到 {name} 重新校正要求 ({reason})")
        calibrator.arm()

    def cancel_roi_calibration(self, name: str = "ticket_roi", reason: str = "") -> None:
        calibrator = self.roi_calibrators.get(name)
        if calibrator is not None and calibrator.is_active:
            calibrator.cancel(reason=reason)

    def start_manual_recording(self, reason: str = "user") -> None:
        with self.data_lock:
            if self.manual_recorder.is_running:
                logger.warning("[RECORD] 已經在錄影中，忽略 start")
                return
            self.manual_recorder.start()

        start_ts = time.time()
        logger.info(f"[manual_recorder] 開始錄影 ({reason})")
        # path 這時候還不確定 (實際檔名要等第一幀寫入時才會定案，
        # 見 Clip._run)，所以只帶 start_time，App 端用 start_time 算
        # elapsed 就好，不依賴 path。
        self.task.bus.publish_record_status(recording=True, start_time=start_ts, reason=reason)

    def stop_manual_recording(self, reason: str = "user") -> None:
        with self.data_lock:
            if not self.manual_recorder.is_running:
                logger.warning("[RECORD] 目前沒有在錄影，忽略 stop")
                return
            self.manual_recorder.stop(save_video=True)
            video_path = self.manual_recorder.video_path  # stop 之後這個一定已經確定了

        logger.info(f"[manual_recorder] 結束錄影 ({reason})")
        self.task.bus.publish_record_status(
            recording=False,
            path=str(video_path) if video_path else None,
            reason=reason,
        )

    def start_event_recording(self, reason: str = "") -> None:
        with self.data_lock:
            # 一定要用 start() 的回傳值：錄影被拒絕(上一支還在 encode)時它會回
            # None，而 get_current_session_id() 會給出上一段的 session，CSV 就會
            # 指到上一單的影片。
            session_id = self.event_recorder.start()
        logger.info(f"[event_recorder] 開始錄影 ({reason}), session={session_id}")
        return session_id
    
    def stop_event_recording(self, save_video: bool = True, reason: str = "") -> None:
        with self.data_lock:
            self.event_recorder.request_stop(save_video=save_video)
        logger.info(f"[event_recorder] 請求結束錄影 ({reason}), save_video={save_video}")
    
    def get_event_video_filename(self, session_id: str) -> str:
        with self.data_lock:
            return self.event_recorder.get_video_filename_for_session(session_id)

    def _handle_cmd(self, cmd: str, payload: dict) -> None:
        self.commands.handle(cmd, payload)

    def _save_frame(self, frame, folder_name: str, tag: str = "", ts: float | None = None) -> str | None:
        """回傳預定的檔名；寫檔佇列滿了被丟棄、或出錯時回傳 None。ts = 取像時間（不給 = 現在），檔名用"""
        try:
            return self.frame_writer.save(frame.copy(), self.save_dir, folder_name, tag=tag, ts=ts)

        except Exception as e:
            logger.error(f"儲存影像失敗 (Folder: {folder_name}): {e}")
            return None

    def _frame_detections(self, detections=None) -> list:
        """這一幀（或 detections 指定那一幀）的 mmrotate 偵測結果，轉成純數字（背景執行緒不碰會被主迴圈改掉的物件）。
        每項 (類別名, 信心, xyxy 8 個數字, xywhr 5 個數字)。"""
        out = []
        for d in (self.tmp_detections if detections is None else detections) or []:
            try:
                out.append((str(d.cls_name), float(d.conf), tuple(float(v) for v in d.xyxy),
                            tuple(float(v) for v in d.xywhr)))
            except Exception:
                continue
        return out

    def _publish_det_snapshot(self, frame, detections, now_mono: float) -> None:
        """設定模式偵測回報：這一幀 mmr.detect() 的結果（已過 ai_conf）送 events/detection_snapshot。
        座標沿用 Detection 原值（原始影格座標、xywhr 角度是弧度 le90），只轉成純 Python 數字。
        沒有物件也送（objects: []）。出錯只記 log（60 秒最多一次），不影響推論迴圈。"""
        try:
            objects = [{
                "cls_id": int(d.cls_id),
                "cls_name": str(d.cls_name),
                "conf": float(d.conf),
                "xyxy": [float(v) for v in d.xyxy],
                "xywhr": [float(v) for v in d.xywhr],
            } for d in (detections or [])]
            payload = {
                "ts": self.task.bus._now(),
                "frame_size": [int(frame.shape[1]), int(frame.shape[0])],
                "objects": objects,
            }
            self.task.bus.publish_json("events/detection_snapshot", payload, retain=False, qos=0)
        except Exception as e:
            if self._det_report_err_at is None or now_mono - self._det_report_err_at >= 60:
                self._det_report_err_at = now_mono
                logger.warning(f"[偵測回報] detection_snapshot 送出失敗（60 秒內不再重複記）: {e!r}")

    def _save_ocr_rec(self, logic, ocr_result: dict, metadata: dict) -> None:
        """這次 OCR 的每個框小圖（rec 實際讀的那張）+ 最終辨識結果，交給背景另存。見 utils/ocr_rec_writer.py。

        放在套用完這筆 OCR 結果之後，這時 tray 上才有訂單編號（傳票解析完才會設）。結果是 OCR 引擎最後採用的
        rec_res，跟 debug sheet 畫的是同一份。任何錯誤都只記 log，不影響辨識。
        """
        crops = metadata.pop("rec_crops", None)          # 不管有沒有開都拿掉，不讓小圖跟著 metadata 活到下一輪
        writer = self.ocr_rec_writer
        if not writer.enabled or not crops:
            return
        try:
            tray = logic.trays.get(metadata.get("tray_id"))
            order_no = getattr(tray, "order_number", None)
            order_key = f"No{order_no}" if order_no else f"tray{metadata.get('tray_id')}"
            folder = Path(str(self.save_dir)) / str(self.event_recorder.date) / "ocr_rec"
            writer.submit(folder, order_key, str(metadata.get("type") or "ocr"),
                          (metadata.get("trace") or {}).get("job"), crops, ocr_result.get("rec_res"))
        except Exception as e:
            logger.error(f"[ocr_rec] 提交失敗（略過，不影響辨識）: {e!r}")

    def _save_full_screen(self, tag: str, frame=None, detections=None, ts: float | None = None) -> str | None:
        """存一張原始全幀到 full_screen，檔名帶「為什麼存」的標籤；並在旁邊輸出同檔名的 mmrotate 偵測標籤檔。

        標籤：ticket / sticker / ticket-extra = 送 OCR 的那一幀；sauce = 醬料包（不走 OCR）下 OK/NG 結論的那一幀；
        No<單號>-start / No<單號>-final-<結果> = 訂單照片組（manager/order_photo.py，它要完整路徑送 app/cmd/order_image）。
        標籤檔只有偵測結果（不含 OCR），所以存圖的當下就能輸出，不用等 OCR 結果。
        frame / detections / ts 不給 = 當下這一幀；送 OCR、開始照給的是挑幀挑中的那一幀與它的取像時間
        （logic/frame_quality.py），跟 OCR 讀的裁切圖對得上，檔名的時間也是那一幀拍下的時間。
        回傳預定的完整路徑 /mnt/reserved/record/stream/<日期>/full_screen/<檔名>（寫檔佇列滿了被丟掉時是 None）。
        """
        if frame is None:
            frame, detections, ts = self.tmp_frame, None, None
        if frame is None:
            return None
        folder = f"{str(self.save_dir)}/{self.event_recorder.date}/full_screen"
        name = self._save_frame(frame, folder, tag=tag, ts=ts)
        try:
            self._submit_frame_label(folder, name, frame, detections)
        except Exception as e:
            logger.error(f"[frame_label] 提交失敗（略過，不影響辨識）: {e!r}")
        return str(Path(folder) / name) if name else None

    def _submit_frame_label(self, folder: str, name: str | None, frame=None, detections=None) -> None:
        """把那一幀的偵測結果交給背景輸出成標籤檔。name 是 _save_frame 回傳的檔名；None = 這張被寫檔佇列丟掉了。"""
        labeler = self.frame_labeler
        if not labeler.enabled:
            return
        if name is None:                                  # 沒有圖可以配對
            labeler.note_missing_frame()
            return
        h, w = (self.tmp_frame if frame is None else frame).shape[:2]
        labeler.submit(image_path=Path(folder) / name, frame_wh=(w, h),
                       detections=self._frame_detections(detections))

    def _check_event_record_timeout(self, now_ts):
        if not self.event_recorder.is_running:
            self._event_record_start_time = None
            return

        if self._event_record_start_time is None:
            self._event_record_start_time = now_ts
            return

        elapsed = now_ts - self._event_record_start_time

        if elapsed >= self.event_record_max_seconds:
            logger.error(
                f"[EVENT RECORDER] "
                f"錄影超過 {self.event_record_max_seconds}s，"
                "啟動 watchdog 強制停止！"
            )

            try:
                self.stop_event_recording(reason=f"event time out !")
            except Exception:
                logger.error(
                    f"[EVENT RECORDER] watchdog stop failed:\n"
                    f"{traceback.format_exc()}"
                )
            finally:
                self._event_record_start_time = None

    def _recover_orphan_clips(self) -> None:
        """
        逐一請每個 recorder 清理 / 補救自己 category 底下沒轉成影片的殘留資料夾。

        每個 Clip 只掃自己的 category（event / record / continuous），所以
        full_screen、ocr_cut 這種純圖片資料夾不會被碰到；正在錄影或正在
        encode 的 recorder 會自己跳過，不會跟現役的 ffmpeg 搶硬體編碼器。
        """
        for recorder in (
            self.event_recorder,
            self.manual_recorder,
            self.continuous_recorder.clip,
        ):
            try:
                recorder.recover_orphan_clips()
            except Exception:
                logger.error(
                    f"[{recorder.tag}] 殘留錄影掃描失敗:\n{traceback.format_exc()}"
                )

    def _schedule_orphan_scan(self, now_ts: float) -> None:
        """時間到了就在背景跑一次殘留錄影掃描（上一輪還沒跑完就跳過這次）"""
        # None = 還沒掃過：開機那一次一定要跑（monotonic 從開機起算，不能拿 0 當起點比）
        if (self._last_orphan_scan is not None
                and now_ts - self._last_orphan_scan < self.orphan_scan_interval):
            return

        if self._orphan_scan_thread is not None and self._orphan_scan_thread.is_alive():
            return

        self._last_orphan_scan = now_ts
        self._orphan_scan_thread = threading.Thread(
            target=self._recover_orphan_clips,
            name="orphan-clip-scan",
            daemon=True,
        )
        self._orphan_scan_thread.start()

    def start_camera(self) -> None:
        self.camera.start()
        self.depth_cam.start()
        self._running = True
        logger.info("Camera started. Streaming...")

    def stream_frames(self) -> None:
        """Main loop"""

        fps_counter = 0
        display_fps = "fps: 0.0"
        time_1 = time.time()

        # 系統時間異常（開機等完 clock_guard 仍沒校時、照常啟動）時，畫面正中央常駐連網提醒（藍底白字），
        # 直到 chrony 校時成功。每 2 秒查一次就夠（只是比一下 datetime）
        clock_ok = clock_guard.clock_is_plausible()
        clock_checked_at = time.monotonic()

        # --- 熱路徑快取 ---
        # self.task.mmr / self.task.logic / self.task.ocr 這種多層屬性鏈
        # 在 CPython 裡每一層 "." 都是一次 LOAD_ATTR，主迴圈每秒跑十幾二十次、
        # 每次又用到好幾次，累積起來會比原本 self.mmr 這種單層查詢慢。
        # 這裡在迴圈外先快取成區域變數 (LOAD_FAST，比 LOAD_ATTR 快很多)。
        # 注意：如果之後 no_tray_setting 切換模式會重建 self.task.logic，
        # 這裡的 logic 參照就會過期，所以每次迴圈開頭都重新快取一次
        # （比每次都走三層屬性鏈划算，因為單層 self.task 查詢只需要一次）。
        camera = self.camera
        depth_cam = self.depth_cam
        overlay = self.overlay

        while self._running:

            task_ctx = self.task
            mmr = task_ctx.mmr
            logic = task_ctx.logic
            ocr = task_ctx.ocr

            if camera.is_reloading:
                time.sleep(0.1)
                continue

            if self.camera_alone and not camera.is_alive():
                logger.error("偵測到 Camera Thread 已停止，主程式即將退出...")
                self._running = False
                break

            try:
                # 每段耗時 (ms)，彙總成每 60 秒一行的 [效能]（utils/perf_stats.py）
                t_loop = t_prev = time.perf_counter()
                stage = {}

                if self.camera_alone:
                    frame = camera.get_frame(timeout=1.0)
                    if frame is None:
                        continue
                    self.tmp_frame_ts = time.time()
                    self.tmp_frame = frame.copy()
                else:
                    ok, frame = camera.read()
                    if not ok:
                        logger.error("Failed to capture frame.")
                        break
                t_now = time.perf_counter(); stage["camera"] = 1000 * (t_now - t_prev); t_prev = t_now

                # 深度相機
                depth_frame = depth_cam.get_frame(timeout=0.1)
                t_now = time.perf_counter(); stage["depth"] = 1000 * (t_now - t_prev); t_prev = t_now

                record_frame = cv2.resize(frame, self.video_record_size)
                now_ts = time.time()
                # 經過時間一律用 monotonic：跳電後 RTC 回到預設時間、chrony 校時把時鐘
                # 往前撥一年多時，用牆上時鐘算會讓 watchdog 以為已錄了一年、立刻強制收尾
                # （2026-10-02 現場：start_time=2025-05-30 的那筆 NGtoOK）。
                mono_ts = time.monotonic()
                # self._save_full_screen(tag="val_data")
                self.event_recorder.feed(record_frame, now_ts) # 事件觸發影片
                self.manual_recorder.feed(record_frame, now_ts)   # 人工觸發錄影
                if self.continuous_enabled:
                    self.continuous_recorder.feed(record_frame, now_ts) # 時間內持續寫入影片
                elif self.continuous_recorder.clip.is_running:
                    # MQTT 關閉連續錄影：由主迴圈自己收尾，這一段照常轉成 mp4
                    self.continuous_recorder.stop(save_video=True)
                    logger.info("[continuous_recorder] 已關閉，目前這一段收尾轉檔")
                self._check_event_record_timeout(mono_ts) # 檢查事件觸發錄影是否超時 (10分鐘)
                self._schedule_orphan_scan(mono_ts) # 檢查有沒有壞檔, 有的話嘗試補救
                t_now = time.perf_counter(); stage["record"] = 1000 * (t_now - t_prev); t_prev = t_now

                for ocr_result in task_ctx.drain_ocr_results():
                    metadata = ocr_result["metadata"]
                    # 挑中的全幀參考先拿掉：metadata 會跟著 ocr_data 留給 overlay 到下一次 OCR，
                    # 不拿掉就多卡住一張全幀
                    shot_ref = metadata.pop("shot_ref", None)
                    drained_mono = time.monotonic()
                    # 數量欄 rec 在 apply 裡面（主執行緒）跑，前後相減才知道這次用了幾次
                    rec_pred = getattr(logic, "rec_pred", None)
                    qty0 = (getattr(rec_pred, "prof_calls", 0), getattr(rec_pred, "prof_ms", 0.0))
                    t_apply = time.perf_counter()
                    with self.data_lock:
                        self.ocr_data = ocr_result
                        logic.apply_ocr_result(
                            tray_id=metadata["tray_id"],
                            item_type=metadata["type"],
                            frame_crop=ocr_result["frame_crop"],
                            dt_boxes=ocr_result["dt_boxes"],
                            rec_res=ocr_result["rec_res"],
                            is_flip=ocr_result["is_flip"],
                            task_bbox=metadata["bbox"],
                            target=metadata.get("target"),
                            # 除錯總覽(debug_sheet)用：log 的 [OCR#n] 與送 OCR 時的旋轉框
                            ocr_meta={"seq": (metadata.get("trace") or {}).get("job"),
                                      "xywhr": metadata.get("xywhr")},
                            ocr_frame=shot_ref,
                        )
                        # 傳票的菜單區域下界（吉野家 parser 才有），跟著這份 OCR 結果給 overlay 畫
                        pop_line = getattr(logic.order_parser, "pop_menu_bottom_line", None)
                        ocr_result["menu_bottom_line"] = pop_line() if pop_line else None
                        # 大傳票走 CV 輔助時 CV 看到的版面（橘 = 框線 / 方框、洋紅 = CV 補救），同上
                        pop_cv = getattr(logic.order_parser, "pop_cv_overlay", None)
                        ocr_result["cv_overlay"] = pop_cv() if pop_cv else None
                        # 客戶聯（stub）的 CV 補救定位數量框（橘框），跟著這份 OCR 結果給 overlay 畫
                        if metadata["type"] in ("stub", "stub_extra"):
                            t_obj = logic.trays.get(metadata["tray_id"])
                            stub_obj = None
                            if t_obj is not None:
                                stub_obj = (t_obj.find_stub(metadata.get("target"))
                                            if metadata["type"] == "stub_extra" else t_obj.stub)
                            ocr_result["fallback_rects"] = (
                                list(stub_obj.fallback_rects) if stub_obj is not None else []
                            )
                            # POS 最後是由重讀那一塊決定的（不是 det 原文）：跟大傳票 CV 補救一樣畫洋紅
                            rescued = list(getattr(stub_obj, "pos_rescued", None) or [])
                            if rescued:
                                ocr_result["cv_overlay"] = {"lines": [], "boxes": [], "rescued": rescued}
                    apply_ms = 1000 * (time.perf_counter() - t_apply)
                    logger.info(ocr_done_line(
                        metadata, drained_mono, apply_ms,
                        getattr(rec_pred, "prof_calls", 0) - qty0[0],
                        getattr(rec_pred, "prof_ms", 0.0) - qty0[1],
                    ))
                    trace = metadata.get("trace") or {}
                    if trace.get("start_mono") is not None and trace.get("end_mono") is not None:
                        LOOP_PROFILER.add_ocr(1000 * (trace["end_mono"] - trace["start_mono"]))
                    self._save_ocr_rec(logic, ocr_result, metadata)
                t_now = time.perf_counter(); stage["apply"] = 1000 * (t_now - t_prev); t_prev = t_now

                # 這裡不畫框（plot=False）：框留到最後畫在已縮成串流大小的畫布上，見下面「疊圖」
                _, detections = mmr.detect(frame, self.show_box, plot=False)
                self.tmp_detections = detections          # 之後這一輪存 full_screen 時，標註檔要寫這一幀的偵測結果
                stage.update(getattr(mmr, "last_timing", None) or {})
                t_prev = time.perf_counter()

                # preset_roi 自動校正：只在開機後那一小段（或收到 action=auto）
                # 期間會真的做事，定案/逾時之後 is_active 就永遠是 False，
                # 熱路徑上只剩每個 ROI 一次屬性判斷。
                self._feed_roi_calibrators(detections)

                # 這一幀的取像時間：挑幀記在挑中的那一幀上，之後存 full_screen / 開始照的檔名用
                frame_ts = self.tmp_frame_ts if self.camera_alone else now_ts
                with self.data_lock:
                    tasks, movements = logic.update(frame, detections, frame_ts=frame_ts)

                # 設定模式偵測回報（cmd/mode_setting setting 開、detect 關）
                if self.det_report_enabled:
                    now_mono = time.monotonic()
                    if now_mono >= self.det_report_next_at:
                        self.det_report_next_at = now_mono + self.det_report_interval
                        self._publish_det_snapshot(frame, detections, now_mono)
                t_now = time.perf_counter(); stage["logic"] = 1000 * (t_now - t_prev); t_prev = t_now
                # logic 裡面挑幀打分的時間另外列（[效能] 的「挑幀」）
                stage["pick"] = logic.frame_selector.last_ms
                stage["logic"] = max(0.0, stage["logic"] - stage["pick"])

                for task in tasks:
                    if not ocr.is_busy:

                        # 挑幀（logic/frame_quality.py）：從穩定期間最清楚的那一幀裁切，
                        # full_screen 也存那一幀；沒挑幀（關閉）時照舊用當下這一幀
                        shot = task.get("shot")
                        src_frame = shot.frame if shot is not None else frame
                        cx, cy, w, h, r = task["xywhr"]
                        warped_img, M_inv, M = mmr.crop_by_angle(src_frame, cx, cy, w, h, r)
                        if warped_img.size == 0 or w < 10 or h < 10:
                            continue

                        # self._save_frame(warped_img, f"{str(self.save_dir)}/{self.event_recorder.date}/ocr_cut")
                        if shot is not None:
                            self._save_full_screen(full_screen_tag(task["type"]),
                                                   frame=shot.frame, detections=shot.detections, ts=shot.ts)
                        else:
                            self._save_full_screen(full_screen_tag(task["type"]))

                        metadata = {
                            "tray_id": task["tray_id"],
                            "type": task["type"],
                            "M": M,
                            "M_inv": M_inv,
                            "bbox": task["bbox"],
                            "xywhr": [float(v) for v in task["xywhr"]],   # 原始影格上的旋轉框（= full_screen 座標）
                            "cls_name": task['cls_name'],
                            # 計時：出現時間、移動重置次數、第幾次讀取；OCR 線程再補上
                            # 送出 / 開始 / 結束時間與各段耗時（utils/perf_stats.py）
                            "trace": dict(task.get("trace") or {}),
                            # 被讀的那個追蹤物件本身：標記 OCR 中、套用結果都認它，
                            # 不靠框重疊去找（疊在一起的貼紙會配錯，見 logic/readers/base.py::find_task_item）。
                            # OCR 線程不碰它，只是跟著結果帶回主迴圈
                            "target": task.get("target"),
                            # 挑中的那一幀（全幀 + 偵測結果 + 取像時間，只是參考）：這次讀成功開單時，
                            # 訂單照片組的開始照存的就是這一幀。結果一取回就拿掉（見上面 drain）
                            "shot_ref": (shot.frame, shot.detections, shot.ts) if shot is not None else None,
                        }

                        ocr.request_ocr(frame_crop=warped_img, metadata=metadata)

                        with self.data_lock:
                            logic.set_ocr_busy(tray_id=task["tray_id"], item_type=task["type"], bbox=task["bbox"],
                                               target=task.get("target"))
                            logic.frame_selector.dispatched(task)   # 保底送出寫 WARNING、放掉累積的幀

                        break
                t_now = time.perf_counter(); stage["dispatch"] = 1000 * (t_now - t_prev); t_prev = t_now

                current_1 = time.time()
                fps_counter += 1
                time_diff = current_1 - time_1
                if time_diff > 1.0:
                    fps = fps_counter / time_diff
                    display_fps = f"fps: {fps:.1f}"
                    fps_counter = 0
                    time_1 = current_1

                with self.data_lock:
                    current_ocr_data = self.ocr_data

                # 疊圖：先把相機全幀縮成要送出去的大小，再畫偵測框 / ROI / OCR 框（utils/canvas.py）。
                # 以前在 4024×3036 原圖上 copy、畫完才縮成 stream_size，16 個物件光畫框就 ~20 ms。
                # detect 模式輸出 stream_size；setting 模式（App 看對焦）照舊送原始解析度。
                # 接深度相機時 RGB 只佔左半寬、右半是深度圖（跟以前一樣）
                if self.stream_mode == "detect":
                    out_w, out_h = int(self.stream_size[0]), int(self.stream_size[1])
                else:
                    out_w, out_h = frame.shape[1], frame.shape[0]
                rgb_w = out_w // 2 if depth_frame is not None else out_w
                # 錄影用的 record_frame 跟畫布同大小時（detect 模式、stream_size = video_record_size）
                # 直接 copy 它，不再從 4K 縮第二次（2026-12-15，每幀省 4～6 ms）
                canvas = Canvas(frame, (rgb_w, out_h), scaled=record_frame)
                if self.show_box:
                    mmr.draw_detections(canvas, [d.xyxy for d in detections],
                                        [d.conf for d in detections], [d.cls_id for d in detections])
                t_now = time.perf_counter(); stage["mmr_plot"] = 1000 * (t_now - t_prev); t_prev = t_now

                keep_ocr_data = overlay.draw(canvas, current_ocr_data)
                if not keep_ocr_data:
                    with self.data_lock:
                        self.ocr_data = None

                if self.show_fps:
                    # 以前畫在全幀 (寬-650, 高-350)、字級 4；照畫布高度等比例縮
                    k = out_h / frame.shape[0]
                    cv2.putText(canvas.img, display_fps,
                                (int(canvas.img.shape[1] - 650 * k), int(out_h - 350 * k)),
                                cv2.FONT_HERSHEY_SIMPLEX, 4 * k, (194, 244, 255), max(1, round(4 * k)), cv2.LINE_AA)

                out = canvas.img
                # 合併深度圖（右半）
                if depth_frame is not None:
                    out_depth = cv2.resize(self.depth_cam.draw(depth_frame), (out_w - rgb_w, out_h))
                    out = np.concatenate([out, out_depth], 1)

                if time.monotonic() - clock_checked_at >= 2.0:
                    clock_checked_at = time.monotonic()
                    now_ok = clock_guard.clock_is_plausible()
                    if now_ok and not clock_ok:
                        logger.warning(
                            f"[clock] 執行中校時完成，現在 {time.strftime('%Y-%m-%d %H:%M:%S')}，畫面時間異常提示拿掉。"
                            f"之後的訂單 / 影片日期正確；今天的 log 檔仍在開機時那個日期資料夾，到午夜換檔才回到正確日期"
                        )
                    elif clock_ok and not now_ok:
                        logger.error(f"[clock] 系統時間跳回 {time.strftime('%Y-%m-%d %H:%M:%S')}（早於 "
                                     f"{clock_guard.MIN_VALID_TIME:%Y-%m-%d}），畫面顯示時間異常提示")
                    clock_ok = now_ok
                if not clock_ok and self.clock_warning:
                    draw_center_warning(out, CLOCK_WARNING_TEXT)

                self.streamer.push_frame(out)     # 已經是要送的大小（上面「疊圖」）

                t_now = time.perf_counter(); stage["overlay"] = 1000 * (t_now - t_prev)
                LOOP_PROFILER.add_frame(stage, 1000 * (t_now - t_loop))
                LOOP_PROFILER.maybe_report()

            except Exception:
                logger.error(traceback.format_exc())
                break

    def stop_stream(self):
        if self.streamer is not None:
            try:
                self.streamer.stop()
                logger.info("MJPEG streamer stopped.")
            except Exception as e:
                logger.error(f"Stop streamer error: {e}")
            except BaseException as e:
                if type(e).__name__ == "GracefulExit":
                    logger.info("捕獲到 aiohttp GracefulExit，這是正常的關閉流程。")
                else:
                    logger.error(f"Stop streamer BaseException: {e}")
                    raise e
            finally:
                self.streamer = None
                logger.info("MJPEG streamer -> None.")
        else:
            pass

    def cleanup(self) -> None:
        """Release resources and disconnect MQTT cleanly."""
        self._running = False
        time.sleep(0.5)

        # 先停上傳：進行中的上傳會被中斷，不留背景執行緒拖住關機
        if getattr(self, "cloud_uploader", None) is not None:
            self.cloud_uploader.stop()
        if getattr(self, "disk_guard", None) is not None:
            self.disk_guard.stop()

        if getattr(self, "ocr_rec_writer", None) is not None:
            self.ocr_rec_writer.stop(wait=True)   # 小圖很小，佇列裡的會寫完才結束
        if getattr(self, "frame_labeler", None) is not None:
            self.frame_labeler.stop(wait=True)   # 標籤檔很小，佇列裡的會寫完才結束
        if self.frame_writer:
            self.frame_writer.stop(wait=True)
        if self.event_recorder.is_running:
            with self.data_lock:
                self.event_recorder.stop(save_video=True)
            logger.info("[event_recorder] cleanup 強制停止錄影")
        if self.manual_recorder.is_running:
            with self.data_lock:
                self.manual_recorder.stop(save_video=True)
            logger.info("[manual_recorder] cleanup 強制停止錄影")
            self.task.bus.publish_record_status(recording=False, reason="cleanup")

        self.continuous_recorder.stop(save_video=True, wait_for_encode=True, encode_timeout=5.0,)
        logger.info("[continuous_recorder] cleanup 強制停止錄影 (最多等 5 秒)")

        self.task.stop()
        self.camera.stop()
        self.depth_cam.stop()
        self.stop_stream()
        logger.info("Cleaned up.")


def _resolve_log_sink() -> str:
    """決定 log 檔要寫哪裡，回傳給 loguru 的路徑樣板。

    正常情況：
        <RECORD_ROOT>/<YYYYMMDD>/stream_log/<YYYYMMDD>.log
    跟影片 (event/continuous/record)、截圖 (full_screen/ocr_cut) 與
    csv_logs 放在同一個日期資料夾底下，事後要查某一天的狀況不必跨目錄找。

    路徑裡的 {time} 由 loguru 在「每次建立檔案」時重新格式化，**目錄部分也算**，
    所以午夜 rotation 會自動換到隔天的日期資料夾，不需要自己排程搬檔。

    /mnt/reserved 是獨立掛載的分割區。沒掛上時不應該讓整個 app 起不來，
    也不該在 rootfs 上偷偷造一個同名目錄把磁碟寫爆 —— 退回專案內的
    logs/stream_log，並留一行警告。
    """
    pattern = Path("{time:YYYYMMDD}") / LOG_SUBDIR / "{time:YYYYMMDD}.log"
    mount_root = RECORD_ROOT.parents[1]   # /mnt/reserved

    if mount_root.is_dir():
        try:
            RECORD_ROOT.mkdir(parents=True, exist_ok=True)
            return str(RECORD_ROOT / pattern)
        except OSError as e:
            logger.warning(f"[log] 無法寫入 {RECORD_ROOT} ({e})，log 改寫到專案目錄")
    else:
        logger.warning(f"[log] {mount_root} 未掛載，log 改寫到專案目錄")

    fallback_dir = PROJECT_DIR / "logs" / LOG_SUBDIR
    fallback_dir.mkdir(parents=True, exist_ok=True)
    return str(fallback_dir / "{time:YYYYMMDD}.log")


# 單例鎖：同一台機器上只准跑一份 app.py
# ----------------------------------------------------------------------
# /run 是 tmpfs，重開機自動清空；鎖由 kernel 綁在 fd 上，process 結束
# （含當掉、被 kill）就自動釋放，不會留下殘鎖需要手動清。
LOCK_PATH = "/run/yoshinoya_ai.lock"
EXIT_ALREADY_RUNNING = 3   # yoshinoya_ai.service 用 RestartPreventExitStatus 認這個碼

_lock_fd = None  # 必須保持開著：fd 一關，鎖就沒了


def acquire_single_instance_lock() -> bool:
    """搶單例鎖。拿不到就回 False，呼叫端應該直接結束。

    為什麼需要這個
    --------------
    2026-09-29 現場的 MQTT 互踢（`Client client already connected, closing old
    connection.` 一個下午 181 次、app 這邊連續 `reason: 7`）根因是**同時有兩份
    app.py 在跑**：service 起了一份，手動除錯或 App 的 AI 啟動鈕又帶起一份。
    兩份用同一個 MQTT client id，於是在 broker 上互踢。

    把 client id 改成唯一值只會讓症狀消失 —— 兩份會各自連上，然後繼續搶
    HikRobot 相機、DLA/APU 與 /mnt/reserved 的寫入，反而更難發現。所以擋在
    這裡：第二份連相機、模型、MQTT 都不去碰就結束。
    """
    global _lock_fd
    try:
        _lock_fd = open(LOCK_PATH, "a+")
    except OSError as e:
        # 鎖檔開不起來不該讓 app 起不來（例如 /run 不可寫的異常環境）
        logger.warning(f"[單例] 無法開啟鎖檔 {LOCK_PATH}（{e}），跳過單例檢查")
        return True

    try:
        fcntl.flock(_lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        _lock_fd.seek(0)
        other = _lock_fd.read().strip() or "?"
        logger.error(
            f"[單例] 已有另一份 AI 程式在執行 (pid={other})，本次啟動放棄。"
            f" 要手動除錯請先 systemctl stop yoshinoya_ai"
            f"（或 systemctl mask --runtime yoshinoya_ai，重開機後自動失效）。"
        )
        return False

    _lock_fd.seek(0)
    _lock_fd.truncate()
    _lock_fd.write(str(os.getpid()))
    _lock_fd.flush()
    return True


# 模型載入失敗、沒有重開機時，錯誤畫面停留多久才結束（之後 service 照常重啟重試）。
# 以前是馬上結束、service 每秒重啟，畫面一直是黑的；停一段時間讓使用者看得到原因，
# 又保留「換好模型後重啟 service 就恢復」的路徑。
FAILURE_HOLD_SEC = 60

# dla_guard.last_failure() 的 kind -> 畫面上的 (標題, 說明)。畫面一律英文（cv2 只畫得了 ASCII）
_FAILURE_SCREENS = {
    "reboot_limit": ("APU ERROR", [
        "AI models still fail to load after {attempt} automatic reboot(s)",
        "Please power-cycle the device or contact service support",
    ]),
    "reboot_disabled": ("APU ERROR", [
        "AI models failed to load on the APU (automatic reboot is disabled)",
        "Please contact service support",
    ]),
    "model_changed": ("AI MODEL ERROR", [
        "An AI model failed to load and its file changed since the last good start",
        "Please check the software update or contact service support",
    ]),
    "model_file": ("AI MODEL ERROR", [
        "An AI model file is missing or damaged",
        "Please check the software update or contact service support",
    ]),
    "dry_run": ("APU ERROR (DRY RUN)", [
        "AI model failed to load - reboot {attempt}/{max_reboots} skipped (DLA_GUARD_DRYRUN)",
    ]),
}


def _show_reboot_countdown(screen: StatusScreen, event: dict) -> None:
    """dla_guard 重開機前每秒呼叫一次。"""
    remaining = int(round(event.get("remaining", 0)))
    attempt, max_reboots = event.get("attempt", "?"), event.get("max_reboots", "?")
    lines = ["AI models failed to load on the APU"]
    lines.append(f"The system will reboot automatically in {remaining} s" if remaining > 0
                 else "Rebooting now...")
    lines.append(f"Automatic reboot {attempt} of {max_reboots}")
    screen.show("APU ERROR", lines, title_color=STATUS_RED)


def _hold_failure_screen(screen: StatusScreen, failure: dict, stop: threading.Event) -> None:
    """載入失敗、不重開機：錯誤畫面停留 FAILURE_HOLD_SEC 秒（收到 SIGTERM 就提早結束）。"""
    title, lines = _FAILURE_SCREENS.get(failure.get("kind"), ("AI SYSTEM ERROR", ["AI system failed to start"]))
    info = {"attempt": failure.get("attempt", "?"), "max_reboots": failure.get("max_reboots", "?")}
    lines = [t.format(**info) for t in lines]
    logger.error(f"[狀態畫面] 模型載入失敗（{failure.get('kind')}），錯誤畫面停留 {FAILURE_HOLD_SEC} 秒後結束，"
                 f"由 service 重啟重試")
    deadline = time.monotonic() + FAILURE_HOLD_SEC
    while not stop.is_set():
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        screen.show(title, lines + [f"AI system will retry in {int(remaining)} s"], title_color=STATUS_RED)
        stop.wait(min(1.0, remaining))


def main():

    # 先接上 stderr，這樣 _resolve_log_sink() 的退回警告才看得到
    logger.remove()
    logger.add(
        sys.stderr,
        level='INFO'
    )

    # 單例檢查刻意排在「接上檔案 sink 之前」：搶不到鎖的那份只會對 stderr
    # 說一句就走（service 的 journal / 手動執行的終端機都看得到），不會去開
    # 正在被另一份寫入的當日 log 檔，也就不可能在午夜剛好觸發 rotation、
    # 把人家的 log 檔改名。
    if not acquire_single_instance_lock():
        sys.exit(EXIT_ALREADY_RUNNING)

    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=["yoshinoya", "suzumo"])
    task = parser.parse_args().profile or "ocr"

    # 串流在開機一開始就建起來：等校時、載模型、APU 異常倒數重開的期間都推狀態畫面，
    # 不然 App 畫面是黑的，使用者會以為相機壞了（見 manager/status_screen.py）。
    # StreamManager 建好後沿用同一個 streamer。
    # config.yaml status_screen 可以把狀態畫面 / 時間異常提醒關掉（2026-12-03 決定先不使用，repo 與程式預設都關）
    boot = read_stream_settings(PROJECT_DIR, None if task == "ocr" else task)
    screen = StatusScreen(boot.port, boot.size, enabled=boot.enabled)
    screen.show("Starting AI system", ["Please wait..."])

    # 開機時鐘還沒校正就先等。排在接上檔案 sink 之前：
    # 時間不對時 log 路徑的日期也是錯的，會開出一個 20250530/ 的 log 檔。
    # 目前 timeout_sec=0（2026-12 依需求方要求：不等，直接啟動，畫面中央顯示時間異常提示）；
    # 實測 chrony 校時約需 30 秒，要恢復等待就改回 35，畫面會自動出現倒數
    clock_ok, clock_waited = clock_guard.wait_for_valid_clock(
        timeout_sec=0,
        on_tick=lambda remaining: screen.show(
            "Starting AI system",
            ["The system clock is not synchronized",
             "The AI system will start automatically when the countdown ends"],
            highlight=f"Waiting for network time sync: {int(remaining)} s",
        ),
    )
    screen.show("Starting AI system", ["Loading AI models..."],
                highlight=None if clock_ok or not boot.clock_warning else CLOCK_WARNING_TEXT,
                highlight_color=NOTICE_ACCENT)

    logger.add(
        _resolve_log_sink(),
        level='INFO',
        rotation="00:00"
    )
    # 目前僅供人工辨識：StreamManager 沒有用這個參數，也沒有經 MQTT 對外發布
    version = "3.6.1"

    # 一次開機的起點，log 裡往上找這行就是這一輪的開頭（模型檔名見後面的 [dla_guard]）
    logger.info(f"{'=' * 20} [程式啟動] v{version} task={task} pid={os.getpid()} {'=' * 20}")
    clock_guard.report(clock_ok, clock_waited)
    logger.info(f"[狀態畫面] config.yaml status_screen：開機 / 異常狀態畫面 {'開' if boot.enabled else '關'}、"
                f"時間異常提醒 {'開' if boot.clock_warning else '關'}")

    manager = None
    stop_requested = threading.Event()   # 錯誤畫面停留期間收到 SIGTERM 要能提早結束

    def graceful_exit(signum, frame):
        logger.info(f"收到訊號 {signum}，準備退出...")
        stop_requested.set()
        if manager:
            manager._running = False

    signal.signal(signal.SIGTERM, graceful_exit)
    signal.signal(signal.SIGINT, graceful_exit)

    # APU 沒起來、dla_guard 決定重開機時，倒數顯示在畫面上
    dla_guard.set_notifier(lambda event: _show_reboot_countdown(screen, event))

    try:
        # 建成功才交出 streamer：建到一半失敗（模型載不進去）時 screen 還要用它顯示錯誤
        manager = StreamManager(task, version, streamer=screen.streamer, clock_warning=boot.clock_warning)
        screen.release()
        dla_guard.set_notifier(None)
        manager.start_camera()
        manager.stream_frames()
    except:
        logger.error(traceback.format_exc())
        # 模型載入失敗而且沒有重開機：畫面停在錯誤說明，不要馬上結束變回黑畫面
        failure = dla_guard.last_failure()
        if manager is None and failure is not None and screen.enabled:
            _hold_failure_screen(screen, failure, stop_requested)
    finally:
        logger.info("執行清理作業 (Cleanup)...")
        if manager:
            try:
                manager.cleanup()
            except Exception as e:
                logger.error(f"Cleanup 失敗: {e}")
        else:
            screen.stop()
        logger.info(f"{'=' * 20} [程式結束] v{version} pid={os.getpid()} {'=' * 20}")

if __name__ == "__main__":
    main()