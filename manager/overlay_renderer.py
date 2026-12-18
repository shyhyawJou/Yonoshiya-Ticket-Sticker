from __future__ import annotations

from typing import Optional

import cv2
import numpy as np
from loguru import logger

from utils.canvas import Canvas
from utils.quad_validator import is_convex_ordered, find_angle_outliers

# 大傳票 CV 版面（BGR）：橘色跟小傳票的 CV 補救數量框同色，CV 補救的格子用洋紅分開
_CV_ORANGE = (0, 140, 255)
_CV_MAGENTA = (255, 0, 255)


class OverlayRenderer:
    """
    負責把 ROI / OCR 辨識結果畫到畫面上。

    畫在 utils/canvas.py 的 Canvas 上（已經縮成串流大小的那張圖）：這裡的座標、線寬、
    字級都照舊寫全幀的值，換算交給 Canvas，所以縮不縮圖這裡都不用管。

    不持有任何可變狀態 —— 每次呼叫 draw() 都是「拿目前這一份 ocr_data
    畫一張圖」，畫完之後 ocr_data 要不要被清掉，由回傳值 keep_ocr_data
    告訴呼叫端，實際的清除/上鎖動作留給 StreamManager 處理（因為
    ocr_data 是主迴圈的共享狀態，不屬於這個類別）。
    """

    def __init__(self, task_context):
        # 只需要讀 task_context.cfg / task_context.logic，
        # 不持有自己的一份，永遠讀到最新狀態（包含模式切換後）
        self.task = task_context

    def draw_preset_roi(self, canvas: Canvas) -> None:
        """
        preset_roi 模式下，把設定檔裡定義的 ROI 區域畫到畫面上，
        方便現場除錯/調整 ROI 座標時直接對照。
        跟 OCR overlay 分開，因為 ROI 是「設定檔畫出來的靜態框」，
        不管當下有沒有 OCR 任務在跑都應該持續顯示。
        """
        cfg = self.task.cfg
        if cfg.preset_roi is None:
            return

        roi_entries = [
            cfg.preset_roi.ticket_roi,
            cfg.preset_roi.object_roi,
            cfg.preset_roi.packing_roi,
        ]

        for roi in roi_entries:
            if roi is None:
                continue

            pts = np.array(roi.points, dtype=np.int32).reshape(-1, 2)
            # 設定檔存的是 RGB(跟 App 約定的格式), cv2 要 BGR, 轉換交給 RoiCfg
            color = roi.to_bgr(default=(0, 255, 255))  # 預設黃色

            canvas.polylines([pts], True, color, 3)
            canvas.text(roi.name, (pts[0][0] + 10, pts[0][1] - 10), 1.5, color, 3)

    def draw(self, canvas: Canvas, ocr_data: Optional[dict]) -> bool:
        """
        在 canvas 上畫 ROI + OCR 覆蓋層（直接畫在 canvas.img 上）。

        回傳 keep_ocr_data：False 代表這份 ocr_data 對應的 tray 已經
        不存在了，呼叫端應該把快取的 ocr_data 清掉。
        """
        self.draw_preset_roi(canvas)

        if ocr_data is None:
            return True

        tray_id = ocr_data["metadata"]["tray_id"]
        try:
            if tray_id not in self.task.logic.trays:
                return False
        except RuntimeError:
            return True

        dt_boxes = ocr_data['dt_boxes']
        rec_res = ocr_data['rec_res']
        metadata = ocr_data["metadata"]
        # M_inv = metadata["M_inv"]
        # --- 改動處：用完整鏈條的反矩陣，而不是只還原 crop 那一步的 M_inv ---
        M_inv_full = metadata["M_inv_full"]          # 3x3 homogeneous
        M_inv_affine = M_inv_full[:2, :]              # 取前兩列 -> 2x3，給 cv2.transform 用

        if len(dt_boxes) > 0 and len(rec_res) > 0:
            # --- 第一階段：先收集這一批所有合法框，準備算角度離群值 ---
            valid_entries = []
            for box, (text, score) in zip(dt_boxes, rec_res):
                if score <= 0.5:
                    continue
                if box.size != 8:  # 4 個點 × (x,y) = 8
                    logger.warning(f"略過異常 box(點數不足), size={box.size}）: {box}")
                    continue
                pts = np.array(box, dtype="float32").reshape(-1, 1, 2)
                transformed_pts = cv2.transform(pts, M_inv_affine)
                transformed_pts = transformed_pts.reshape(4, 2).astype(int)
                valid_entries.append(transformed_pts)

            # --- 第二階段：對整批框算角度離群值（跟 OrderParser 用同一套邏輯）---
            angle_outlier_indices = set(find_angle_outliers(valid_entries, max_dev_deg=20.0))

            # --- 第三階段：迴圈畫圖，順序錯亂 or 角度離群 都畫紅色 ---
            for idx, transformed_pts in enumerate(valid_entries):
                is_bad = (not is_convex_ordered(transformed_pts)) or (idx in angle_outlier_indices)
                box_color = (0, 0, 255) if is_bad else (0, 255, 0)
                canvas.polylines([transformed_pts], True, box_color, 2)

        # 正方形品名框的貼紙：定方向時找到的那側墨跡（伝票No 那行，ocr_engine._square_box_text_side），
        # 畫成跟 det 框一樣的綠框 —— 看得到它就代表這張是靠版面定方向的
        for pts in metadata.get("orient_ink") or ():
            p = cv2.transform(np.asarray(pts, dtype="float32").reshape(-1, 1, 2), M_inv_affine)
            canvas.polylines([p.reshape(-1, 2)], True, (0, 255, 0), 2)

        # 客戶聯（stub）的 CV 補救定位數量框（橘色 BGR=(0, 140, 255)）
        fallback_rects = ocr_data.get("fallback_rects") or []
        for fx0, fy0, fx1, fy1 in fallback_rects:
            f_pts = np.array([[[fx0, fy0], [fx1, fy0], [fx1, fy1], [fx0, fy1]]], dtype="float32")
            orig_f_pts = cv2.transform(f_pts, M_inv_affine).reshape(4, 2)
            canvas.polylines([orig_f_pts], True, (0, 140, 255), 2)

        # 大傳票走 CV 輔助時 CV 看到的版面：框線 / 方框 / 單號框橘色，CV 補救讀的格子洋紅（線寬都一樣）。
        # 只要解析器用了 CV 版面就畫（不管方向是 CV 還是 det 決定的，log 的 [CV輔助] 那行有寫）；
        # 底線另外照舊畫紅色、畫在最上面
        cv_overlay = ocr_data.get("cv_overlay")
        if cv_overlay:
            for key, closed, color, thick in (("lines", False, _CV_ORANGE, 2), ("boxes", True, _CV_ORANGE, 2),
                                              ("rescued", True, _CV_MAGENTA, 2)):
                for pts in cv_overlay.get(key) or ():
                    p = cv2.transform(np.asarray(pts, dtype="float32").reshape(-1, 1, 2), M_inv_affine)
                    canvas.polylines([p.reshape(-1, 2)], closed, color, thick)

        # 傳票的菜單區域下界（OrderParser 找到的表格底線），紅線以下的文字不算品項
        menu_bottom_line = ocr_data.get("menu_bottom_line")
        if menu_bottom_line is not None:
            pts = np.array(menu_bottom_line, dtype="float32").reshape(-1, 1, 2)
            p0, p1 = cv2.transform(pts, M_inv_affine).reshape(2, 2)
            canvas.line(p0, p1, (0, 0, 255), 3)

        # plot checked stickers（綠 OK）/ 已成立的錯誤品項與 Unknown（紅 NG，醬料包判錯也算）
        for sticker in self.task.logic.trays[tray_id].stickers:
            if sticker.is_checked:
                label, color = 'OK', (0, 255, 0)
            elif sticker.is_wrong_item or sticker.is_unknown_item:
                label, color = 'NG', (0, 0, 255)
            else:
                continue
            canvas.polylines(np.asarray(sticker.bbox, dtype=np.float32).reshape(-1, 4, 2), True, color, 2)
            cx, cy = sticker.xywhr[:2]
            canvas.text(label, (cx - 50, cy + 30), 3, color, 7)

        return True

    @staticmethod
    def enhance(frame: np.ndarray) -> np.ndarray:
        """
        針對 crop 後的影像做強化處理。
        適用於 OCR 前的 warped_img。
        """
        if frame is None or frame.size == 0:
            return frame

        h, w = frame.shape[:2]
        frame = cv2.resize(frame, (w * 2, h * 2), interpolation=cv2.INTER_LANCZOS4)

        # 降噪（bilateral 保邊又快）
        frame = cv2.bilateralFilter(frame, d=5, sigmaColor=15, sigmaSpace=15)

        # 轉灰階（保留階層，不二值化）
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # CLAHE（保留梯度，不破壞階層）
        clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)

        # 轉回 BGR 送給 PaddleOCR（它預期 3 通道輸入）
        frame = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)

        return frame