"""
frame_quality.py
================
送 OCR 前挑最清楚的一幀。

原本物件穩定滿 N 幀就拿「第 N 幀」去裁切送 OCR，剛好拍到模糊的就整次白讀。
現場的模糊樣本（2026-11-23 special_test/*_blur.jpg）都是手還壓在傳票上撫平時
拍到的動態模糊：紙在手底下被推，框中心幾乎沒動，still_shift_ratio 擋不到；
hik 曝光 50 ms，手稍微一動字就糊。

做法（FrameSelector.select，LogicEngine.update 每幀呼叫一次）：
  1. 還在等 OCR 的物件（TrayStateMachine.ocr_candidates）只要穩定幀數 >= 1，
     每幀都打分：先看過曝（過曝的圖邊緣被洗掉，清晰度會偏低，要先分出失敗原因），
     再看清晰度（灰階的 Laplacian 變異數）。打分不做旋轉裁切（大圖上太貴，見
     measure_region），只算縮小後框內的區域；只記住最好那幀的參考（相機每幀都是
     新陣列、之後沒人原地改它），送出時才從那幀做全尺寸旋轉裁切，跟原本一樣。
  2. 穩定滿 need 幀：送「這段穩定期間」最好的那幀。最好的也沒過門檻 -> 先不送、
     繼續打分，之後第一張過門檻的就送（已經確定靜止了，不用再整整等 N 幀）。
     OCR 忙著讀別的時候最佳幀也一直在更新，輪到它時送的就是目前最清楚的。
  3. 保底：滿 need 幀後等了 timeout_sec 還是沒有一幀過門檻，照樣送最好的那幀，
     並寫 WARNING（對焦跑掉、固定反光、燈壞這種一直糊的狀況不能讓訂單默默卡住）。

「這段穩定期間」：物件只要有一幀不在候選清單（stable_frames 歸零、正在 OCR、
tray 換掉…）或穩定幀數變小，累積的最佳幀就作廢重來。追蹤器每個讓穩定幀數歸零
的地方（移動、沒偵測到、讀完重讀）那一幀都是 0，所以不用一一去改那些地方。

門檻（config.yaml frame_quality.classes.<類別名稱>）預設 0 = 不擋，只挑最好的
那幀；[OCR#n ■] 那行會印分數，累積一段時間用「分數 vs OCR 成敗」定門檻再打開。
"""

from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np
from loguru import logger

from config import FrameGateCfg, FrameQualityCfg


def measure(img: np.ndarray, overexposed_level: int = 250) -> tuple:
    """(清晰度, 過曝比例)。清晰度 = 灰階 Laplacian 的變異數；過曝比例 = 灰階 >= overexposed_level 的像素比例。

    兩者都跟內容有關（字多的圖清晰度天生高），同一個物件連續幾幀互相比最可靠；
    跨訂單的絕對門檻要按類別、用現場資料校正。
    """
    g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if g.size == 0:
        return 0.0, 0.0
    lap = cv2.Laplacian(g, cv2.CV_32F)
    _, sd = cv2.meanStdDev(lap)
    _, over = cv2.threshold(g, overexposed_level - 1, 255, cv2.THRESH_BINARY)
    return float(sd[0, 0]) ** 2, cv2.countNonZero(over) / float(g.size)


_ERODE = np.ones((5, 5), np.uint8)


def _obb_corners(xywhr) -> np.ndarray:
    """旋轉框的 4 個角（跟 mmr_engine.get_obb_corners 同一個轉法）"""
    cx, cy, w, h, r = (float(v) for v in xywhr[:5])
    c, s = math.cos(r), math.sin(r)
    return np.array([[cx + dx * c - dy * s, cy + dx * s + dy * c]
                     for dx, dy in ((-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2))],
                    dtype=np.float32)


def measure_region(frame: np.ndarray, xywhr, scale: float, overexposed_level: int = 250) -> Optional[tuple]:
    """旋轉框裡的 (清晰度, 過曝比例)，只給打分用；框太小 / 在畫面外回 None。

    不做旋轉裁切：大圖上的 warpAffine 實驗機量到一次 8~10 ms（縮小輸出也一樣慢），
    改成切出外接矩形（numpy 切片，不複製）→ 縮小 → 只算框內的遮罩區域，傳票一次 2~4 ms。
    遮罩往內縮一點，紙跟背景的交界那一圈不算（那條邊很銳利，跟字清不清楚無關）。
    """
    p = _obb_corners(xywhr)
    H, W = frame.shape[:2]
    x0, y0 = np.floor(p.min(axis=0)).astype(int)
    x1, y1 = np.ceil(p.max(axis=0)).astype(int)
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    small = cv2.resize(frame[y0:y1, x0:x1], None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    g = small if small.ndim == 2 else cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    mask = np.zeros(g.shape, np.uint8)
    cv2.fillConvexPoly(mask, np.round((p - (x0, y0)) * scale).astype(np.int32), 255)
    mask = cv2.erode(mask, _ERODE)
    n = cv2.countNonZero(mask)
    if n < 16:
        return None
    _, sd = cv2.meanStdDev(cv2.Laplacian(g, cv2.CV_32F), mask=mask)
    _, over = cv2.threshold(g, overexposed_level - 1, 255, cv2.THRESH_BINARY)
    return float(sd[0, 0]) ** 2, cv2.countNonZero(cv2.bitwise_and(over, mask)) / float(n)


class Shot:
    """某一幀裡這個物件的樣子與分數。frame / detections 只是參考（不複製）。"""
    __slots__ = ("frame", "detections", "ts", "xywhr", "bbox", "frame_no", "seq",
                 "sharpness", "overexposed", "exposure_ok", "passed")

    def __init__(self, frame, detections, ts, xywhr, bbox, frame_no, sharpness, overexposed, gate: FrameGateCfg):
        self.frame = frame
        self.detections = detections
        self.ts = ts              # 取像時間（time.time()），存 full_screen / 開始照的檔名用
        self.xywhr = xywhr
        self.bbox = bbox
        self.frame_no = frame_no
        self.seq = 0              # 這段穩定期間打分的第幾幀（從 1 起算，_Window.add 填）
        self.sharpness = sharpness
        self.overexposed = overexposed
        self.exposure_ok = not (gate.max_overexposed > 0 and overexposed > gate.max_overexposed)
        self.passed = self.exposure_ok and sharpness >= gate.min_sharpness

    def rank(self) -> tuple:
        return (self.exposure_ok, self.sharpness)


class _Window:
    """一個物件「這段穩定期間」的打分紀錄"""
    __slots__ = ("item", "seen_frame", "seen_stable", "best", "frames", "lo", "hi",
                 "ready_mono", "wait_logged")

    def __init__(self, item):
        self.item = item
        self.seen_frame = -1
        self.seen_stable = 0
        self.best: Optional[Shot] = None
        self.frames = 0
        self.lo = math.inf
        self.hi = 0.0
        self.ready_mono: Optional[float] = None   # 第一次滿 need 幀的時間（保底計時起點）
        self.wait_logged = False

    def add(self, shot: Shot) -> None:
        self.frames += 1
        shot.seq = self.frames
        self.lo = min(self.lo, shot.sharpness)
        self.hi = max(self.hi, shot.sharpness)
        if self.best is None or shot.rank() > self.best.rank():
            self.best = shot


def _label(task: dict) -> str:
    return f"{task.get('type')} tray={task.get('tray_id')}"


def _why_not(shot: Shot, gate: FrameGateCfg) -> str:
    if not shot.exposure_ok:
        return f"過曝 {shot.overexposed:.1%} > {gate.max_overexposed:.1%}"
    return f"清晰度 {shot.sharpness:.0f} < 門檻 {gate.min_sharpness:g}"


class FrameSelector:
    def __init__(self, cfg: Optional[FrameQualityCfg] = None):
        self.cfg = cfg or FrameQualityCfg()
        self._wins: Dict[int, _Window] = {}
        self._frame_no = 0
        self.last_ms = 0.0     # 這一幀打分花的時間，app.py 的 [效能] 那行「挑幀」
        if self.cfg.enabled:
            gates = "、".join(
                f"{n}(清晰度>={g.min_sharpness:g}, 過曝<={g.max_overexposed:.1%})"
                for n, g in self.cfg.classes.items()
                if g.min_sharpness > 0 or g.max_overexposed > 0
            ) or "無（只挑最好的那幀，不擋）"
            logger.info(
                f"[挑幀] 啟用：穩定期間每幀打分、送最清楚的那幀；門檻 {gates}；"
                f"沒過門檻最多再等 {self.cfg.timeout_sec:g}s；打分縮放 {self.cfg.score_scale:g}"
            )
        else:
            logger.info("[挑幀] 關閉：穩定滿 N 幀就送當下那幀（frame_quality.enabled=false 或沒寫）")

    def select(self, frame: np.ndarray, detections, candidates: Sequence, now: Optional[float] = None,
               frame_ts: Optional[float] = None) -> List[dict]:
        """candidates = TrayStateMachine.ocr_candidates（已排好優先順序）。回傳這一幀可以送的 task，
        順序不變；呼叫端照舊送第一個能送的。帶了 task["shot"] 的，要從 shot.frame 裁切。
        frame_ts = 這一幀的取像時間（time.time()，不給 = 現在），記在 Shot 上給存檔檔名用。"""
        if not self.cfg.enabled:
            return [c.task for c in candidates if c.dispatchable and c.item.stable_frames >= c.need]

        t0 = time.perf_counter()
        now = time.monotonic() if now is None else now
        frame_ts = time.time() if frame_ts is None else frame_ts
        self._frame_no += 1
        fno = self._frame_no
        wins: Dict[int, _Window] = {}
        tasks: List[dict] = []

        for c in candidates:
            item = c.item
            if item.stable_frames < 1:
                continue
            key = id(item)
            if key in wins:
                continue
            win = self._wins.get(key)
            if (win is None or win.item is not item or win.seen_frame != fno - 1
                    or item.stable_frames < win.seen_stable):
                win = _Window(item)            # 新的一段穩定期間
            wins[key] = win
            win.seen_frame = fno
            win.seen_stable = item.stable_frames

            gate = self.cfg.gate(c.task.get("cls_name"))
            xywhr = tuple(float(v) for v in c.task["xywhr"][:5])
            scored = measure_region(frame, xywhr, self.cfg.score_scale, self.cfg.overexposed_level)
            if scored is not None:
                win.add(Shot(frame, detections, frame_ts, xywhr, c.task["bbox"], fno, *scored, gate))

            if not c.dispatchable or item.stable_frames < c.need or win.best is None:
                continue
            if win.ready_mono is None:
                win.ready_mono = now
            waited = now - win.ready_mono
            best = win.best
            if not best.passed and waited < self.cfg.timeout_sec:
                if not win.wait_logged:
                    win.wait_logged = True
                    logger.info(
                        f"[挑幀] {_label(c.task)} 穩定 {item.stable_frames} 幀最好的一幀{_why_not(best, gate)}，"
                        f"先不送，最多再等 {self.cfg.timeout_sec:g}s"
                    )
                continue
            tasks.append(self._make_task(c, win, gate, fno, waited, timed_out=not best.passed))

        self._wins = wins
        self.last_ms = 1000 * (time.perf_counter() - t0)
        return tasks

    @staticmethod
    def _make_task(c, win: _Window, gate: FrameGateCfg, fno: int, waited: float, timed_out: bool) -> dict:
        best = win.best
        task = dict(c.task)
        task["xywhr"] = best.xywhr          # 框跟裁切要是同一幀的
        task["bbox"] = best.bbox
        task["shot"] = best
        task["trace"] = dict(task.get("trace") or {})
        task["trace"]["quality"] = {
            "sharp": best.sharpness, "over": best.overexposed,
            "frames": win.frames, "lo": win.lo, "hi": win.hi, "seq": best.seq,
            # waited 也包含排隊等 OCR 空出來的時間；gated = 期間真的因為門檻擋過
            "waited": waited, "timed_out": timed_out, "gated": win.wait_logged,
            "why": _why_not(best, gate) if timed_out else "",
        }
        return task

    def dispatched(self, task: dict) -> None:
        """app.py 真的把這個 task 送進 OCR 之後呼叫：保底送出的寫 WARNING，並放掉累積的幀。"""
        q = (task.get("trace") or {}).get("quality") or {}
        if q.get("timed_out"):
            logger.warning(
                f"[挑幀] {_label(task)} 等了 {q['waited']:.1f}s 沒有一幀過門檻"
                f"（{q['frames']} 幀中最好的{q['why']}），保底送出最好的那幀"
            )
        for key, win in list(self._wins.items()):
            if win.best is task.get("shot"):
                del self._wins[key]
