"""串流疊圖用的畫布：先把相機全幀縮成要輸出的大小，再用「全幀座標」在上面畫。

以前是在 4024×3036 的原圖上 copy 一份、畫完所有框與字，最後才縮成 stream_size（1280×960）
送出去：一張 36 MB 的 copy 約 7 ms，16 個物件的框和字在原圖上畫又要 13 ms，
畫上去的細節縮圖後大多看不到。現在一開始就縮（本來最後就要縮，這一步不是多出來的），
偵測框 / ROI / OCR 框照樣給全幀座標，由這裡換算成畫布座標；線寬與字級跟著縮放，
看起來跟以前「大圖畫完再縮」差不多。設定模式要原始解析度看對焦，size 給 None 就是 1:1。

相機的 frame 不能被畫到（挑幀會留著它、之後切 OCR 與存 full_screen），
所以不縮的時候也是 copy 一份再畫。
"""
from __future__ import annotations

import math
from typing import Iterable, Optional, Sequence, Tuple

import cv2
import numpy as np

_FONT = cv2.FONT_HERSHEY_SIMPLEX


class Canvas:
    def __init__(self, frame: np.ndarray, size: Optional[Sequence[int]] = None,
                 scaled: Optional[np.ndarray] = None):
        """size = (寬, 高)；None 或跟 frame 一樣大 = 不縮（copy 一份）。

        scaled：同一張 frame 已經縮好的圖（主迴圈給錄影用的 record_frame）。大小剛好等於 size
        就 copy 它來畫，省掉再從 4K 縮一次（G720 約 4～6 ms；copy 1280×960 不到 1 ms）。
        一定要 copy：錄影的 pre-roll 緩衝還留著同一張圖。大小不同（設定模式、接深度相機）就不用它。"""
        h, w = frame.shape[:2]
        if size is None or (int(size[0]), int(size[1])) == (w, h):
            self.img = frame.copy()
            self.sx = self.sy = 1.0
        else:
            if scaled is not None and scaled.shape[:2] == (int(size[1]), int(size[0])):
                self.img = scaled.copy()
            else:
                self.img = cv2.resize(frame, (int(size[0]), int(size[1])))
            self.sx = size[0] / w
            self.sy = size[1] / h
        # 線寬 / 字級用的縮放：長寬比例不同時（接深度相機時 RGB 只佔一半寬）取幾何平均
        self.s = math.sqrt(self.sx * self.sy)
        self.aa = cv2.LINE_AA if self.s < 1.0 else cv2.LINE_8

    # ---- 換算 ----
    def pts(self, points) -> np.ndarray:
        """全幀座標的點（任意形狀，最後一維是 x, y）→ 畫布上的 int32 (N, 2)"""
        p = np.asarray(points, dtype=np.float32).reshape(-1, 2)
        p = p * np.float32((self.sx, self.sy))
        return np.round(p).astype(np.int32)

    def xy(self, x: float, y: float) -> Tuple[int, int]:
        return int(round(x * self.sx)), int(round(y * self.sy))

    def th(self, thickness: float) -> int:
        return max(1, int(round(thickness * self.s)))

    def fs(self, font_scale: float) -> float:
        return font_scale * self.s

    # ---- 畫（參數都是全幀座標 / 全幀時的線寬字級）----
    def polylines(self, polys: Iterable, closed: bool, color, thickness: float) -> None:
        arrs = [self.pts(p).reshape(-1, 1, 2) for p in polys]
        if arrs:
            cv2.polylines(self.img, arrs, closed, color, self.th(thickness), self.aa)

    def line(self, p0, p1, color, thickness: float) -> None:
        cv2.line(self.img, self.xy(*p0), self.xy(*p1), color, self.th(thickness), self.aa)

    def text(self, label: str, org, font_scale: float, color, thickness: float,
             bg_color=None) -> None:
        """org = 全幀座標的文字左下角。bg_color 有給就先墊一塊底色（偵測框標籤用）"""
        x, y = self.xy(*org)
        # 字的線寬無條件捨去（框線是四捨五入）：縮到 1280 寬時字級約 0.32，線寬 2 的字糊成一團，
        # 1 才跟以前「大圖畫完再縮」看起來一樣；而且 LINE_AA 線寬 >1 的 putText 慢很多
        # （G720 實測一個標籤 0.225 ms vs 0.017 ms，16 個物件差 3.5 ms）
        fs, th = self.fs(font_scale), max(1, int(thickness * self.s))
        if bg_color is not None:
            (tw, tht), base = cv2.getTextSize(label, _FONT, fs, th)
            cv2.rectangle(self.img, (x, max(0, y - tht - base)), (x + tw, y), bg_color, -1)
            y -= base
        cv2.putText(self.img, label, (x, y), _FONT, fs, color, th, cv2.LINE_AA)
