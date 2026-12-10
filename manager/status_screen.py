"""
status_screen.py
================
開機等待與硬體異常時，在串流畫面上讓使用者看到「系統在等什麼」。

問題背景（2026-11 demo）
-----------------------
MJPEG 串流原本要到 StreamManager.__init__ 的最後才建起來，可是開機的兩個
等待都在它之前：
  - main() 一開始等校時（clock_guard；目前 timeout_sec=0 不等，改回 35 就會在畫面上倒數）
  - TaskContext.load_task 載入 DLA 模型；APU 沒起來時 dla_guard 會倒數重開機，
    重開到上限後 app 直接結束、service 每秒重啟
這段期間串流不存在，App 畫面全黑，使用者以為是相機壞了。

所以 main() 一開始就建 streamer（StatusScreen 包著它），等待期間推狀態卡，
StreamManager 建好後沿用同一個 streamer 接著推相機畫面。

畫面文字一律英文：使用者不一定看得懂中文，log 仍照常寫中文。
cv2.putText 只畫得了 ASCII，所以這裡的字串不能放中文或全形符號。
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np
from loguru import logger

from stream_vision.streamer import Mjpeg_Streamer

DEFAULT_PORT = 9527
DEFAULT_SIZE = (1280, 960)

# BGR
RED = (40, 40, 255)
YELLOW = (60, 220, 255)
WHITE = (235, 235, 235)
GREY = (150, 150, 150)
# 提醒（不是錯誤）用的配色：白字墊藍底。2026-12-03 客戶說紅字看起來像系統嚴重錯誤，
# 時間未校正其實只是還沒連上網路，改成不嚇人的提醒色。APU / 模型載入失敗仍用紅色
NOTICE_TEXT = (245, 245, 245)
NOTICE_BG = (120, 80, 35)       # 深藍
NOTICE_ACCENT = (235, 200, 120)  # 淡藍（開機卡片上的提醒字）

_FONT = cv2.FONT_HERSHEY_SIMPLEX

# 時間異常提示：主迴圈畫面正中央常駐，直到校時成功。
# App 顯示串流時會把畫面上下裁掉，所以所有提示都放在畫面中間，不放角落。
# 2026-12-03 依客戶要求改成簡單的一句（時間校不到通常是沒連上網路，店員看得懂、知道要做什麼）
CLOCK_WARNING_TEXT = "Please connect to the Wi-Fi."


@dataclass
class BootStreamSettings:
    """開機一開始（完整載入 config 之前）就要知道的串流設定。"""
    port: int = DEFAULT_PORT
    size: Tuple[int, int] = DEFAULT_SIZE
    # config.yaml 的 status_screen（2026-12-02 加開關；2026-12-03 討論最終版：先不使用，程式與 repo config.yaml
    # 都關，不寫這段 = 兩個都關。文字 / 配色已照客戶意見改好，要用時改 true）
    #   enabled        開機等待 / 模型載入 / APU 重開倒數 / 載入失敗 的狀態畫面。
    #                  關掉 = 舊行為：StreamManager 建好之前沒有串流（App 黑畫面），載入失敗直接結束
    #   clock_warning  主迴圈畫面正中央的時間未校正提示（Please connect to the Wi-Fi.）
    enabled: bool = False
    clock_warning: bool = False


def read_stream_settings(base_dir, explicit_profile: Optional[str] = None) -> BootStreamSettings:
    """在完整載入 config 之前，先讀出串流的 port、畫面大小與狀態畫面開關。

    這時候還沒校時、也還沒載模型，只輕量讀品牌 config.yaml 的 runtime.stream 與 status_screen；
    讀不到就用預設值 —— 狀態畫面出不來不能擋住開機。status_screen 整段不寫 = 兩個都關。
    """
    out = BootStreamSettings()
    try:
        from profile_config import select_profile, _read_yaml
        _, path = select_profile(Path(base_dir), explicit_profile)
        raw = _read_yaml(path)
        stream = (raw.get("runtime") or {}).get("stream") or {}
        out.port = int(stream.get("port", DEFAULT_PORT))
        w, h = stream.get("stream_size") or DEFAULT_SIZE
        out.size = (int(w), int(h))
        sc = raw.get("status_screen") or {}
        out.enabled = bool(sc.get("enabled", False))
        out.clock_warning = bool(sc.get("clock_warning", False))
    except Exception as e:
        logger.warning(f"[狀態畫面] 讀不到串流設定，用預設 port={out.port} size={out.size}、狀態畫面關閉：{e}")
    return out


class StatusScreen:
    """開機階段的串流：建 streamer、推狀態卡，之後把 streamer 交給 StreamManager。"""

    def __init__(self, port: int, size: Tuple[int, int], enabled: bool = False):
        """enabled=False（config.yaml status_screen.enabled）：不建串流，show() 什麼都不做，
        StreamManager 自己建 streamer（舊行為）。"""
        self.size = (int(size[0]), int(size[1]))
        self.streamer: Optional[Mjpeg_Streamer] = None
        self.enabled = bool(enabled)
        if not self.enabled:
            logger.info("[狀態畫面] config.yaml status_screen.enabled=false：開機等待與異常時不推狀態畫面")
            return
        try:
            self.streamer = Mjpeg_Streamer(route='/meal', port=port, size=self.size, quality=40)
            self.streamer.start()
        except Exception as e:
            logger.error(f"[狀態畫面] 串流啟動失敗，等待期間不會有畫面：{e}")
            self.streamer = None

    def show(self, title: str, lines: Sequence[str] = (), *, title_color=WHITE,
             highlight: Optional[str] = None, highlight_color=YELLOW) -> None:
        """推一張狀態卡：置中標題 + 說明；highlight 是標題下方的大字（倒數用黃色、提醒用 NOTICE_ACCENT）。"""
        if self.streamer is None:
            return
        try:
            self.streamer.push_frame(render_card(self.size, title, lines, title_color, highlight,
                                                 highlight_color))
        except Exception as e:
            logger.debug(f"[狀態畫面] 推畫面失敗：{e}")

    def release(self) -> Optional[Mjpeg_Streamer]:
        """把 streamer 交出去（給 StreamManager 接著用），自己不再持有。"""
        s, self.streamer = self.streamer, None
        return s

    def stop(self) -> None:
        if self.streamer is not None:
            try:
                self.streamer.stop()
            except BaseException as e:   # uvicorn 關閉時可能丟 GracefulExit
                logger.debug(f"[狀態畫面] 停止串流：{e}")
            self.streamer = None


# ---------------------------------------------------------------------------
# 繪圖
# ---------------------------------------------------------------------------

def _fit_scale(text: str, max_w: int, scale: float, thickness: int) -> float:
    """字太長時縮小到 max_w 以內。"""
    (tw, _), _ = cv2.getTextSize(text, _FONT, scale, thickness)
    if tw > max_w > 0:
        scale *= max_w / tw
    return scale


def render_card(size: Tuple[int, int], title: str, lines: Sequence[str] = (),
                title_color=WHITE, highlight: Optional[str] = None,
                highlight_color=YELLOW) -> np.ndarray:
    w, h = size
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:] = (24, 24, 24)
    unit = w / 1280.0          # 以 1280 寬為基準縮放字級

    rows = [(title, 1.6 * unit, max(2, int(3 * unit)), title_color)]
    if highlight:
        rows.append((highlight, 1.3 * unit, max(2, int(3 * unit)), highlight_color))
    rows += [(t, 0.95 * unit, max(1, int(2 * unit)), WHITE if i == 0 else GREY) for i, t in enumerate(lines)]

    fitted = []
    for text, scale, th, color in rows:
        scale = _fit_scale(text, int(w * 0.9), scale, th)
        (tw, tht), _ = cv2.getTextSize(text, _FONT, scale, th)
        fitted.append((text, scale, th, color, tw, tht))

    gap = int(28 * unit)
    total = sum(r[5] for r in fitted) + gap * (len(fitted) - 1) + (gap if len(fitted) > 1 else 0)
    y = (h - total) // 2
    for i, (text, scale, th, color, tw, tht) in enumerate(fitted):
        y += tht
        cv2.putText(img, text, ((w - tw) // 2, y), _FONT, scale, color, th, cv2.LINE_AA)
        y += gap + (gap if i == 0 else 0)   # 標題下面多空一點
    return img


def draw_center_warning(img: np.ndarray, text: str) -> np.ndarray:
    """畫面正中央一行提醒：白字墊半透明深藍底（相機畫面亮的時候也看得清楚）。直接畫在 img 上。

    放正中央是因為 App 顯示串流時會把畫面上下裁掉，角落與底邊的字會被切掉。
    配色刻意不用紅色（2026-12-03 客戶：紅字看起來像系統嚴重錯誤）。"""
    h, w = img.shape[:2]
    unit = w / 1280.0
    th = max(2, int(2.5 * unit))
    scale = _fit_scale(text, int(w * 0.8), 1.1 * unit, th)
    (tw, tht), base = cv2.getTextSize(text, _FONT, scale, th)
    pad_x, pad_y = int(32 * unit), int(18 * unit)
    x0 = (w - tw) // 2 - pad_x
    y0 = (h - tht - base) // 2 - pad_y
    x1, y1 = x0 + tw + 2 * pad_x, y0 + tht + base + 2 * pad_y
    roi = img[max(0, y0):y1, max(0, x0):x1]
    if roi.size:
        bg = np.empty_like(roi)
        bg[:] = NOTICE_BG
        cv2.addWeighted(roi, 0.2, bg, 0.8, 0, dst=roi)
    cv2.putText(img, text, (x0 + pad_x, y1 - pad_y - base), _FONT, scale, NOTICE_TEXT, th, cv2.LINE_AA)
    return img
