"""
order_photo.py
==============
每筆訂單的照片組，讓客戶不用看影片就能看到每一單（設定見 config.py::OrderPhotoCfg）：

    1. 開始：傳票確認（TICKET_READY）時存，原始高清全幀（hd_to_album：同時送 app/cmd/order_image 進訂單相簿）
             full_screen/<時間>_No<單號>-start.jpg
             挑幀（logic/frame_quality.py）開著時，存的是開單那次 OCR 讀的那一幀（穩定期間最清晰的一幀，
             跟 OCR 讀的圖、debug_sheet 裡的傳票相同），<時間> 是那一幀拍下的時間。原本存的是解析完那一刻的
             當下畫面，比送 OCR 晚約 0.5 秒，手常又碰到傳票，拍到的傳票是糊的（2026-11-25 單號 519）。
             挑幀關閉時照舊存當下這一幀。檔名不變（Dashboard 那邊可能靠它認照片組）
    2. 最終：最終狀態那一刻的原始高清全幀（hd_to_album：同時送 app/cmd/order_image 進訂單相簿）
             full_screen/<時間>_No<單號>-final-<OK|NG|NGtoOK>.jpg
    3. 最終 UI：跟 2 同一刻，請 App 截一張 UI 畫面（ocr/v1/app/cmd/screenshot）
             指令帶 {"order_number": "<單號>", "start_time": "<CSV 的 start_time>"}；App 存在
             <日期>/screen_capture/，並上傳到 Dashboard 該筆訂單的相簿（上傳 API v1.4.0 訂單影像，
             以 店代號 + 單號 + start_time 對到當日 CSV 的訂單，所以 start_time 必須跟 CSV 逐字相同）。
             單號是空的（NA）送 {}：App 只存本機（upload: skipped）。舊版 App 不看這兩個欄位，行為不變。

「最終狀態那一刻」：
    OK / NGtoOK：訂單完成（TRAY_COMPLETED）後 completed_delay_ms 拍。收尾時餐點多半已經收走，
                 所以不等收尾（完成後還可能退回，見下）。延後是因為 App 收到狀態後要一點時間
                 重畫，馬上截會截到切換中的畫面（2026-11-09 實測：0 ms 截到「OK」字樣但底色
                 還是紅的）。高清圖也在同一刻存，兩張才是同一個畫面。
    NG：         要到收尾（護貝板露出 / 傳票離開 / 超時）才知道，收尾當下拍。收尾會馬上發重置
                 事件讓 App 清畫面，所以送出截圖指令後用 MqttBus.hold_publishes 把那些事件延後
                 hold_events_ms 才發。
    完成後又退回未完成：唯一的路徑是同一筆訂單的另一張紙（例如 50 完成後才放上 50-01）在完成之後才
                 合併進來、加了品項（readers/candidates.py::merge_into_order）。還沒拍的最終照取消、已拍的留著；
                 之後再完成會再拍一次（高清、UI、order_image 各一張，檔名時間不同）；最後是 NG 就在收尾拍。

NG pop-up UI 截圖（wrong_item_screenshot）：某個錯誤品名「同時在畫面上」的最高張數（Tray.wrong_counts，
    CSV 的 wrong_item 同一個數字）往上加時，App 會跳錯誤 pop-up，wrong_item_delay_ms 後請 App 截一次 UI，
    指令跟最終照相同（帶單號 + start_time，上傳到同一筆訂單的相簿）。只截 UI、不另存高清（錯誤貼紙送
    OCR 那一幀已經存成 _sticker.jpg）。同一張貼紙被遮住再出現、被移動，張數不會加，不會重複截；Unknown
    不算。還沒截就收尾的不截（最終照拍到同一個狀態）。
    每筆訂單 UI 截圖最多 max_ui_screenshots 張（預設 11），最後 1 張保留給最終照，所以 NG pop-up 最多 10 張。
    同一筆訂單連續送 App 不會擋（舊版 App 的「同一筆 3 秒內 throttled」已拿掉）。

高清圖跟其他 full_screen 圖一樣，凌晨由 aibox_uploader 上傳；hd_to_album 開著時，存好當下也送
ocr/v1/app/cmd/order_image {"order_number", "start_time", "path"（絕對路徑）, "captured_at"（從檔名換算）,
"phase": "start"|"final"}，App 讀檔、傳進 Dashboard 該筆訂單的相簿（跟 UI 截圖同一個上傳佇列；App 只讀不刪，
會自己等檔案寫完）。單號是空的不送；"000"（讀到傳票但沒有單號）照送，跟 CSV 一致。不受 ui_screenshot 影響。
App 的回報 ocr/v1/app/events/order_image（queued / uploaded / upload_deferred / upload_rejected / rejected /
duplicate / disabled）只記 log。

時間差：App 收到指令約 40 ms 就截圖（2026-11-09 實驗機實測）；UI 裡的串流畫面本身還比
相機晚一點。log 的 [訂單照片] 照片組那行 = App 截圖檔名的時間 − 高清圖的取像時間。

App 的回報（ocr/v1/app/events/screenshot）新版會帶回 order_number / start_time（字串），用它們配對；
舊版 App 沒帶，退回照送出順序配對。同一筆訂單可以有好幾個請求同時在等（App 不去重：完成 → 退回 →
再完成、NG pop-up 都各截一張），取最舊的那筆 —— App 照收到的順序截，先送的先回。App 一律排隊依序截，
只有等待佇列排滿 8 個才回 throttled，log 會記下來，高清圖照存。uploaded / upload_deferred /
upload_rejected 只記 log，不影響配對（App 重啟後補傳的圖不會再回報，不要等 uploaded 才做事）。

全部在主迴圈執行緒呼叫（LogicEngine），只有 _on_screenshot_event 在 MQTT 執行緒。
"""

from __future__ import annotations

import re
import threading
import time
from collections import deque
from pathlib import Path
from typing import Callable, Optional

from loguru import logger

_SHOT_TS_RE = re.compile(r"screenshot_(\d{8})_(\d{6})_(\d{3})\.")
# full_screen 檔名開頭 = 那張圖的取像時間（utils/frame_writer.py::frame_filename）
_HD_TS_RE = re.compile(r"(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})_(\d{3})")


def _clock(t: float) -> str:
    return time.strftime("%H:%M:%S", time.localtime(t)) + f".{int(t * 1000) % 1000:03d}"


def _name(path: Optional[str]) -> Optional[str]:
    """完整路徑 -> 檔名（log 用）"""
    return Path(path).name if path else None


def _shot_time(path: str) -> Optional[float]:
    """App 截圖檔名 screenshot_YYYYMMDD_HHMMSS_mmm.png 裡的時間（本機時間）"""
    m = _SHOT_TS_RE.search(path or "")
    if not m:
        return None
    try:
        base = time.mktime(time.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S"))
    except ValueError:
        return None
    return base + int(m.group(3)) / 1000.0


class OrderPhoto:
    """save_hd(tag, frame=None, detections=None, ts=None) -> 存下的完整路徑（None = 寫檔佇列滿了沒存；不給 frame = 當下這一幀，
    ts = 那一幀的取像時間）；
    frame_time() -> 目前這一幀的取像時間"""

    PENDING_SEC = 15.0   # 送出後多久沒收到 App 回報就不等了

    def __init__(self, cfg, bus, save_hd: Callable[..., Optional[str]], frame_time: Callable[[], float]):
        self.cfg = cfg
        self.bus = bus
        self.save_hd = save_hd
        self.frame_time = frame_time
        self._replies: deque = deque()     # 等 App 回報的截圖請求（照送出順序）
        self._lock = threading.Lock()
        self._scheduled: dict = {}         # tray_id -> 完成後排定要拍的那一組
        self._wrong_pending: dict = {}     # tray_id -> 錯誤品項增加後排定要截的 NG pop-up UI 圖
        self._ui_used: dict = {}           # tray_id -> {"start_time", "n"}：這筆訂單已請 App 截了幾張 UI
        if cfg.enabled:
            if cfg.ui_screenshot:
                bus.subscribe("app/events/screenshot", self._on_screenshot_event)
            if cfg.hd_to_album:
                bus.subscribe("app/events/order_image", self._on_order_image_event)
            logger.info(
                f"[訂單照片] 已啟用：傳票確認存一張高清；OK / NGtoOK 完成後 {cfg.completed_delay_ms} ms、"
                f"NG 收尾時各存一張高清"
                + (f"並請 App 截 UI（收尾時重置事件延後 {cfg.hold_events_ms} ms）" if cfg.ui_screenshot else "")
                + (f"；錯誤品項張數增加後 {cfg.wrong_item_delay_ms} ms 截 NG pop-up UI"
                   if cfg.ui_screenshot and cfg.wrong_item_screenshot else "")
                + (f"；每筆訂單 UI 截圖最多 {cfg.max_ui_screenshots} 張（最後 1 張留給最終照）"
                   if cfg.ui_screenshot and cfg.max_ui_screenshots > 0 else "")
                + ("；開始 / 最終高清圖送 App 傳進訂單相簿" if cfg.hd_to_album else "")
            )

    @staticmethod
    def _tag(order_number, *parts) -> str:
        return "-".join([f"No{order_number or 'NA'}", *parts])

    # ---------- LogicEngine 呼叫 ----------
    def on_start(self, tray_id: str, order_number, ocr_frame: Optional[tuple] = None,
                 start_time: str = "") -> None:
        """ocr_frame = (全幀, 偵測結果, 取像時間)：開單那次 OCR 讀的那一幀（挑幀挑中的最清晰幀）。
        有就存它（檔名是它拍下的時間），沒有（挑幀關閉）就存當下這一幀。
        start_time = tray.start_time_str（開單時設好，= 之後 CSV 的 start_time），送進訂單相簿用。"""
        if not self.cfg.enabled:
            return
        tag = self._tag(order_number, "start")
        if ocr_frame is not None:
            frame, detections, ts = ocr_frame
            path, which = self.save_hd(tag, frame=frame, detections=detections, ts=ts), "OCR 讀的那一幀"
        else:
            path, which = self.save_hd(tag), "傳票確認當下"
        logger.info(f"[訂單照片] tray={tray_id} 單號={order_number} 開始：高清 "
                    f"{_name(path) or '（寫檔佇列滿，沒存到）'}（{which}）")
        self._send_hd(order_number, start_time, path, "start")

    def on_completed(self, tray_id: str, order_number, status: str, start_time: str = "") -> None:
        """訂單剛完成（OK / NGtoOK）：completed_delay_ms 後由 tick() 拍。
        start_time = tray.start_time_str（之後寫進 CSV 的 start_time）"""
        if not self.cfg.enabled:
            return
        due = time.monotonic() + self.cfg.completed_delay_ms / 1000.0
        self._scheduled[tray_id] = {"order": order_number, "status": status, "due": due,
                                    "start_time": start_time}

    def on_wrong_item(self, tray_id: str, order_number, start_time: str, grown) -> None:
        """某個錯誤品項的最高張數往上加了（grown = [(品名, 新張數), ...]，LogicEngine._check_wrong_item_photos）：
        wrong_item_delay_ms 後請 App 截一次 UI（App 這時跳錯誤 pop-up）。只截 UI、不存高清。
        還沒截之前同一筆訂單又有錯誤品項增加，併成同一張。"""
        cfg = self.cfg
        if not (cfg.enabled and cfg.ui_screenshot and cfg.wrong_item_screenshot):
            return
        p = self._wrong_pending.get(tray_id)
        if p is not None and p["start_time"] == start_time:
            p["items"].extend(grown)
            return
        self._wrong_pending[tray_id] = {"order": order_number, "start_time": start_time, "items": list(grown),
                                        "due": time.monotonic() + cfg.wrong_item_delay_ms / 1000.0}

    def cancel(self, tray_id: str, reason: str) -> None:
        """這筆訂單還沒拍的照片全部取消（最終照、NG pop-up 截圖），截圖張數歸零。
        App reset / 切換模式由 LogicEngine._end_open_orders 當下呼叫"""
        self._cancel_final(tray_id, reason)
        p = self._wrong_pending.pop(tray_id, None)
        if p is not None:
            logger.info(f"[訂單照片] tray={tray_id} 單號={p['order']} {reason}，取消還沒截的 NG pop-up UI 截圖")
        self._ui_used.pop(tray_id, None)

    def _cancel_final(self, tray_id: str, reason: str) -> None:
        s = self._scheduled.pop(tray_id, None)
        if s is not None:
            logger.info(f"[訂單照片] tray={tray_id} 單號={s['order']} {reason}，取消排定的最終照")

    def on_reverted(self, tray_id: str) -> None:
        """每幀對沒完成的 tray 呼叫：完成後又退回未完成，還沒拍的最終照取消（NG pop-up 截圖不動）"""
        self._cancel_final(tray_id, "完成後又退回未完成")

    def prune(self, active_tray_ids) -> None:
        """tray 已經不存在的排程取消"""
        gone = (set(self._scheduled) | set(self._wrong_pending) | set(self._ui_used)) - set(active_tray_ids)
        for tray_id in gone:
            self.cancel(tray_id, "tray 已不存在")

    def tick(self) -> None:
        """每幀呼叫：排定的時間到了就拍"""
        if not self._scheduled and not self._wrong_pending:
            return
        now = time.monotonic()
        for tray_id in [t for t, p in self._wrong_pending.items() if p["due"] <= now]:
            self._shoot_wrong(tray_id, self._wrong_pending.pop(tray_id))
        for tray_id in [t for t, s in self._scheduled.items() if s["due"] <= now]:
            s = self._scheduled.pop(tray_id)
            self._shoot(tray_id, s["order"], s["status"], hold=False, start_time=s.get("start_time", ""))

    def on_close(self, tray_id: str, order_number, status: str, completed_shot: bool,
                 start_time: str = "") -> None:
        """訂單收尾，要在重置事件發出之前呼叫。

        completed_shot = 完成時已經排定 / 拍過最終照（OK / NGtoOK）。排定了還沒拍的（完成後馬上收尾）
        現在拍；NG，或沒在完成時拍到的，收尾當下拍。start_time = 剛寫進 CSV 的 start_time。
        還沒截的 NG pop-up 截圖不截了（收尾的最終照會拍到同一個狀態）。
        """
        if not self.cfg.enabled:
            return
        p = self._wrong_pending.pop(tray_id, None)
        if p is not None:
            logger.info(f"[訂單照片] tray={tray_id} 單號={p['order']} 收尾，還沒截的 NG pop-up UI 截圖由最終照取代")
        s = self._scheduled.pop(tray_id, None)
        if s is not None:
            self._shoot(tray_id, s["order"], s["status"], hold=True, start_time=s.get("start_time", ""))
        elif status == "NG" or not completed_shot:
            self._shoot(tray_id, order_number, status, hold=True, start_time=start_time)
        self._ui_used.pop(tray_id, None)

    # ---------- 內部 ----------
    def _take_ui_quota(self, tray_id: str, start_time: str, final: bool) -> Optional[int]:
        """這筆訂單還能不能再請 App 截一張 UI：能就記一張、回傳這是第幾張；不能回 None。
        max_ui_screenshots 張裡保留最後 1 張給最終照，NG pop-up 最多 max - 1 張。0 = 不限。"""
        rec = self._ui_used.get(tray_id)
        if rec is None or rec["start_time"] != start_time:      # 新的一筆訂單
            rec = self._ui_used[tray_id] = {"start_time": start_time, "n": 0}
        limit = self.cfg.max_ui_screenshots
        if limit > 0 and rec["n"] >= (limit if final else limit - 1):
            return None
        rec["n"] += 1
        return rec["n"]

    def _shoot_wrong(self, tray_id: str, p: dict) -> None:
        """NG pop-up 那一刻的 UI 截圖（只截 UI）"""
        items = "、".join(f"{name}×{count}" for name, count in p["items"])
        head = f"[訂單照片] tray={tray_id} 單號={p['order']} NG pop-up（錯誤品項 {items}）"
        nth = self._take_ui_quota(tray_id, p["start_time"], final=False)
        if nth is None:
            logger.info(f"{head}：這筆訂單的 NG pop-up 截圖已達上限 {self.cfg.max_ui_screenshots - 1} 張，不截")
            return
        self._send_ui(f"{head} UI 第 {nth} 張", p["order"], "NG彈窗", None, self.frame_time(), p["start_time"],
                      hold=False)

    def _shoot(self, tray_id: str, order_number, status: str, hold: bool, start_time: str = "") -> None:
        t_frame = self.frame_time()
        path = self.save_hd(self._tag(order_number, "final", status))
        name = _name(path)
        head = f"[訂單照片] tray={tray_id} 單號={order_number} {status} 最終"
        self._send_hd(order_number, start_time, path, "final")
        if not self.cfg.ui_screenshot:
            logger.info(f"{head}：高清 {name}")
            return
        nth = self._take_ui_quota(tray_id, start_time, final=True)
        if nth is None:
            logger.warning(f"{head}：高清 {name}；這筆訂單的 UI 截圖已達上限 {self.cfg.max_ui_screenshots} 張，"
                           f"不再請 App 截")
            return
        self._send_ui(f"{head}：高清 {name}（取像 {_clock(t_frame)}），UI 第 {nth} 張", order_number, status, name,
                      t_frame, start_time, hold=hold)

    def _send_ui(self, head: str, order_number, status: str, hd: Optional[str], t_frame: float,
                 start_time: str, hold: bool) -> None:
        """送 app/cmd/screenshot，記下等 App 回報的請求。hd = 同一刻的高清圖檔名（NG pop-up 沒有 = None）"""
        now = time.time()
        with self._lock:
            while self._replies and now - self._replies[0]["sent"] > self.PENDING_SEC:
                old = self._replies.popleft()
                logger.warning(f"[訂單照片] 單號={old['order']} 的 UI 截圖 {self.PENDING_SEC:.0f}s 內沒收到 App 回報")
            self._replies.append({"order": order_number, "status": status, "hd": hd,
                                  "frame": t_frame, "sent": now, "start_time": start_time or ""})
        # 單號是空的（NA）就兩個都不帶：App 只存本機、不上傳。start_time 原樣送（不重新產生、不加毫秒）
        payload = ({"order_number": str(order_number), "start_time": start_time}
                   if order_number and start_time else {})
        self.bus.publish_app_cmd("screenshot", payload)
        if hold:
            self.bus.hold_publishes(self.cfg.hold_events_ms / 1000.0)
        logger.info(f"{head}，已請 App 截 UI（{_clock(now)}）payload={payload}")

    def _send_hd(self, order_number, start_time: str, path: Optional[str], phase: str) -> None:
        """高清圖存好後請 App 傳進訂單相簿（app/cmd/order_image）。不經過 hold_publishes，一定馬上送。
        單號是空的、沒有 start_time、寫檔佇列滿了沒存到（path None）就不送。不必等檔案寫完：App 會自己等。"""
        if not (self.cfg.hd_to_album and order_number and start_time and path):
            return
        payload = {"order_number": str(order_number), "start_time": start_time, "path": path, "phase": phase}
        m = _HD_TS_RE.match(Path(path).name)
        if m:   # 檔名開頭就是那張圖的取像時間，換算成 YYYY-MM-DDTHH:mm:ss.sss（毫秒三位、不帶時區）
            payload["captured_at"] = "{}-{}-{}T{}:{}:{}.{}".format(*m.groups())
        try:
            self.bus.publish_app_cmd("order_image", payload)
        except Exception as e:
            logger.warning(f"[訂單照片] 單號={order_number} {phase} 高清送訂單相簿失敗（略過）: {e!r}")
            return
        logger.info(f"[訂單照片] 單號={order_number} {phase} 高清送訂單相簿 payload={payload}")

    def _on_order_image_event(self, payload: dict) -> None:
        """MQTT 執行緒：App 上傳高清圖進訂單相簿的回報。只記 log，不影響任何流程。"""
        if not isinstance(payload, dict):
            return
        status = str(payload.get("status") or "")
        who = (f"單號={payload.get('order_number', '')} {payload.get('phase', '')} "
               f"{_name(str(payload.get('path') or '')) or ''}")
        reason = payload.get("reason", "")
        if status == "uploaded":
            logger.info(f"[訂單照片] {who} 高清已上傳到訂單相簿（相簿共 {payload.get('album_count')} 張）")
        elif status in ("upload_rejected", "rejected"):
            logger.warning(f"[訂單照片] {who} 高清進訂單相簿被拒（{status}）：{reason}")
        else:
            logger.debug(f"[訂單照片] {who} 高清進訂單相簿 {status} {reason}")

    def _take_reply(self, order, start_time) -> Optional[dict]:
        """取出對應的截圖請求。App 帶回 order_number 時從最舊的往後找單號與 start_time 都相同的第一筆
        （字串比較；同一筆訂單可能有好幾個在等，App 照收到的順序截，所以先送的先回）；
        找不到、或舊版 App 沒帶，照舊取最前面那筆。呼叫端要持有 self._lock。"""
        if not self._replies:
            return None
        if order is not None:
            o, st = str(order).strip(), str(start_time or "").strip()
            for i, r in enumerate(self._replies):
                if str(r["order"] or "").strip() == o and str(r.get("start_time") or "").strip() == st:
                    del self._replies[i]
                    return r
        return self._replies.popleft()

    def _on_screenshot_event(self, payload: dict) -> None:
        """MQTT 執行緒：App 的截圖回報。saved / failed / throttled 取出對應的請求；
        uploaded / upload_deferred / upload_rejected 只記 log、不影響配對。"""
        if not isinstance(payload, dict):
            return
        status = str(payload.get("status") or "")
        order = payload.get("order_number")
        reason = str(payload.get("reason") or "")
        who = f"單號={order} start={payload.get('start_time', '')}" if order is not None else "（沒帶單號）"
        if status == "uploaded":
            logger.info(f"[訂單照片] {who} UI 截圖已上傳到訂單相簿（相簿共 {payload.get('album_count')} 張）")
            return
        if status == "upload_deferred":
            logger.info(f"[訂單照片] {who} UI 截圖上傳暫時失敗，App 會自動重傳 {reason}")
            return
        if status == "upload_rejected":
            logger.warning(f"[訂單照片] {who} UI 截圖上傳被拒（不會再傳）：{reason} {payload}")
            return
        if status not in ("saved", "failed", "throttled"):
            return
        with self._lock:
            req = self._take_reply(order, payload.get("start_time"))
        if req is None:
            return   # 不是我們送的（例如有人手動送了截圖指令）
        head = f"[訂單照片] 單號={req['order']} {req['status']}"
        if status != "saved":
            logger.warning(f"{head} App 沒有截圖（{status}{'：' + reason if reason else ''}）"
                           + (f"；高清 {req['hd']} 照常存了" if req["hd"] else ""))
            return
        path = str(payload.get("path") or "")
        upload = str(payload.get("upload") or "")
        t_shot = _shot_time(path)
        ref = "高清" if req["hd"] else "觸發那一幀"
        gap = f"，UI 比{ref}晚 {1000 * (t_shot - req['frame']):.0f} ms" if t_shot else ""
        what = f"照片組：高清 {req['hd']}、UI {path}" if req["hd"] else f"UI {path}"
        logger.info(f"{head} {what}{gap}" + (f"，上傳 {upload}" if upload else ""))
        if upload == "rejected":
            logger.warning(f"{head} App 不上傳這張 UI 截圖（訂單資訊不合規格）：{reason}")
