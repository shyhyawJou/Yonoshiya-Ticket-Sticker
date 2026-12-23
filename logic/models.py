"""
models.py
=========
Tray 相關的資料結構。純資料容器，不含任何行為邏輯，
被 TrayTracker 與 TrayStateMachine 共用。
"""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, List, Optional, Dict

import numpy as np

from logic.geometry import ObbXYWHR, PolygonXYXY


class TrayState(Enum):
    WAITING_TICKET = auto()      # 1. 等待訂單放入並穩定
    CHECKING_TICKET = auto()     # 2. 訂單已穩定，正在跑 OCR
    WAITING_STICKERS = auto()    # 3. 訂單已解析，等待餐點(貼紙)放入並穩定
    CHECKING_STICKERS = auto()   # 4. 餐點貼紙已穩定，正在跑 OCR
    COMPLETED = auto()           # 5. 所有品項核對完成


@dataclass
class TrackedItem:
    bbox: PolygonXYXY
    xywhr: ObbXYWHR
    stable_frames: int = 0
    item_name: str = "unknown"
    is_ocr_busy: bool = False  # 標記這個物件是否正在跑 OCR
    is_checked: bool = False   # 標記這個貼紙是否已經核對成功，避免重複辨識
    is_missing: bool = False
    is_ticket_merged: bool = False   # 專給 ticket 候選用，標記「已經 OCR 過並處理完畢」，避免重複送 OCR
    is_wrong_item: bool = False
    has_notified_missing: bool = False # <--- 新增：避免重複發送 MQTT
    # 合併過的候選傳票離開畫面（TrayStateMachine.resolve_missing_extra_tickets）：訂單照算它，只是人不在桌上
    departed: bool = False
    missing_count: int = 0     # 連續沒被偵測到的幀數，過期後 TrayTracker 會將其從 tray.stickers 移除
    cls_name: str = None
    last_wrong_notify_ts: float = 0.0    # 心跳用:上次通知前端的實際時間戳
    ticket_contributed_display: List[dict] = field(default_factory=list)  # 這張候選ticket合併時貢獻的逐行清單
    # 這張票貢獻的組合假設（List[Counter]）。候選票離開時要把它的貢獻扣回去，
    # 所以假設必須記在「貢獻者」身上，而不是只存一份合併後的結果。
    contributed_combos: List[Counter] = field(default_factory=list)
    # 這張票貢獻的逐行顯示清單（[{"菜單名": 數量}]），離開時用物件身份扣回 expected_items_display
    contributed_display: List[dict] = field(default_factory=list)
    # 這張票展開時「貼了不報錯、但不算完成條件」的品項（換湯 optional 換掉的 みそ汁）。
    # 只有副票用得到：訂單結束時算「副票自己會不會完成」，多出來的這些不算多貼
    contributed_optional: Dict[str, int] = field(default_factory=dict)
    # 這張紙自己的完整單號（50、50-01…），合併/確認時寫入。同一筆訂單可能
    # 有好幾張紙（長單分頁、加點單），各自記，才分得出「是不是同一張」。
    order_number: Optional[str] = None
    parsed_items: Optional[List[tuple]] = None
    # 追蹤期間曾經跟哪些傳票（id()）在同一幀一起被偵測到。同號的票只有
    # 「同時出現過」才算另一張紙，否則就是已知那張被拿起來移動了。
    seen_with: set = field(default_factory=set)
    # 錯誤品項確認（stability.wrong_item_confirm）：這張貼紙連續幾次 OCR 沒有比對成功，
    # 每筆 ("WRONG", 品名) 或 ("UNKNOWN", 讀到的字)，只留最近 K 筆。比對成功就清空。
    wrong_reads: List[tuple] = field(default_factory=list)
    # 連續 K 次都讀不出菜名：只通知前端（Unknown:讀到的字）、畫面標紅，不擋訂單完成、不寫 CSV
    is_unknown_item: bool = False
    # 計時 log 用（[OCR#n ■] 那行的「本輪」）：開始追蹤的 monotonic 時間、
    # 上次送 OCR 之後因為移動而穩定幀數歸零幾次、已經送過幾次 OCR、
    # 上一輪 OCR 結果套用回來的時間（第 2 輪起的起點）
    first_seen_mono: float = field(default_factory=time.monotonic)
    still_resets: int = 0
    ocr_reads: int = 0
    last_result_mono: Optional[float] = None
    # 沙拉日期標籤（readers/date_label.py）：這張是日期標籤時，記讀到的「サラダ:26.8.8-16:27」
    date_label: Optional[str] = None
    # 副票比對用（readers/secondary.py）：這張貼紙辨識出的品名，不管主票判符合還是錯貼都記。
    # 主票判錯貼的貼紙對副票可能是對的，所以副票的計數不能用 confirmed_counts
    identified_name: Optional[str] = None
    # 副票（傳票）單號對不上主票、沒有拿來比對的原因，訂單結束那行 log 用
    secondary_note: Optional[str] = None
    # 讀不出內容的傳票（logic/readers/paper_retry.py）：大傳票連續幾次沒讀出有效內容
    # （小傳票用 Stub.attempts）；放棄時的位置與時間（None = 沒放棄）。放棄的紙留著追蹤、不再送 OCR，
    # 換 ROI 內別張讀；被挪動（離開放棄時的位置）再讀一次
    empty_reads: int = 0
    gave_up_bbox: Optional[PolygonXYXY] = None
    gave_up_mono: Optional[float] = None
    # 貼紙互換確認（readers/sticker.py::hold_for_swap_check）。幀號都是 Tray.frame_no。
    #   first_frame    開始追蹤的那一幀
    #   reassoc_frame  已核對 / 已判錯的貼紙最近一次「斷過再接回、或一幀跳很遠」才配上偵測框的那一幀（-1 = 沒有 / 已確認過）。
    #                  tracker 只看 IoU 配對，A 被快速放到 B 剛離開的位置時會直接接走 B 的身分，這一幀就是可疑的接回
    #   swap_verify    這張已核對的貼紙身分存疑，正在等重讀確認（swap_since = 開始等的那一幀，swap_tries = 讀不出字的次數）
    #   swap_hold      新框讀到跟它同名的那張已核對貼紙存疑：結果先不算、不再送 OCR，等那張確認完。存的是那張的 id()
    #                  （不存物件本身：dataclass 的 == 會比欄位，兩個物件互相指來指去會無限遞迴）
    first_frame: int = -1
    reassoc_frame: int = -1
    swap_verify: bool = False
    swap_since: int = -1
    swap_tries: int = 0
    swap_hold: Optional[int] = None


def note_seen_together(items: List[TrackedItem]) -> None:
    """同一幀一起被偵測到的物件互相記進 seen_with。一張紙同時只有一個框，所以「曾同時出現」
    = 確實是不同的紙；同名的從沒同時出現 = 同一張被移動（readers/sticker.py::_moved_here）。"""
    if len(items) < 2:
        return
    ids = {id(t) for t in items}
    for t in items:
        t.seen_with.update(ids - {id(t)})


@dataclass
class Stub:
    """客戶聯（small_order_ticket）一張紙的狀態封裝。

    一筆訂單的小傳票跟大傳票一樣分「主位」（Tray.stub）與候選（Tray.extra_stubs），
    候選的判斷規則跟大傳票的候選票相同（logic/readers/candidates.py）。追蹤狀態
    （位置、穩定幀數、單號、品項、貢獻的組合）都在 item 上，這裡只多放解析結果。
    """
    item: TrackedItem
    attempts: int = 0
    result: Any = None                        # StubParse（解析成功後鎖定）
    verification: Any = None                  # StubVerification（與主票交叉比對結果）
    ocr_res: list = field(default_factory=list)
    order_json: Optional[dict] = None         # 標準客戶聯 JSON 結構
    fallback_rects: list = field(default_factory=list)  # CV 補救數量框座標 [(x0, y0, x1, y1), ...]
    pos_rescued: list = field(default_factory=list)     # POS 由重讀那一塊決定的四邊形 [[[x, y] × 4], ...]（疊圖洋紅）


@dataclass
class Tray:
    id: str
    rect: PolygonXYXY
    xywhr: ObbXYWHR
    ticket_crop: np.ndarray
    state: TrayState = TrayState.WAITING_TICKET
    order_number: int = None
    start_time_str: str = ''

    missing_count: int = 0
    drift_count: int = 0

    expected_items: List[str] = field(default_factory=list) # ['菜單名']
    expected_items_display: List[dict] = field(default_factory=list)  # 逐行顯示清單 [{"菜單名": 數量}]
    # 這筆訂單可能的「貼紙組合」假設，每個元素是一份 {菜單名: 需要幾份} 需求表。
    # 同一個傳票名稱在 menus_mapping.yaml 可能有多列（不同 POS 代碼對到不同
    # 組合），而傳票上讀不到 POS 代碼，所以哪一版為真是不可知的 —— 全部當成
    # 活著的假設，任一份被滿足就算完成（見 OrderRequirements.is_order_satisfied）。
    # expected_items 則是這些假設的聯集，負責「這個品項算不算屬於本訂單」。
    expected_combos: List[Counter] = field(default_factory=list)
    # {其他寫法: 主變體寫法}。同一個傳票名稱有多種「純異寫」的貼紙組合時
    # （牛丼小 / 牛丼小盛），對外一律回報主變體那一種，前端才不會收到它沒在
    # TICKET_READY 列出來的品名。比對仍吃 expected_items（含所有寫法）。
    report_alias: Dict[str, str] = field(default_factory=dict)
    # {菜單名: 份數}：在 expected_items 裡（貼了不報錯），但不在顯示清單、不算完成條件的品項。
    # 換湯 show_removed: optional 時被換掉的 みそ汁。ITEM_CHECKED 只報到顯示清單的份數
    # （OrderRequirements.report_checked_items），舊 App 才不會收到清單上沒有的品名。
    optional_items: Dict[str, int] = field(default_factory=dict)
    checked_items: List[str] = field(default_factory=list) # 目前 tracker 還看得到，而且已經成功確認身份的實體餐點
    locked_items: Dict[str, int] = field(default_factory=dict)  # confirmed 達到 expected 後的品項
    confirmed_counts: Dict[str, int] = field(default_factory=dict) # 已經向前端確認過的歷史最高數量，只增不減
    # 每張辨識出品名的貼紙「同時在畫面上的份數」歷史最高值，不管主票要不要（副票比對用，
    # readers/secondary.py::note_identified）。跟 confirmed_counts 同一種算法，但不封頂、含錯貼
    identified_counts: Dict[str, int] = field(default_factory=dict)
    # 上一次 [副票][傳票比對] 寫出的內容，內容沒變就不重複寫（StubReader.verify_cross）
    secondary_cross_sig: str = ""

    ever_had_wrong_item: bool = False
    # {錯誤品名: 張數}：錯誤品項「同時在畫面上」的歷史最高張數，只增不減（CSV 的 wrong_item）。
    # 跟 confirmed_counts 同一種算法：同一張貼紙被手遮住、tracker 丟掉舊框再建新框重新成立，
    # 或被移動，都不會多算（以前每次成立記一筆，遮擋幾次就加幾次）。
    # 見 readers/sticker.py::StickerReader._note_wrong
    wrong_counts: Dict[str, int] = field(default_factory=dict)

    ticket: Optional[TrackedItem] = None
    extra_tickets: List[TrackedItem] = field(default_factory=list)  # 疑似「同單號第二張」的候選 ticket
    stickers: List[TrackedItem] = field(default_factory=list)

    pending_stickers: List[dict] = field(default_factory=list)
    # tracker 每處理一幀 +1（SingleOrderTracker.update_ticket_and_stickers），貼紙互換確認用的幀號
    frame_no: int = 0

    # ticket mat 相關參數
    ticket_mat_stable_frames: int = 0   # 連續幾幀看到完整 ticket_mat(容忍模式:一漏就歸零)
    order_session_active: bool = False  # False=idle, True=訂單處理中(mat 被遮住後才轉 True)

    # 對應事件的影片 ID
    record_session_id: Optional[str] = None

    # 主傳票確認（TICKET_READY）當下的 time.monotonic()，訂單超時用。
    # None = 這筆訂單還沒開始。用 monotonic 是因為跳電後 chrony 校時會把
    # 牆上時鐘一口氣往前撥（見 app.py 主迴圈的說明）。
    order_started_mono: Optional[float] = None

    # log 的「[訂單開始] / [訂單結束]」標記用（LogicEngine._mark_order_starts）。
    # None = 這個 Tray 還沒被當成一筆訂單開始過。perf_start 是開始當下主迴圈
    # 計時的累計快照，結束時相減就是這筆訂單期間的效能。
    order_seq: Optional[int] = None
    order_begin_mono: Optional[float] = None
    perf_start: Optional[dict] = None
    # 訂單照片組的「開始」那張拍過了沒（LogicEngine.apply_ocr_result，manager/order_photo.py）
    photo_started: bool = False
    # 完成（COMPLETED）時已經排定最終照了沒；退回未完成時清掉，再完成會再排一次
    photo_completed: bool = False
    # {錯誤品名: 張數}：wrong_counts 已經處理過（請 App 截過 NG UI 圖）的值。
    # wrong_counts 比它大 = 某個錯誤品項的最高張數往上加了，再截一張（LogicEngine._check_wrong_item_photos）
    photo_wrong_counts: Dict[str, int] = field(default_factory=dict)

    # 客戶聯小票（small_order_ticket）：主位 + 候選，跟大傳票的 ticket / extra_tickets 同一套規則
    stub: Optional[Stub] = None
    extra_stubs: List[Stub] = field(default_factory=list)

    # 這筆訂單是哪一類傳票開的：TICKET_KIND（大傳票 order_ticket）/ STUB_KIND（小傳票
    # small_order_ticket）/ None（還沒開單）。開單的那一類是「主票」，跟前端互動、決定完成；
    # 另一類全部是「副票」：照樣讀、照樣判斷候選票，但只記 log，不合併進訂單、不送 MQTT、
    # 不影響完成。大小傳票永遠不互相合併。
    opened_by: Optional[str] = None

    @property
    def stubs(self) -> List[TrackedItem]:
        return [s.item for s in self.all_stubs()]

    @property
    def stub_results(self) -> dict:
        return {id(s.item): s.result for s in self.all_stubs() if s.result is not None}

    def all_stubs(self) -> List[Stub]:
        return ([self.stub] if self.stub is not None else []) + list(self.extra_stubs)

    def find_stub(self, item) -> Optional[Stub]:
        """由追蹤物件找回它所屬的 Stub（OCR task 的 target 是 TrackedItem）"""
        for s in self.all_stubs():
            if s.item is item:
                return s
        return None

    def group_items(self, kind: str) -> List[TrackedItem]:
        """某一類傳票的所有紙（主位在前）：TICKET_KIND = ticket + extra_tickets，STUB_KIND = 小傳票"""
        if kind == TICKET_KIND:
            return ([self.ticket] if self.ticket is not None else []) + list(self.extra_tickets)
        return self.stubs

    def accepted_items(self, kind: str) -> List[TrackedItem]:
        """某一類傳票裡讀出內容、算進這一類的紙（候選票離開後就不算）"""
        return [t for t in self.group_items(kind)
                if t.is_ticket_merged and not t.has_notified_missing]

    @property
    def secondary_kind(self) -> Optional[str]:
        if self.opened_by is None:
            return None
        return STUB_KIND if self.opened_by == TICKET_KIND else TICKET_KIND

    @property
    def stub_verifications(self) -> dict:
        if self.stub is not None and self.stub.verification is not None:
            return {id(self.stub.item): self.stub.verification}
        return {}


# 傳票的兩個類別（Tray.opened_by / group_items 用）。值跟 OCR task 的 type 一致
TICKET_KIND = "ticket"
STUB_KIND = "stub"
KIND_LABEL = {TICKET_KIND: "大傳票", STUB_KIND: "小傳票"}