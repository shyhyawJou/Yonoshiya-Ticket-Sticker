"""
tray_state_machine.py
=======================
TrayStateMachine 操作 TrayTracker 手上的 `trays` 字典，但不擁有它
（每個方法都把 `trays` 當參數傳進來，而不是自己 new 一份）。

職責：
    - 列出還在等 OCR 的物件與各自要穩定幾幀 (ocr_candidates)；挑哪一幀送、什麼時候送
      交給 logic/frame_quality.py::FrameSelector。generate_tasks 是不挑幀的原始判斷
    - 標記某個 ticket/sticker/stub 已送出 OCR，避免重複送單 (set_ocr_busy)
    - 收到 OCR 結果後，依物件類別交給對應的 reader 解讀並套用 (apply_ocr_result)
    - 每幀的生命週期檢查：貼紙離開、錯誤品項移除、警示心跳、第二張傳票離開、醬料包直讀

各類別的結果怎麼解讀、怎麼套用到訂單，在 logic/readers/：
    readers/ticket.py   TicketReader   大傳票（主票開單、第二張傳票合併）
    readers/sticker.py  StickerReader  餐點貼紙（比對、錯誤品項確認、完成判定）
    readers/stub.py     StubReader     小傳票（解析、獨立開單、候選小傳票、副票記錄、大小傳票比對）
    readers/candidates.py              候選票（第二張以後）的判斷規則，大小傳票共用
    readers/secondary.py               副票的單號前提、每張貼紙的副票比對、訂單結束那一行（log 等級 SECOND）
主票 / 副票用類別分（Tray.opened_by）：先開單的那一類（大傳票或小傳票）跟前端互動、決定完成；
另一類照樣讀，主號跟主票相同才在背後比對、只記 log（讀到時比傳票內容、每張貼紙再比一次、
訂單結束時 log_secondary_outcome 算它自己會不會完成）。
    readers/date_label.py              沙拉日期標籤的判定（需求在 OrderRequirements、核對在 StickerReader）
傳票文字的解析器依品牌放在 logic/yoshinoya/、logic/szm/（見 readers/base.py）。
傳票品項怎麼換算成待核對的貼紙（兩個 reader 共用）在 logic/order_requirements.py。

這一層是「tray 的生命週期事件」跟「訂單/貼紙比對的業務結果」之間的
膠水邏輯，會隨著流程設計調整而變動的機率，通常比底下的追蹤演算法
(TrayTracker) 或比對演算法 (OrderParser/StickerMatcher) 更頻繁。
"""

from __future__ import annotations

from collections import Counter
from typing import Dict, List, NamedTuple, Optional

import numpy as np
import time
from loguru import logger

from logic.geometry import PolygonXYXY
from logic.models import KIND_LABEL, STUB_KIND, TICKET_KIND, TrackedItem, Tray, TrayState
from logic.order_requirements import OrderRequirements
from logic.readers import secondary
from logic.readers.base import TicketParser, find_task_item
from logic.readers.candidates import SECONDARY_MAX_READS
from logic.readers.debug_hooks import ReaderDebugHooks
from logic.readers.paper_retry import PaperRetry, is_given_up
from logic.readers.sticker import StickerReader, blocks_completion
from logic.readers.sticker_matcher import StickerMatcher
from logic.readers.stub import StubReader
from logic.readers.ticket import TicketReader


class OcrCandidate(NamedTuple):
    """一個還在等 OCR 的物件（TrayStateMachine.ocr_candidates）。

    task:         送出時的 OCR task（tray_id / type / bbox / xywhr / cls_name / trace / target）
    item:         被讀的那個追蹤物件（主傳票的 task 沒帶 target，所以另外放）
    need:         穩定幾幀才能送（傳票 n_settle_frame、貼紙 sticker_settle_frame、小傳票 stable_frames）
    dispatchable: 這一幀能不能送；False = 仍在等，只是要先等別張讀完
    """
    task: dict
    item: TrackedItem
    need: int
    dispatchable: bool = True


class TrayStateMachine:
    def __init__(
        self,
        bus,
        order_parser: TicketParser,
        sticker_matcher: StickerMatcher,
        menu_variants: Dict[str, List[List[str]]],
        n_settle_frame: int,
        menu_distinct: List[List[str]] = None,
        wrong_item_margin: int = 10,
        on_recording_start=None,
        object_class_items=None,
        modifier_knowledge=None,
        max_item_qty: int = 0,
        wrong_item_confirm: int = 0,
        wrong_item_strong_score: float = 0.0,
        wrong_item_strong_conf: float = 0.9,
        debug_sheet=None,
        save_frame=None,
        stub_parser=None,
        date_label=None,
        sticker_settle_frame: int = 0,
        ticket_index=None,
        ticket_max_attempts: int = 2,
        retry_moved_ratio: float = 0.2,
    ):
        from logic.known_class_items import CLASS_TO_ITEM_NAME
        self.object_class_items = dict(CLASS_TO_ITEM_NAME if object_class_items is None else object_class_items)
        # 醬料包的品名也換成貼紙側的代表名：訂單清單（menu_variants）用的是代表名，醬料包比對是逐字比
        # （StickerMatcher.match_known_item）。等價群組（menu_aliases.yaml）改了代表名 / display 時
        # 不用另外改 known_class_items.py
        index = getattr(sticker_matcher, "menu_index", None)
        if index is not None:
            canon = {cls: index.canonical_or_self(name) for cls, name in self.object_class_items.items()}
            changed = {cls: f"{self.object_class_items[cls]} → {name}" for cls, name in canon.items()
                       if name != self.object_class_items[cls]}
            if changed:
                logger.info(f"[tray_state_machine] 醬料包品名換成貼紙代表名: {changed}")
            self.object_class_items = canon
        self.bus = bus
        self.order_parser = order_parser
        self.sticker_matcher = sticker_matcher
        self.stub_parser = stub_parser
        if self.stub_display_only_enabled:
            logger.warning("[小傳票展示模式] stub_ticket.yaml display_only=true：小傳票開的單只送 TICKET_READY，不讀貼紙、不比對")
        # 訂單需求（傳票品項 -> 待核對的貼紙組合、完成判定），兩個 reader 共用同一份
        self.requirements = OrderRequirements(menu_variants, menu_distinct, modifier_knowledge)

        self.N = n_settle_frame                              # 傳票（主票、候選票）
        self.N_sticker = sticker_settle_frame or n_settle_frame   # 貼紙、醬料包；0 = 跟傳票一樣
        logger.info(f"[穩定幀] 傳票 {self.N} 幀、貼紙 {self.N_sticker} 幀才送 OCR")
        self.wrong_item_margin = wrong_item_margin

        # 只有「開始錄影」這個事件天然屬於狀態機自己的判斷（票證確認）；
        # 「結束錄影」則不管訂單完成/reset 都收斂在 LogicEngine 那層，
        # 狀態機不需要知道 reset 這件事。
        self.on_recording_start = on_recording_start or (lambda reason="": None)

        # 各類別 OCR 結果的解讀與套用（見 logic/readers/）
        self.ticket_reader = TicketReader(
            bus, order_parser, self.requirements,
            max_item_qty=max_item_qty, on_recording_start=self.on_recording_start,
            max_attempts=ticket_max_attempts,
        )
        self.sticker_reader = StickerReader(
            bus, sticker_matcher, self.requirements,
            wrong_item_confirm=wrong_item_confirm,
            wrong_item_strong_score=wrong_item_strong_score,
            wrong_item_strong_conf=wrong_item_strong_conf,
            date_label=date_label,
        )
        # 沙拉日期標籤是每份沙拉都要的獨立品項（2026-12-02），展開需求時要知道哪些是沙拉
        self.requirements.salad_label = date_label
        self.stub_reader = StubReader(
            stub_parser=stub_parser,
            rec_pred=getattr(order_parser, "rec_pred", None),
            bus=bus,
            requirements=self.requirements,
            ticket_index=ticket_index if ticket_index is not None else getattr(order_parser, "menu_index", None),
            max_item_qty=max_item_qty,
            on_recording_start=self.on_recording_start,
        )

        # 除錯總覽圖（utils/debug_sheet.py）：兩個 reader 與本類別共用同一份收集 hooks。
        # 只讀不寫、錯誤全部吞掉；debug_sheet=None 或停用時全部是 no-op，不影響任何判定。
        self.debug = debug_sheet
        # save_frame(tag)：醬料包下 OK/NG 結論時存一張全幀（None = 不存）。見 resolve_known_class_items
        self.save_frame = save_frame
        self.debug_hooks = ReaderDebugHooks(
            debug_sheet, order_parser, sticker_matcher, self.requirements,
            confirm_fn=lambda: self.sticker_reader.wrong_item_confirm,
        )
        self.ticket_reader.debug = self.debug_hooks
        self.sticker_reader.debug = self.debug_hooks
        self.stub_reader.debug = self.debug_hooks

        # 讀了 N 次都沒內容的傳票：放下、換 ROI 內別張、被挪動再讀一次（readers/paper_retry.py）
        self.paper_retry = PaperRetry(
            ticket_max_attempts=self.ticket_reader.max_attempts,
            stub_max_attempts=lambda: getattr(getattr(self.stub_parser, "cfg", None), "max_attempts", 3),
            moved_ratio=retry_moved_ratio,
        )
        logger.info(
            f"[傳票輪替] 大傳票讀 {self.ticket_reader.max_attempts} 次、小傳票讀 "
            f"{self.paper_retry.stub_max_attempts if stub_parser is not None else '-'} 次都沒內容就先放下、"
            f"換 ROI 內別張；放下的紙被挪動超過框短邊 {retry_moved_ratio:.0%} 再讀一次"
        )

    def rotate_failed_papers(self, trays: Dict[str, Tray]) -> None:
        """每幀、列 OCR 候選之前：讀不出內容而放下的傳票被挪動就再讀一次；還沒開單時主位放下了
        就換 ROI 內別張（readers/paper_retry.py）"""
        for tray_id, tray in trays.items():
            self.paper_retry.step(tray_id, tray, stub_enabled=self.stub_parser is not None)

    @property
    def stub_display_only_enabled(self) -> bool:
        cfg = getattr(self.stub_parser, "cfg", None)
        return bool(getattr(cfg, "display_only", False))

    def stub_display_only(self, tray: Tray) -> bool:
        """臨時 demo 開關（stub_ticket.yaml display_only）：小傳票開的單只解析、送前端，
        之後不派貼紙 / 醬料包 / 副票 / 候選票的工作，訂單停在 WAITING_STICKERS 直到抽走收單"""
        return tray.opened_by == STUB_KIND and self.stub_display_only_enabled

    def set_ocr_busy(self, trays: Dict[str, Tray], tray_id: str, item_type: str, bbox: PolygonXYXY,
                     target=None):
        """由呼叫端確認已將任務送給 OCR 後呼叫，正式鎖定狀態。target = task["target"]"""
        if tray_id not in trays:
            return

        tray = trays[tray_id]

        if item_type == "ticket" and tray.opened_by == STUB_KIND:
            # 小傳票開的單：大傳票是副票，讀它不改變 tray.state（否則貼紙會卡住）
            if tray.ticket:
                tray.ticket.is_ocr_busy = True
                self._mark_ocr_sent(tray.ticket)

        elif item_type == "ticket" and tray.state == TrayState.WAITING_TICKET:
            if tray.ticket:
                tray.ticket.is_ocr_busy = True
                self._mark_ocr_sent(tray.ticket)
                tray.state = TrayState.CHECKING_TICKET

        elif item_type == "ticket_extra":
            et = find_task_item(tray.extra_tickets, bbox, target,
                                skip=lambda it: it.is_ticket_merged)
            if et is not None:
                et.is_ocr_busy = True
                self._mark_ocr_sent(et)

        elif item_type == "sticker" and tray.state == TrayState.WAITING_STICKERS:
            ts = find_task_item(tray.stickers, bbox, target)
            if ts is not None:
                ts.is_ocr_busy = True
                self._mark_ocr_sent(ts)
                tray.state = TrayState.CHECKING_STICKERS

        elif item_type == "stub":
            # 客戶聯不改變 tray.state（不能把 WAITING_STICKERS 鎖成 CHECKING，否則貼紙會卡住）
            if tray.stub is not None:
                tray.stub.item.is_ocr_busy = True
                self._mark_ocr_sent(tray.stub.item)

        elif item_type == "stub_extra":
            it = find_task_item([s.item for s in tray.extra_stubs], bbox, target,
                                skip=lambda it: it.is_ticket_merged)
            if it is not None:
                it.is_ocr_busy = True
                self._mark_ocr_sent(it)

    @staticmethod
    def _mark_ocr_sent(item) -> None:
        """計時 log 用：送出一次 OCR 後，讀取次數 +1、移動重置次數重新算"""
        item.ocr_reads += 1
        item.still_resets = 0

    @staticmethod
    def _task_trace(item, ready_mono: Optional[float] = None) -> dict:
        """跟著 OCR task 走的計時資訊，app.py 在 [OCR#n ■] 那行印出來。

        印的是「這一輪」：從這一輪開始等，到這次推論拿到結果。
          第 1 輪：起點是物件出現。ready_mono 是它最早「可以」送 OCR 的時間 ——
                   貼紙（和第二張傳票）要等主傳票確認（TICKET_READY）才會讀，比傳票
                   早放上桌的貼紙在那之前只是被追蹤，追蹤框可能已經好幾分鐘（上一單
                   收尾後就一直放在桌上），所以取兩者較晚的那個。
          第 2 輪起：起點是上一輪結果套用回來的時間（判錯後要重新等穩定）。
        """
        if item.ocr_reads > 0 and item.last_result_mono is not None:
            return {"cycle_start_mono": item.last_result_mono, "cycle_origin": "上一輪結果",
                    "still_resets": item.still_resets, "read_no": item.ocr_reads + 1}
        start = item.first_seen_mono
        early = ready_mono is not None and ready_mono > start
        return {
            "cycle_start_mono": ready_mono if early else start,
            "cycle_origin": "傳票確認" if early else "出現",
            "waited_before_ready": (ready_mono - start) if early else 0.0,
            "still_resets": item.still_resets,
            "read_no": item.ocr_reads + 1,
        }

    @staticmethod
    def _task_priority(item, kind: str, secondary: bool = False):
        """OCR 排隊的先後（小的先送）。app.py 一次只送清單裡第一個能送的。

        以前是照 tray.stickers 的順序挑第一張符合條件的，判錯的貼紙讀完會
        重新等穩定幀再讀；穩定幀短於一次 OCR 的時間時，排在前面的判錯貼紙
        永遠又先符合條件，後面的貼紙一直排不到（2026-11-09 實驗機：三張錯的
        貼紙，前兩張輪流讀，第三張從沒讀到；穩定幀 8 時大約只能輪 4~5 張，
        這也是「最多只看到五個錯誤品項」的來源）。
          1. 已成立的錯誤品項 / Unknown 排最後：警示由 heartbeat_wrong_items
             定時重發，不靠重讀；重讀只為了等它在訂單空出名額時改判成功
          2. 其餘照「上次讀完的時間」最早的先送，從沒讀過的最優先，誰都不會被餓死
          3. 副票（不是開單那一類的傳票，只記 log）跟 1 排在一起：不能插在待核對的貼紙前面
             拖慢現場，但也不能被一直重讀的錯誤貼紙餓死
          0. 互換確認的重讀（swap_verify）最先：被它擋住的新框、正在倒數的已核對貼紙都在等它
        """
        if kind == "sticker" and item.swap_verify:
            return (-1, 0.0)
        settled_alert = kind == "sticker" and (item.is_wrong_item or item.is_unknown_item)
        last = item.last_result_mono if item.ocr_reads > 0 and item.last_result_mono is not None \
            else float("-inf")
        return (1 if (settled_alert or secondary) else 0, last)

    def generate_tasks(self, trays: Dict[str, Tray]) -> List[dict]:
        """依目前每個 tray 的狀態與穩定度，決定要送出哪些 OCR task。
        回傳的清單已照 _task_priority 排好；呼叫端送第一個能送的。

        LogicEngine 改用 ocr_candidates + FrameSelector（送 OCR 前挑最清楚的一幀）；
        這裡保留「穩定幀數夠了就送」的原始判斷，給沒有挑幀的呼叫端（工具、測試）。"""
        return [c.task for c in self.ocr_candidates(trays)
                if c.dispatchable and c.item.stable_frames >= c.need]

    def ocr_candidates(self, trays: Dict[str, Tray]) -> List[OcrCandidate]:
        """所有「還在等 OCR」的物件，不看穩定幀數夠不夠（那是 need，交給呼叫端比）。

        送 OCR 前挑幀（logic/frame_quality.py）要在穩定累積期間每幀都替它們打分，
        所以要的是「誰在等」而不只是「誰現在可以送」。dispatchable=False 是這一幀
        暫時不能送、但仍然在等的：別張貼紙正在 OCR（tray 在 CHECKING_STICKERS）時，
        其他貼紙照樣要打分，不然每讀完一張，其餘貼紙累積的最佳幀就全被丟掉。
        清單已照 _task_priority 排好。
        """
        candidates: List[tuple] = []   # (priority, 原本順序, OcrCandidate)

        def add(item, task, need: int, secondary: bool = False, dispatchable: bool = True):
            candidates.append((self._task_priority(item, task["type"], secondary), len(candidates),
                               OcrCandidate(task, item, need, dispatchable)))

        for tray_id, tray in trays.items():
            if self.stub_display_only(tray):
                continue   # 小傳票展示模式：開單後什麼都不再讀

            if tray.state == TrayState.WAITING_TICKET:
                if tray.ticket and not tray.ticket.is_ocr_busy and not is_given_up(tray.ticket):
                    add(tray.ticket, {
                        "tray_id": tray.id,
                        "type": "ticket",
                        "bbox": tray.ticket.bbox,
                        "xywhr": tray.ticket.xywhr,
                        "cls_name": tray.ticket.cls_name,
                        "trace": self._task_trace(tray.ticket),
                    }, self.N)

            elif tray.state in (TrayState.WAITING_STICKERS, TrayState.CHECKING_STICKERS):
                # CHECKING_STICKERS = 別張貼紙正在 OCR：這張照樣在等（打分），只是這一幀不能送
                sending = tray.state == TrayState.WAITING_STICKERS
                for ts in tray.stickers:
                    if ts.cls_name in self.object_class_items:
                        continue  # 醬料包不需要 OCR,交給 resolve_known_class_items 處理
                    # swap_verify：已核對、但身分存疑的那張要重讀一次；swap_hold：等那張確認完才讀
                    # （readers/sticker.py::StickerReader.hold_for_swap_check）
                    if (not ts.is_checked or ts.swap_verify) and not ts.is_ocr_busy and ts.swap_hold is None:
                        add(ts, {
                            "tray_id": tray.id,
                            "type": "sticker",
                            "bbox": ts.bbox,
                            "xywhr": ts.xywhr,
                            "cls_name": ts.cls_name,
                            "trace": self._task_trace(ts, tray.order_started_mono),
                            "target": ts,   # 標記 / 套用結果都認這個物件，見 readers/base.py::find_task_item
                        }, self.N_sticker, dispatchable=sending)
            # 主票 / 副票用類別分（Tray.opened_by）：副票照樣讀，排在待核對的貼紙後面
            ticket_secondary = tray.opened_by == STUB_KIND
            stub_secondary = tray.opened_by == TICKET_KIND

            # 小傳票開的單：主位大傳票是副票。訂單已經進 WAITING_STICKERS，上面那條不會送它
            if (ticket_secondary and tray.ticket is not None
                    and not tray.ticket.is_checked and not tray.ticket.is_ocr_busy
                    and not is_given_up(tray.ticket)
                    and tray.ticket.ocr_reads < SECONDARY_MAX_READS):
                add(tray.ticket, {
                    "tray_id": tray.id,
                    "type": "ticket",
                    "bbox": tray.ticket.bbox,
                    "xywhr": tray.ticket.xywhr,
                    "cls_name": tray.ticket.cls_name,
                    "trace": self._task_trace(tray.ticket, tray.order_started_mono),
                }, self.N, secondary=True)

            # 候選(第二張) ticket / 小傳票：不管目前狀態是 WAITING_STICKERS / CHECKING_STICKERS / COMPLETED
            # 都要繼續看有沒有穩定夠帧、還沒處理過的候選，送去 OCR 判斷單號
            if tray.state in (TrayState.WAITING_STICKERS, TrayState.CHECKING_STICKERS, TrayState.COMPLETED):
                for et in tray.extra_tickets:
                    if not et.is_ocr_busy and not et.is_ticket_merged and not is_given_up(et):
                        add(et, {
                            "tray_id": tray.id, "type": "ticket_extra",
                            "bbox": et.bbox, "xywhr": et.xywhr, "cls_name": et.cls_name,
                            "trace": self._task_trace(et, tray.order_started_mono),
                            "target": et,
                        }, self.N, secondary=ticket_secondary)
                if self.stub_parser is not None:
                    need = max(1, self.stub_parser.cfg.stable_frames)
                    for es in tray.extra_stubs:
                        it = es.item
                        if not it.is_ocr_busy and not it.is_ticket_merged and not is_given_up(it):
                            add(it, {
                                "tray_id": tray.id, "type": "stub_extra",
                                "bbox": it.bbox, "xywhr": it.xywhr, "cls_name": it.cls_name,
                                "trace": self._task_trace(it, tray.order_started_mono),
                                "target": it,
                            }, need, secondary=stub_secondary)

            # 客戶聯（stub / small_order_ticket）：不論有無主票，只要穩定滿設定幀數即可派發 OCR
            if self.stub_parser is not None and tray.stub is not None:
                stub = tray.stub
                it = stub.item
                need = max(1, self.stub_parser.cfg.stable_frames)
                max_att = self.stub_parser.cfg.max_attempts
                if (
                    not it.is_ocr_busy
                    and not it.is_checked
                    and not is_given_up(it)
                    and stub.result is None
                    and stub.attempts < max_att
                ):
                    add(it, {
                        "tray_id": tray.id,
                        "type": "stub",
                        "bbox": it.bbox,
                        "xywhr": it.xywhr,
                        "cls_name": it.cls_name,
                        "trace": self._task_trace(it, tray.order_started_mono),
                        "target": it,
                    }, need, secondary=stub_secondary)

        candidates.sort(key=lambda c: (c[0], c[1]))
        return [c for _, _, c in candidates]

    def apply_ocr_result(
        self,
        trays: Dict[str, Tray],
        tray_id: str,
        item_type: str,
        frame_crop: np.ndarray,
        dt_boxes: list,
        rec_res: list,
        is_flip: bool,
        task_bbox: PolygonXYXY,
        target=None,
    ):
        """
        依物件類別交給對應的 reader：解讀 OCR 結果（OrderParser / StickerMatcher / StubParser）、
        更新 tray 狀態、發布 mqtt 訊息。
        target = 送出時 task["target"]，結果只套用到這個物件（見 readers/base.py::find_task_item）
        """
        if tray_id not in trays:
            return

        tray = trays[tray_id]
        logger.info(f"[tray state machine] OCR res : \n {rec_res} \n")

        if item_type == "ticket":
            if tray.opened_by == STUB_KIND:
                # 小傳票開的單：大傳票是副票，只記錄（readers/ticket.py::apply_secondary_ticket_result）
                self.ticket_reader.apply_secondary_ticket_result(tray, tray_id, frame_crop, dt_boxes,
                                                                 rec_res, is_flip)
            elif tray.state == TrayState.CHECKING_TICKET:
                self.ticket_reader.apply_ticket_result(tray, tray_id, frame_crop, dt_boxes, rec_res, is_flip)
            self.stub_reader.verify_cross(tray)

        elif item_type == "ticket_extra":
            self.ticket_reader.apply_extra_ticket_result(tray, tray_id, frame_crop, dt_boxes, rec_res, is_flip,
                                                         task_bbox, target)
            self.stub_reader.verify_cross(tray)

        elif item_type == "sticker" and tray.state == TrayState.CHECKING_STICKERS:
            self.sticker_reader.apply_sticker_result(tray, tray_id, dt_boxes, rec_res, is_flip,
                                                     task_bbox, target, frame_crop=frame_crop)

        elif item_type == "stub":
            self.stub_reader.apply_stub_result(tray, tray_id, dt_boxes, rec_res, is_flip,
                                               task_bbox, target, frame_crop=frame_crop)

        elif item_type == "stub_extra":
            self.stub_reader.apply_extra_stub_result(tray, tray_id, dt_boxes, rec_res, is_flip,
                                                     task_bbox, target, frame_crop=frame_crop)

    def resolve_effective_combo(self, tray, counts) -> Counter:
        """CSV / 報表用的「最能解釋現場」的組合假設，見 OrderRequirements.resolve_effective_combo"""
        return self.requirements.resolve_effective_combo(tray, counts)

    def resolve_known_class_items(self, trays: Dict[str, Tray]) -> None:
        """
        處理「類別即身份」的品項(醬料包等):穩定度到門檻後直接跟訂單比對,
        不經過 PaddleOCR,避免不必要的 OCR 呼叫與畫面閃爍。

        WRONG_ITEM 使用比一般門檻更高的穩定度(self.N_sticker + margin),因為
        誤發 WRONG_ITEM 警訊的代價(前端跳出不必要的警示)遠高於晚一點
        才判定成功的代價;而 mmrotate 分類抖動造成的誤判通常撐不過這個
        延長門檻,會在達標前就因為 missing_count 超標被 tracker 清掉。
        """
        for tray_id, tray in trays.items():
            if tray.state != TrayState.WAITING_STICKERS or self.stub_display_only(tray):
                continue

            for ts in list(tray.stickers):   # 複本：moved_here 會把被接回的那個從 tray.stickers 移除
                item_name = self.object_class_items.get(ts.cls_name)
                if item_name is None or ts.is_checked:
                    continue

                remaining = Counter(tray.expected_items) - Counter(tray.checked_items)
                will_match = remaining.get(item_name, 0) > 0
                required_frames = self.N_sticker if will_match else (self.N_sticker + self.wrong_item_margin)

                if item_name is None or ts.is_checked:
                    continue
                if ts.stable_frames < required_frames:
                    continue

                matched_item, match_status = self.sticker_matcher.match_known_item(
                    item_name, tray.expected_items, tray.checked_items
                )
                logger.info(f"[tray state machine] 已知物件 {matched_item}, 匹配狀況: {match_status}")
                # 同一包被移動（從沒跟已核對的同名醬料包同時出現）：位置接回、不計數，見 StickerReader.moved_here
                if match_status in ("MATCHED", "WRONG_ITEM") and \
                        self.sticker_reader.moved_here(tray, ts, matched_item):
                    continue
                self.sticker_reader.settle(tray, tray_id, ts, matched_item, match_status)
                self.debug_hooks.known(tray, tray_id, ts, item_name, matched_item, match_status)
                # 醬料包沒有「送出 OCR」那一幀，結論當下的全幀要自己存（OK / NG 都存，標籤 sauce）
                if self.save_frame is not None:
                    try:
                        self.save_frame("sauce")
                    except Exception as e:
                        logger.error(f"[tray state machine] 醬料包全幀存檔失敗（略過，不影響判定）: {e!r}")

    def resolve_wrong_item_removal(self, trays: Dict[str, Tray]) -> None:
        """
        每幀檢查:被標記為 WRONG_ITEM 的貼紙,一旦被 tracker 確認「真的離開」
        (is_missing=True),就解除警示狀態,並重新檢查該 tray 是否可以轉為 COMPLETED
        ——因為湊滿核對數量的當下,可能正好被這個尚未移除的警示卡住過。

        完成進度必須用 confirmed_counts,不可以用 checked_items
        ------------------------------------------------------
        * confirmed_counts 是已送給前端的歷史最高確認數。品項一旦達標,即使
          實體之後短暫漏偵測、被遮擋或拿起再放回,完成進度仍然有效。
        * checked_items 只表示 tracker 當下仍看得到的已確認實體,會隨物件
          消失而減少,不適合用來判斷訂單是否曾經完成。

        2026-09-22 實測的卡住情境（傳票 519：牛皿FP4食/牛丼並/お新香/キムチ
        各 1,現場放了兩份牛丼並）:第一份牛丼並 MATCHED 進 confirmed_counts,
        第二份被標記 WRONG_ITEM;其餘品項陸續達標,訂單先被 wrong item 擋住。
        操作員移開多餘的那份時,tracker 有可能把「消失」歸給那個**已核對**的
        TrackedItem（兩張貼紙幾乎同位置,IoU 配對無法保證配到哪一個）,
        於是 handle_missing_items() 把牛丼並從 checked_items 扣掉。此時改看
        checked_items 就永遠湊不滿 -> 訂單永久卡在 WAITING_STICKERS。

        用 self.requirements.is_order_satisfied(tray, tray.confirmed_counts) 而不是自己
        重寫一份聯集比較,是為了跟 StickerReader.settle() 的一般完成路徑走
        **完全同一個判斷**:多重組合假設（同一個傳票名稱對到多個貼紙組合）
        只要任一版被湊齊就算完成。若在這裡改成比對 expected_items 聯集,
        多變體訂單會回頭去等一份永遠不會來的品項。
        """
        for tray_id, tray in trays.items():
            resolved_any = False
            for ts in tray.stickers:
                if blocks_completion(ts) and ts.is_missing and not ts.has_notified_missing:
                    ts.has_notified_missing = True  # 讓 tracker 下一幀清掉這筆幽靈紀錄
                    resolved_any = True
                    if ts.is_wrong_item:
                        logger.info(f"[tray_state_machine] 錯誤菜單已移除 tray={tray_id}")
                        self.debug_hooks.event(tray_id, ts, f"錯誤品項 {ts.item_name} 已被移走")
                    else:
                        # 確認中就離開：沒成立，什麼都不記，只是不再擋完成
                        logger.info(f"[wrong_confirm] tray={tray_id} 疑似錯誤的貼紙在成立前離開，不記錯誤 {ts.wrong_reads}")
                        self.debug_hooks.event(tray_id, ts, "疑似錯誤的貼紙在成立前離開，不記錯誤")

            if not resolved_any:
                continue

            has_unresolved_wrong_item = any(blocks_completion(t) and not t.has_notified_missing for t in tray.stickers)
            all_completed = self.requirements.is_order_satisfied(tray, tray.confirmed_counts)

            logger.info(
                f"[tray_state_machine] 錯誤菜單移除後重新判定 tray={tray_id}, "
                f"state={tray.state.name}, 完成={all_completed}, "
                f"仍有未解除警示={has_unresolved_wrong_item}, "
                f"confirmed={dict(tray.confirmed_counts)}, "
                f"checked={dict(Counter(tray.checked_items))}"
            )

            if (tray.state == TrayState.WAITING_STICKERS
                    and tray.expected_items
                    and all_completed
                    and not has_unresolved_wrong_item):
                tray.state = TrayState.COMPLETED
                # 對外回報也統一用 confirmed_counts,跟 StickerReader.settle
                # 送出的 TRAY_COMPLETED 同一個來源,前端不會收到兩種語意的數量
                items_list = self.requirements.report_checked_items(tray)
                self.bus.publish_det_status({
                    "tray_id": tray_id,
                    "status": "TRAY_COMPLETED",
                    "items": items_list
                })

    def handle_missing_items(self, trays: Dict[str, Tray]) -> None:
        """
        checked_items：
            表示目前畫面實際存在的已確認餐點。

        confirmed_counts：
            表示歷史最高確認進度，不因餐點離開而下降。
        # 不修改 confirmed_counts
        # 不發 ITEM_CHECKED -1
        # 不取消 locked
        # 不讓 COMPLETED 回退
        """
        for tray_id, tray in trays.items():

            missing_stickers = [
                ts for ts in tray.stickers
                if (
                    ts.is_missing
                    and not ts.has_notified_missing
                    # 錯誤品項（含確認中的）離開交給 resolve_wrong_item_removal，它會重判完成
                    and not blocks_completion(ts)
                )
            ]

            if not missing_stickers:
                continue

            for ts in missing_stickers:

                ts.has_notified_missing = True

                if not ts.is_checked or not ts.item_name:
                    continue

                item_name = ts.item_name
                self.debug_hooks.event(tray_id, ts, f"已核對的 {item_name} 離開畫面")

                # ---------------------------------------------
                # checked_items 是「目前存在數」
                # 所以實體消失一定要扣
                # ---------------------------------------------
                if item_name in tray.checked_items:
                    tray.checked_items.remove(item_name)

                visible_count = Counter(
                    tray.checked_items
                ).get(item_name, 0)

                confirmed_count = tray.confirmed_counts.get(
                    item_name, 0
                )

                logger.info(
                    f"[tray_state_machine] 已確認餐點離開 "
                    f"tray={tray_id}, "
                    f"item={item_name}, "
                    f"visible={visible_count}, "
                    f"confirmed={confirmed_count}"
                )

    def heartbeat_wrong_items(self, trays: Dict[str, Tray], heartbeat_interval: float = 1.5) -> None:
        """
        每幀呼叫:對於目前處於 WRONG_ITEM 警示中、且尚未被判定為真的離開
        (is_missing)的貼紙,以實際時間為準定期重發通知,不受判定週期
        (stable_frames 重新累積)影響,確保前端不會因為判定間隔過長
        而誤判成「已經沒有了」。
        """
        now = time.time()
        for tray_id, tray in trays.items():
            for ts in tray.stickers:
                # Unknown 不擋完成，訂單完成後就不再提醒
                alerting = ts.is_wrong_item or (ts.is_unknown_item and tray.state != TrayState.COMPLETED)
                if not alerting or ts.is_missing:
                    continue
                if now - ts.last_wrong_notify_ts < heartbeat_interval:
                    continue

                item_name = ts.item_name or self.object_class_items.get(ts.cls_name) or "unknown"
                self.bus.publish_det_status({
                    "tray_id": tray_id,
                    "status": "WRONG_ITEM_DETECTED",
                    "items": [{item_name: 1}]
                })
                ts.last_wrong_notify_ts = now
    
    def log_secondary_outcome(self, tray_id: str, tray: Tray) -> None:
        """訂單結束時，副票那一類（不是開單的那一類傳票）「自己當主票會不會完成」寫一行 log。

        不多讀貼紙：拿每張辨識出品名的貼紙（Tray.identified_counts，主票判錯貼的也算）去比副票
        自己展開出來的組合。只寫 log，不影響 CSV 與前端。由 LogicEngine._close_order 呼叫，
        內容在 readers/secondary.py::log_outcome。
        """
        secondary.log_outcome(self.requirements, tray)

    def resolve_missing_extra_tickets(self, trays: Dict[str, Tray]) -> None:
        """
        每幀檢查：候選（第二張以後的）大傳票 / 小傳票被 tracker 判定「真的離開」（is_missing=True）時：

        - 從沒合併過（沒讀出內容、或判成別筆訂單）：標記 has_notified_missing，tracker 下一幀清掉。
        - 合併過（is_ticket_merged）：**訂單不動**（2026-12-09 使用者決定）。它加的品項、它的取消照算，
          不扣回、不重送 TICKET_READY，前端畫面不會因為哪一張紙先被拿走而重整；真的要重來就 reset。
          紙留在候選清單裡（departed，不再追蹤位置），所以：
            * 合併、取消的重算（readers/cancellations.py）、主位離開時的頂替都還算它
            * 同一張被放回來：在原位就直接接回；換了位置會被當成新的候選送 OCR，讀出同一個單號、
              又從沒跟它同時出現 → classify_candidate 判成「被移動」，位置接回、不加品項
          以前（~2026-12-08）是扣回它的品項並重送 TICKET_READY。
        """
        for tray_id, tray in trays.items():
            extras = [(TICKET_KIND, et) for et in tray.extra_tickets] + \
                     [(STUB_KIND, es.item) for es in tray.extra_stubs]
            for kind, et in extras:
                if et.departed and not et.is_missing:
                    et.departed = False
                    logger.info(f"[tray_state_machine] tray={tray_id} 已合併的候選{KIND_LABEL[kind]} "
                                f"{et.order_number} 回到畫面")
                    continue
                if not et.is_missing or et.has_notified_missing or et.departed:
                    continue
                if not et.is_ticket_merged:
                    et.has_notified_missing = True  # 從沒算進訂單：讓 tracker 下一幀清掉這筆候選
                    continue
                et.departed = True
                if kind != (tray.opened_by or TICKET_KIND):
                    secondary.sec_log("讀取", f"候選{KIND_LABEL[kind]} {et.order_number} 離開畫面，"
                                              f"副票照樣算它的內容")
                    continue
                logger.info(
                    f"[tray_state_machine] tray={tray_id} 已合併的候選{KIND_LABEL[kind]} {et.order_number} 離開畫面："
                    f"它的品項 / 取消照算，訂單不變、不重送 TICKET_READY（要重來請 reset）"
                    f"｜解析={et.parsed_items}"
                )
