"""
readers/ticket.py
=================
大傳票的 OCR 結果怎麼套用到訂單：主票開單（TICKET_READY、開始錄影）、
第二張傳票（同一筆訂單的另一張紙才合併，被移動的同一張只接回位置；規則跟小傳票共用，
見 readers/candidates.py）、數量異常整張作廢。讀了 N 次都沒內容的紙先放下、換 ROI 內別張
（readers/paper_retry.py）。小傳票開的單裡，大傳票是副票：照樣讀、
照樣判斷，但只記 log（apply_secondary_ticket_result / apply_extra_ticket_result）。

傳票文字本身怎麼解析是 TicketParser 的事（各品牌的 order_parser.py，見 readers/base.py），這裡拿它的
(品項, 單號) 結果做業務判斷；品項怎麼換算成待核對的貼紙交給 OrderRequirements。
內容是從 TrayStateMachine 原封不動搬出來的。
"""

from __future__ import annotations

import time
from typing import Optional

from loguru import logger

from logic.models import STUB_KIND, TICKET_KIND, TrayState
from logic.readers import cancellations
from logic.readers import secondary as sec
from logic.order_requirements import OrderRequirements
from logic.readers.base import TicketParser, find_task_item
from logic.readers.candidates import (
    MOVED, OTHER_ORDER, SECONDARY_MAX_READS, anchor_moved, classify_candidate, merge_into_order,
    record_secondary,
)
from logic.readers.debug_hooks import NO_DEBUG
from logic.readers.paper_retry import give_up
from utils.clip_video import get_now_iso_str


class TicketReader:
    def __init__(self, bus, order_parser: TicketParser, requirements: OrderRequirements,
                 max_item_qty: int = 0, on_recording_start=None, max_attempts: int = 2):
        self.bus = bus
        # 一張大傳票連續讀幾次沒有有效內容就放棄（config.yaml order_guard.ticket_max_attempts，
        # 見 readers/paper_retry.py）
        self.max_attempts = max(1, int(max_attempts or 1))
        self.order_parser = order_parser
        self.requirements = requirements
        # 傳票任一品項數量超過這個值就整張作廢重讀（見 find_anomaly）。0 = 關閉
        self.max_item_qty = int(max_item_qty or 0)
        # 主票確認（TICKET_READY）當下開始事件錄影
        self.on_recording_start = on_recording_start or (lambda reason="": None)
        # 除錯總覽圖的收集 hooks，由 TrayStateMachine 注入；沒注入時是 no-op（見 readers/debug_hooks.py）
        self.debug = NO_DEBUG

    def find_anomaly(self, parsed_items) -> Optional[str]:
        """
        傳票解析結果明顯不合理時回傳原因（寫 log 用），正常回傳 None。

        目前只檢查單一品項數量：一張傳票的單品不會超過 max_item_qty 份，讀到
        超過幾乎可以確定是數量 OCR 讀錯。帶著錯的數量開單，這筆訂單就永遠
        核對不完，不如整張作廢重讀。
        數量為 None（未確認）不算異常，那條路徑在 OrderRequirements.expand_parsed_items 另有處理。
        """
        if self.max_item_qty <= 0:
            return None
        over = []
        for name, qty in parsed_items or []:
            try:
                qty = int(qty)
            except (TypeError, ValueError):
                continue
            if qty > self.max_item_qty:
                over.append(f"{name}×{qty}")
        if over:
            return f"品項數量超過 {self.max_item_qty}: {', '.join(over)}"
        return None

    def apply_ticket_result(self, tray, tray_id, frame_crop, dt_boxes, rec_res, is_flip):
        if tray.ticket:
            tray.ticket.is_ocr_busy = False
            tray.ticket.last_result_mono = time.monotonic()   # 下一輪計時的起點，見 TrayStateMachine._task_trace

        parsed_items, order_number = self.order_parser.parse(frame_crop, dt_boxes, rec_res, is_flip)

        anomaly = self.find_anomaly(parsed_items)
        if anomaly:
            # 當成解析失敗：走下面 else 分支，這張票回到 WAITING_TICKET 重新累積
            # 穩定幀數、重讀，讀 max_attempts 次都失敗就先放下（readers/paper_retry.py）。
            # 此時還沒發過 TICKET_READY、也還沒開始錄影，所以沒有其他狀態需要退回。
            logger.warning(
                f"[ticket_guard] tray={tray_id} 傳票內容異常（{anomaly}），整張作廢、重新偵測。"
                f"單號={order_number} 解析={parsed_items}"
            )
            parsed_items = []

        if parsed_items:
            # 取消品項（負數量）先從這張紙自己的品項扣掉；扣不完的留在 parsed_items，之後有紙合併再扣
            expanded_expected_items, expected_items_list, combos, report_alias = \
                self.requirements.expand_parsed_items(
                    cancellations.net_single_paper(parsed_items, f"tray={tray_id} 大傳票開單"))

            tray.expected_items = expanded_expected_items
            tray.expected_items_display = expected_items_list
            # 主票重新解析等於整筆訂單重來，改名表直接換掉而不是疊加
            tray.report_alias = report_alias
            tray.optional_items = dict(self.requirements.last_optional_items)
            tray.ticket.contributed_combos = combos
            self.requirements.recompute_expected_combos(tray)
            tray.state = TrayState.WAITING_STICKERS
            tray.ticket_crop = frame_crop
            order_number = "000" if order_number is None else order_number
            tray.order_number = order_number
            tray.ticket.order_number = order_number   # 這張紙自己的單號，見 apply_extra_ticket_result
            tray.ticket.parsed_items = list(parsed_items)
            tray.ticket.is_checked = True

            # # 這裡要用複製(list(...))，不能直接指到同一個 list 物件，
            # 否則之後 tray.expected_items_display.extend(...) 會連帶
            # 污染 tray.ticket.contributed_display，造成扣除時範圍算錯
            tray.ticket.contributed_display = list(expected_items_list)
            tray.ticket.is_ticket_merged = True
            tray.opened_by = TICKET_KIND   # 大傳票是主票；之後的小傳票都是副票，只記 log
            tray.start_time_str = get_now_iso_str(time.time(), utc=False)
            tray.order_started_mono = time.monotonic()   # 訂單超時從這裡起算（LogicEngine._finalize_missing_trays）

            self.requirements.log_mapping(tray_id, order_number, expected_items_list)

            payload = {
                "tray_id": tray_id, "status": "TICKET_READY",
                "expected_items": expected_items_list, "order_number": order_number,
            }
            # 新增欄位：這筆訂單可能的貼紙組合。expected_items 是所有變體的
            # 聯集，所以變體數 > 1 時它會比實際會到的品項多；App 可以拿這個
            # 欄位正確渲染「這幾樣是任一組合」。不處理也不會壞，只是顯示偏保守。
            if len(getattr(tray, "expected_combos", []) or []) > 1:
                payload["item_combos"] = [dict(c) for c in tray.expected_combos]
            # 新增欄位：數量未確認的品名（下游可據此要求人工確認）。
            # 舊訂閱端忽略未知欄位即可，格式其餘部分不變。
            unconfirmed = getattr(self.requirements, "last_unconfirmed_quantity", []) or []
            if unconfirmed:
                payload["unconfirmed_quantity"] = list(unconfirmed)
                logger.warning(
                    f"[tray_state_machine] tray={tray_id} 有 {len(unconfirmed)} 個品名"
                    f"數量未確認: {unconfirmed}"
                )
            # 新增欄位：這張傳票套用了哪些替換（換湯…）。expected_items 已經
            # 是替換後的結果，所以 App 不處理也不會壞；要顯示「已換湯」的提示
            # 時拿這個欄位就有 from/to/錨定的套餐名。
            if self.requirements.last_substitutions:
                payload["substitutions"] = list(self.requirements.last_substitutions)
            # 新增欄位：文法/台帳認出是修飾列，但在它上方找不到可換的套餐。
            # 代表傳票版面跟我們的假設不一樣，值得現場看一眼（這一列已退回
            # 當普通品項處理，不會影響核對）。
            if self.requirements.last_unattached_modifiers:
                payload["unattached_modifiers"] = list(self.requirements.last_unattached_modifiers)
            self.bus.publish_det_status(payload)
            tray.record_session_id = self.on_recording_start(reason=f"ticket_confirmed:{tray_id}")
            self.debug.ticket(tray_id, "ticket", frame_crop, dt_boxes, rec_res, order_number, parsed_items,
                              accepted=True, outcome="主票確認 → TICKET_READY", tray=tray)
        else:
            why = f"異常作廢: {anomaly}" if anomaly else "解析失敗：沒有解析出任何品項"
            gave_up = False
            ticket = tray.ticket
            if ticket:
                ticket.stable_frames = 0
                ticket.empty_reads += 1
                gave_up = ticket.empty_reads >= self.max_attempts
                if gave_up:
                    give_up(ticket)   # 換 ROI 內別張讀（TrayStateMachine.rotate_failed_papers）
                    logger.info(f"[傳票輪替] tray={tray_id} 大傳票 {order_number or '-'} 讀 "
                                   f"{ticket.empty_reads}/{self.max_attempts} 次都沒讀出有效內容，先放下這張")
                else:
                    logger.info(f"[tray_state_machine] tray={tray_id} 大傳票沒讀出有效內容"
                                f"（{ticket.empty_reads}/{self.max_attempts}），等待重讀")
            self.debug.ticket(tray_id, "ticket", frame_crop, dt_boxes, rec_res, order_number, parsed_items,
                              accepted=False,
                              outcome=f"{why}，" + ("先放下、換別張" if gave_up else "重新偵測"),
                              tray=tray)
            tray.state = TrayState.WAITING_TICKET

    def apply_secondary_ticket_result(self, tray, tray_id, frame_crop, dt_boxes, rec_res, is_flip):
        """小傳票開的單（大傳票是副票）：主位大傳票讀出來只記錄，不動訂單、不送 MQTT。

        前提是主號跟主票（小傳票）相同（readers/secondary.py::same_order_as_primary）：
        單號不同 / 讀不出來最多讀 SECONDARY_MAX_READS 次，仍對不上就是別筆，不拿來比對。
        通過的話品項照樣展開（換湯、size 列、持帰り… 規則全套），記在這張紙上，之後每張貼紙
        與訂單結束時都拿它比一次（readers/secondary.py）。
        """
        ticket = tray.ticket
        if ticket is None:
            return
        ticket.is_ocr_busy = False
        ticket.last_result_mono = time.monotonic()

        parsed_items, order_number = self.order_parser.parse(frame_crop, dt_boxes, rec_res, is_flip)
        anomaly = self.find_anomaly(parsed_items)
        same, number_why = sec.same_order_as_primary(tray, order_number)
        if anomaly or not parsed_items or not same:
            if not same:
                why = number_why
            else:
                why = f"內容異常（{anomaly}）" if anomaly else "沒有解析出品項"
            gave_up = ticket.ocr_reads >= SECONDARY_MAX_READS
            if gave_up:
                ticket.is_checked = True
            else:
                ticket.stable_frames = 0
            retry = None if gave_up else f"第 {ticket.ocr_reads}/{SECONDARY_MAX_READS} 次"
            if not same:
                sec.log_rejected(tray, TICKET_KIND, ticket, order_number, why, retry=retry)
            else:
                ticket.secondary_note = f"{sec.paper_text(TICKET_KIND, order_number)}（{why}）"
                sec.sec_log("讀取", f"{why}，" + (f"等待重讀（{retry}）" if retry else
                                                  f"讀 {ticket.ocr_reads} 次仍失敗，不再重讀")
                            + f"｜{sec.paper_text(TICKET_KIND, order_number)}，{sec.primary_text(tray)}"
                            + f"｜解析={parsed_items}")
            self.debug.ticket(tray_id, "ticket_extra", frame_crop, dt_boxes, rec_res, order_number,
                              parsed_items, accepted=False, outcome=f"副票（大傳票）{why}", tray=tray)
            return

        display = record_secondary(self.requirements, ticket, parsed_items, order_number, tray)
        ticket.is_checked = True
        ticket.secondary_note = None
        sec.log_accepted(self.requirements, tray, TICKET_KIND, order_number, display)
        self.debug.ticket(tray_id, "ticket_extra", frame_crop, dt_boxes, rec_res, order_number,
                          parsed_items, accepted=False, outcome="小傳票已開單，大傳票是副票：只記錄不合併",
                          tray=tray)

    def _failed_extra(self, tray, tray_id, target, order_number, why: str, secondary: bool,
                      log: bool = True, detail: str = "") -> None:
        """候選大傳票這次沒讀出能用的內容：重讀，讀 max_attempts 次都沒有就先放下（留在清單裡追蹤、
        不再送 OCR，被挪動才再讀一次；readers/paper_retry.py）。
        以前是從清單拿掉，但紙還在原地，下一幀就變成一張全新的候選、排第一個又送 OCR，
        沒有菜單內容的那種紙會每秒插在貼紙前面重讀一次（2026-12-16 現場）。
        log=False = 呼叫端已經寫過原因（還是會寫「先放下」那一行）"""
        target.empty_reads += 1
        gave_up = target.empty_reads >= self.max_attempts
        if gave_up:
            give_up(target)
        else:
            target.stable_frames = 0
        n = f"{target.empty_reads}/{self.max_attempts}"
        then = f"讀 {n} 次仍沒有，先放下（挪動後再讀一次）" if gave_up else f"等待重讀（第 {n} 次）"
        if secondary:
            if log:   # 單號對不上的副票，呼叫端的 log_rejected 已經寫過
                sec.sec_log("讀取", f"{why}，{then}｜候選大傳票 {order_number}，{sec.primary_text(tray)}{detail}")
        elif log or gave_up:
            (logger.warning if gave_up else logger.info)(
                f"[tray_state_machine] tray={tray_id} 第二張 ticket 單號 {order_number} {why}，{then}{detail}")

    def apply_extra_ticket_result(self, tray, tray_id, frame_crop, dt_boxes, rec_res, is_flip, task_bbox,
                                  target=None):
        target = find_task_item(tray.extra_tickets, task_bbox, target)
        if target is None:
            return
        target.is_ocr_busy = False
        target.last_result_mono = time.monotonic()

        if target.is_ticket_merged:
            logger.info(
                f"[tray_state_machine] tray={tray_id} 候選 ticket 早已合併過(is_ticket_merged=True)，"
                f"視為遲到的重複 OCR 結果，忽略內容、僅確認狀態"
            )
            target.missing_count = 0
            target.is_missing = False
            target.has_notified_missing = False
            return

        parsed_items, order_number = self.order_parser.parse(frame_crop, dt_boxes, rec_res, is_flip)

        dbg_ev = self.debug.ticket(tray_id, "ticket_extra", frame_crop, dt_boxes, rec_res, order_number,
                                   parsed_items, accepted=False, outcome="(處理中)", tray=tray)

        # 小傳票開的單：大傳票全部是副票，候選票照同一套規則判斷，但只記在紙上、不進訂單
        secondary = tray.opened_by == STUB_KIND

        # 候選票的三條規則（別筆訂單 / 被移動 / 另一張紙）見 readers/candidates.py，大小傳票共用
        verdict, info = classify_candidate(tray, TICKET_KIND, target, order_number)
        if verdict == OTHER_ORDER:
            if secondary:
                # 主號跟主票（小傳票）不同 = 別筆訂單，不拿來比對
                sec.log_rejected(tray, TICKET_KIND, target, order_number,
                                 sec.same_order_as_primary(tray, order_number)[1])
            else:
                logger.warning(f"[tray_state_machine] 第二張 ticket 單號 {order_number} 與目前訂單 {tray.order_number} 不同，忽略合併")
            self.debug.set(dbg_ev, outcome=f"忽略: 單號 {order_number} 與目前訂單 {tray.order_number} 不同（別筆訂單 / 單號未確認）")
            # 不能從清單拿掉：紙還在原地，下一幀會變成一張全新的候選、又排第一個送 OCR
            self._failed_extra(tray, tray_id, target, order_number, "單號對不上目前訂單", secondary, log=False)
            return

        if verdict == MOVED:
            anchor = info
            msg = (f"候選 ticket 單號 {order_number} "
                   f"從沒跟同號的既有傳票同時出現，判定為同一張票被移動："
                   f"位置接回{'主位' if anchor is tray.ticket else '已合併的候選票'}"
                   f"(missing_count={anchor.missing_count})，不加品項")
            if secondary:
                sec.sec_log("讀取", f"同一張被移動，位置接回｜大傳票 {order_number}，{sec.primary_text(tray)}")
            else:
                logger.info(f"[tray_state_machine] tray={tray_id} {msg}")
            anchor_moved(anchor, target)
            self.debug.set(dbg_ev, outcome="同一張票被移動：位置接回既有傳票，不加品項")
            tray.extra_tickets.remove(target)
            return

        if not parsed_items:
            # 確定是另一張紙但一個品項都沒讀到：當成讀取失敗，重讀，讀 N 次都沒有就先放下。
            # 合併一份空內容會把它標成已處理，之後就再也不會重讀。
            self.debug.set(dbg_ev, outcome="讀取失敗: 另一張紙但沒有解析出任何品項")
            self._failed_extra(tray, tray_id, target, order_number, "沒有解析出品項", secondary)
            return

        anomaly = self.find_anomaly(parsed_items)
        if anomaly:
            # 只作廢這張候選票的這次讀取，進行中的訂單不動；重讀，讀 N 次都異常就先放下
            self.debug.set(dbg_ev, outcome=f"讀取失敗: 內容異常（{anomaly}）")
            self._failed_extra(tray, tray_id, target, order_number, f"內容異常（{anomaly}）", secondary,
                               detail=f"｜解析={parsed_items}")
            return

        reason = info
        if secondary:
            display = record_secondary(self.requirements, target, parsed_items, order_number, tray)
            sec.log_accepted(self.requirements, tray, TICKET_KIND, order_number, display,
                             reason=f"候選票：{reason}")
            self.debug.set(dbg_ev, outcome=f"副票（大傳票）{reason}：只記錄不合併")
            return

        # --- 另一張紙：品項疊加 ---
        logger.info(f"[tray_state_machine] tray={tray_id} 候選 ticket 單號 {order_number} 判定為{reason}，合併品項")
        merge_into_order(self.requirements, self.bus, tray, tray_id, target, parsed_items, order_number,
                         label="ticket")
        self.debug.set(dbg_ev, tray=tray, accepted=True, outcome=f"合併品項：{reason}")
