"""
readers/stub.py
===============
小傳票（stub / small_order_ticket）的 OCR 結果套用：獨立開單、副票記錄、候選小傳票、大小傳票比對。

一筆訂單的主票 / 副票用類別分（Tray.opened_by）：先開單的那一類是主票，另一類是副票。
- apply_stub_result : 主位小傳票。訂單還沒開（WAITING_TICKET/CHECKING_TICKET 且 expected_items
  為空）就由它開單：展開品項、WAITING_STICKERS、TICKET_READY、事件錄影、DebugSheet。
  大傳票已經開單的話，小傳票是副票：展開結果只記在這張紙上（record_secondary），不動訂單。
- apply_extra_stub_result : 候選小傳票（同一筆訂單的第二張以後），規則跟大傳票候選票相同
  （readers/candidates.py）：小傳票開的單就合併進訂單，大傳票開的單只記錄。
- verify_cross : 主票、副票兩類都讀出內容時，比對品項，寫 log（[副票][傳票比對]），不影響訂單。
副票的前提（主號跟主票相同才比對）、每張貼紙的副票比對、訂單結束那一行都在 readers/secondary.py。
讀了 max_attempts 次都沒內容的紙先放下、換 ROI 內別張（readers/paper_retry.py）。
"""

from __future__ import annotations

import json
import time
from collections import Counter
from typing import List, Optional, Tuple
from loguru import logger

from logic.models import KIND_LABEL, STUB_KIND, TICKET_KIND, Tray, TrayState
from logic.order_requirements import OrderRequirements
from logic.readers import cancellations
from logic.readers import secondary as sec
from logic.readers.base import find_task_item
from logic.readers.candidates import (
    MOVED, OTHER_ORDER, anchor_moved, classify_candidate, merge_into_order, record_secondary,
)
from logic.readers.debug_hooks import NO_DEBUG
from logic.readers.paper_retry import give_up
from logic.text_utils import normalize_text
from utils.clip_video import get_now_iso_str


class StubReader:
    def __init__(
        self,
        stub_parser=None,
        rec_pred=None,
        bus=None,
        requirements: Optional[OrderRequirements] = None,
        ticket_index=None,
        max_item_qty: int = 0,
        on_recording_start=None,
    ):
        self.stub_parser = stub_parser
        self.rec_pred = rec_pred
        self.bus = bus
        self.requirements = requirements
        self.ticket_index = ticket_index
        self.max_item_qty = int(max_item_qty or 0)
        if stub_parser is not None and self.max_item_qty > 0:
            stub_parser.max_item_qty = self.max_item_qty      # 數量欄補救的候選上限跟這個一致
        self.on_recording_start = on_recording_start or (lambda reason="": None)
        self.debug = NO_DEBUG

    def _canonical_ticket_name(self, name: Optional[str]) -> Optional[str]:
        if not name:
            return None
        norm = normalize_text(str(name), ignore_space=True)
        if not norm:
            return None
        if self.ticket_index is not None:
            return self.ticket_index.canonical_or_self(norm)
        return norm

    def find_anomaly(self, parsed_items) -> Optional[str]:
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

    @staticmethod
    def _build_debug_rows(parse) -> List[dict]:
        out: List[dict] = []
        for it in getattr(parse, "items", []) or []:
            raw_label = f"{it.pos_code or '-'} {it.raw_name or ''}".strip()
            if not it.name:
                status = "no_match"
            elif it.quantity is None:
                status = "qty_unconfirmed"
            else:
                status = "ok"
            if it.name_source in ("pos_exact", "pos_override_conflict"):
                score_val = float(it.pos_conf) * 100.0 if it.pos_conf else float(it.score or 0.0)
            else:
                score_val = float(it.score) if it.score else float(it.pos_conf or 0.0) * 100.0
            out.append({
                "raw": raw_label,
                "name": it.name,
                "score": score_val,
                "qty": it.quantity,
                "qty_src": it.qty_source,
                "status": status,
                "box_idx": [],
            })
        return out

    def _parse_stub(self, stub, target_item, dt_boxes, rec_res, is_flip, frame_crop):
        """解析一張小傳票，回傳 (parse, parsed_items, anomaly, debug_rows)。parsed_items 已換成代表菜名"""
        stub.attempts += 1
        stub.ocr_res = list(rec_res) if rec_res else []

        parse = self.stub_parser.parse(
            dt_boxes,
            rec_res,
            img=frame_crop,
            rec_pred=self.rec_pred,
            is_flip=is_flip,
        )
        stub.fallback_rects = list(getattr(parse, "fallback_rects", []) or [])
        stub.pos_rescued = list(getattr(parse, "pos_rescued_polys", []) or [])
        debug_rows = self._build_debug_rows(parse)

        parsed_items: List[Tuple[str, Optional[int]]] = []
        for it in getattr(parse, "items", []) or []:
            canon = self._canonical_ticket_name(it.name)
            if canon:
                # POS 左邊印「消」的取消列：數量記成負數（readers/cancellations.py）
                qty = cancellations.to_cancel_qty(it.quantity, f"小傳票取消列 {canon}") \
                    if getattr(it, "cancelled", False) else it.quantity
                parsed_items.append((canon, qty))

        anomaly = self.find_anomaly(parsed_items)
        if anomaly:
            parsed_items = []
        if not parse.ok:
            parsed_items = []
        return parse, parsed_items, anomaly, debug_rows

    def _log_parse(self, tray_id: str, stub, parse) -> None:
        items_str = (
            "、".join(
                f"{it.name or it.raw_name}({it.pos_code or '-'}[{it.pos_source}]"
                f"{'，POS存疑' if getattr(it, 'pos_uncertain', False) else ''})"
                f"×{it.quantity if it.quantity is not None else '?'}[{it.qty_source}"
                f"{'，數量存疑' if getattr(it, 'qty_uncertain', False) else ''}]"
                f"{'（取消）' if getattr(it, 'cancelled', False) else ''}"
                for it in parse.items
            )
            or "（無品項）"
        )
        logger.info(
            f"[客戶聯解析結果] tray={tray_id} 單號={parse.ticket_no}[{parse.ticket_no_source}] "
            f"時間={parse.time_str}｜{items_str}"
        )
        # logger.info(
        #     f"[客戶聯 JSON] tray={tray_id} {json.dumps(stub.order_json, ensure_ascii=False)}"
        # )
        logger.info(
            f"[客戶聯 易讀] tray={tray_id}\n{parse.to_readable_yaml()}"
        )

    def apply_stub_result(
        self,
        tray: Tray,
        tray_id: str,
        dt_boxes,
        rec_res,
        is_flip,
        task_bbox,
        target=None,
        frame_crop=None,
    ) -> None:
        """主位小傳票（Tray.stub）的 OCR 結果：訂單還沒開就開單，大傳票開的單就當副票記錄"""
        stub = tray.stub
        if stub is None:
            return

        target_item = find_task_item([stub.item], task_bbox, target) or stub.item
        target_item.is_ocr_busy = False
        target_item.last_result_mono = time.monotonic()

        if self.stub_parser is None:
            return

        parse, parsed_items, anomaly, debug_rows = self._parse_stub(
            stub, target_item, dt_boxes, rec_res, is_flip, frame_crop)
        if anomaly:
            logger.warning(
                f"[stub_guard] tray={tray_id} 小傳票內容異常（{anomaly}），作廢重讀"
            )

        max_att = getattr(getattr(self.stub_parser, "cfg", None), "max_attempts", 3)
        if not parsed_items:
            outcome = f"小傳票異常作廢: {anomaly}" if anomaly else "小傳票解析失敗：無有效品項"
            self.debug.ticket(
                tray_id, "ticket", frame_crop, dt_boxes, rec_res,
                getattr(parse, "ticket_no", None) or "000", parsed_items,
                accepted=False, outcome=outcome,
                tray=tray, rows=debug_rows,
            )
            gave_up = stub.attempts >= max_att
            if gave_up and tray.opened_by == TICKET_KIND:
                target_item.is_checked = True   # 副票：不再讀
            elif gave_up:
                # 還沒開單：先放下這張（留著追蹤、不再送 OCR），換 ROI 內別張小傳票讀
                # （TrayStateMachine.rotate_failed_papers）。以前是標成已讀、LogicEngine 再把主位清掉，
                # 但紙還在原地，下一幀又變成全新的主位從 0 次讀起，有菜單的那張永遠輪不到（2026-12-16 現場）
                give_up(target_item)
            else:
                target_item.stable_frames = 0
            if tray.opened_by == TICKET_KIND:
                # 大傳票開的單：這張是副票
                why = f"內容異常（{anomaly}）" if anomaly else "沒有讀出有效內容"
                target_item.secondary_note = f"小傳票（{why}）"
                sec.sec_log("讀取", f"{why}，" + (f"讀 {stub.attempts} 次仍失敗，不再重讀" if gave_up
                                                  else f"等待重讀（第 {stub.attempts}/{max_att} 次）")
                            + f"｜小傳票，{sec.primary_text(tray)}")
            elif gave_up:
                logger.info(
                    f"[傳票輪替] tray={tray_id} 小傳票 {getattr(parse, 'ticket_no', None) or '-'} 讀 "
                    f"{stub.attempts}/{max_att} 次都沒讀出有效內容，先放下這張"
                )
            else:
                logger.info(
                    f"[stub] tray={tray_id} 客戶聯未讀出有效內容（{stub.attempts}/{max_att}），等待重送"
                )
            return

        order_not_opened = (
            tray.state in (TrayState.WAITING_TICKET, TrayState.CHECKING_TICKET)
            and not tray.expected_items
        )

        # 有 POS 重讀裁決後仍不確定的列（stub_parser._check_pos）：還沒開單、還有重讀次數，就先不開單，
        # 等穩定後換一幀再讀（挑幀會重新挑）。最後一次仍不確定才照樣開單，log 標「POS存疑」
        uncertain = [it for it in parse.items
                     if getattr(it, "pos_uncertain", False) or getattr(it, "qty_uncertain", False)]
        tno_unc = bool(getattr(parse, "ticket_no_uncertain", False))
        if (uncertain or tno_unc) and order_not_opened:
            names = "、".join(
                f"{it.name or it.raw_name}({'POS ' + (it.raw_pos or it.pos_code or '-') if getattr(it, 'pos_uncertain', False) else ''}"
                f"{'、' if getattr(it, 'pos_uncertain', False) and getattr(it, 'qty_uncertain', False) else ''}"
                f"{'數量' if getattr(it, 'qty_uncertain', False) else ''})"
                for it in uncertain)
            if tno_unc:
                names = (names + "、" if names else "") + f"單號（{getattr(parse, 'ticket_no_note', '')}）"
            if stub.attempts < max_att:
                logger.warning(
                    f"[stub] tray={tray_id} 小傳票有不確定的內容（{names}），"
                    f"先不開單、換一幀重讀（第 {stub.attempts}/{max_att} 次）"
                )
                self.debug.ticket(
                    tray_id, "ticket", frame_crop, dt_boxes, rec_res,
                    getattr(parse, "ticket_no", None) or "000", parsed_items,
                    accepted=False, outcome=f"POS / 數量 / 單號不確定，換一幀重讀",
                    tray=tray, rows=debug_rows,
                )
                target_item.stable_frames = 0
                return
            logger.warning(
                f"[stub] tray={tray_id} 小傳票讀 {stub.attempts}/{max_att} 次仍有不確定的內容"
                f"（{names}），照樣開單"
            )

        stub.result = parse
        target_item.is_checked = True
        stub.order_json = parse.to_order_json()
        self._log_parse(tray_id, stub, parse)

        if order_not_opened and self.requirements is not None:
            expanded_expected_items, expected_items_list, combos, report_alias = (
                self.requirements.expand_parsed_items(
                    cancellations.net_single_paper(parsed_items, f"tray={tray_id} 小傳票開單"))
            )
            tray.expected_items = expanded_expected_items
            tray.expected_items_display = expected_items_list
            tray.report_alias = report_alias
            tray.optional_items = dict(self.requirements.last_optional_items)
            target_item.contributed_combos = combos
            target_item.contributed_display = list(expected_items_list)
            target_item.is_ticket_merged = True
            tray.opened_by = STUB_KIND   # 小傳票是主票；之後的大傳票都是副票，只記 log
            self.requirements.recompute_expected_combos(tray)
            tray.state = TrayState.WAITING_STICKERS
            tray.ticket_crop = frame_crop
            order_number = "000" if not parse.ticket_no else str(parse.ticket_no)
            tray.order_number = order_number
            target_item.order_number = order_number
            target_item.parsed_items = list(parsed_items)
            tray.start_time_str = get_now_iso_str(time.time(), utc=False)
            tray.order_started_mono = time.monotonic()

            self.requirements.log_mapping(
                tray_id, order_number, expected_items_list, tag="（小傳票開單）"
            )

            payload = {
                "tray_id": tray_id,
                "status": "TICKET_READY",
                "expected_items": expected_items_list,
                "order_number": order_number,
            }
            if len(getattr(tray, "expected_combos", []) or []) > 1:
                payload["item_combos"] = [dict(c) for c in tray.expected_combos]
            unconfirmed = getattr(self.requirements, "last_unconfirmed_quantity", []) or []
            if unconfirmed:
                payload["unconfirmed_quantity"] = list(unconfirmed)
                logger.warning(
                    f"[stub] tray={tray_id} 小傳票有 {len(unconfirmed)} 個品名數量未確認: {unconfirmed}"
                )
            if self.requirements.last_substitutions:
                payload["substitutions"] = list(self.requirements.last_substitutions)
            if self.requirements.last_unattached_modifiers:
                payload["unattached_modifiers"] = list(self.requirements.last_unattached_modifiers)
            if self.bus is not None:
                self.bus.publish_det_status(payload)
            if getattr(getattr(self.stub_parser, "cfg", None), "display_only", False):
                logger.warning(
                    f"[小傳票展示模式] tray={tray_id} 單號 {order_number} 已送 TICKET_READY，"
                    f"之後不讀貼紙、不比對，抽走小傳票收單"
                )

            tray.record_session_id = self.on_recording_start(reason=f"stub_confirmed:{tray_id}")
            self.debug.ticket(
                tray_id, "ticket", frame_crop, dt_boxes, rec_res,
                order_number, parsed_items,
                accepted=True, outcome="小傳票確認 → TICKET_READY",
                tray=tray, rows=debug_rows,
            )
        else:
            # 大傳票開的單：小傳票是副票。主號跟主票相同才比對，展開結果只記在這張紙上
            order_number = str(parse.ticket_no) if parse.ticket_no else "000"
            same, why = sec.same_order_as_primary(tray, order_number)
            if not same:
                retry = stub.attempts < max_att
                if retry:
                    # 單號可能讀錯：退回未讀狀態，穩定後再讀（跟讀不出內容同一套重試）
                    stub.result = None
                    stub.order_json = None
                    target_item.is_checked = False
                    target_item.stable_frames = 0
                sec.log_rejected(tray, STUB_KIND, target_item, order_number, why,
                                 retry=f"第 {stub.attempts}/{max_att} 次" if retry else None)
                self.debug.ticket(
                    tray_id, "ticket_extra", frame_crop, dt_boxes, rec_res,
                    order_number, parsed_items,
                    accepted=False, outcome=f"副票（小傳票）{why}，不比對",
                    tray=tray, rows=debug_rows,
                )
                return
            if self.requirements is not None:
                display = record_secondary(self.requirements, target_item, parsed_items, order_number, tray)
            else:
                target_item.order_number = order_number
                target_item.parsed_items = list(parsed_items)
                display = []
            target_item.secondary_note = None
            sec.log_accepted(self.requirements, tray, STUB_KIND, order_number, display)
            self.debug.ticket(
                tray_id, "ticket_extra", frame_crop, dt_boxes, rec_res,
                order_number, parsed_items,
                accepted=False, outcome="大傳票已開單，小傳票是副票：只記錄不合併",
                tray=tray, rows=debug_rows,
            )
        self.verify_cross(tray)

    def apply_extra_stub_result(
        self,
        tray: Tray,
        tray_id: str,
        dt_boxes,
        rec_res,
        is_flip,
        task_bbox,
        target=None,
        frame_crop=None,
    ) -> None:
        """候選小傳票（Tray.extra_stubs）：跟大傳票候選票同一套規則判斷（readers/candidates.py）。

        小傳票開的單 → 同一筆訂單的另一張就合併進訂單、重送 TICKET_READY；
        大傳票開的單 → 小傳票是副票，只記在紙上。
        """
        items = [s.item for s in tray.extra_stubs]
        target_item = find_task_item(items, task_bbox, target)
        stub = tray.find_stub(target_item) if target_item is not None else None
        if stub is None or stub not in tray.extra_stubs:
            return
        target_item.is_ocr_busy = False
        target_item.last_result_mono = time.monotonic()

        if target_item.is_ticket_merged:
            logger.info(
                f"[stub] tray={tray_id} 候選小傳票早已處理過，視為遲到的重複 OCR 結果，忽略內容、僅確認狀態"
            )
            target_item.missing_count = 0
            target_item.is_missing = False
            target_item.has_notified_missing = False
            return
        if self.stub_parser is None:
            return

        parse, parsed_items, anomaly, debug_rows = self._parse_stub(
            stub, target_item, dt_boxes, rec_res, is_flip, frame_crop)
        order_number = str(parse.ticket_no) if parse.ticket_no else None
        secondary = tray.opened_by == TICKET_KIND
        dbg = dict(tray=tray, rows=debug_rows)

        max_att = getattr(getattr(self.stub_parser, "cfg", None), "max_attempts", 3)

        def drop(outcome: str, accepted: bool = False) -> None:
            self.debug.ticket(tray_id, "ticket_extra", frame_crop, dt_boxes, rec_res,
                              order_number or "000", parsed_items, accepted=accepted,
                              outcome=outcome, **dbg)
            tray.extra_stubs.remove(stub)

        def failed(outcome: str) -> str:
            """這次沒讀出能用的內容：重讀，讀 max_attempts 次都沒有就先放下（留在清單裡追蹤、不再送 OCR，
            被挪動才再讀一次；readers/paper_retry.py）。以前是從清單拿掉，但紙還在原地，下一幀就變成
            全新的候選、排第一個又送 OCR，沒有菜單內容的那聯每秒插在貼紙前面重讀（2026-12-16 現場）。
            回傳寫 log 用的「接下來怎麼做」"""
            self.debug.ticket(tray_id, "ticket_extra", frame_crop, dt_boxes, rec_res,
                              order_number or "000", parsed_items, accepted=False, outcome=outcome, **dbg)
            n = f"{stub.attempts}/{max_att}"
            if stub.attempts >= max_att:
                give_up(target_item)
                return f"讀 {n} 次仍沒有，先放下（挪動後再讀一次）"
            target_item.stable_frames = 0
            return f"等待重讀（第 {n} 次）"

        verdict, info = classify_candidate(tray, STUB_KIND, target_item, order_number)
        if verdict == OTHER_ORDER:
            if secondary:
                sec.log_rejected(tray, STUB_KIND, target_item, order_number,
                                 sec.same_order_as_primary(tray, order_number)[1])
            then = failed(f"忽略: 單號 {order_number} 與目前訂單 {tray.order_number} 不同（別筆訂單 / 單號未確認）")
            if not secondary:
                logger.warning(f"[stub] tray={tray_id} 第二張小傳票單號 {order_number} 與目前訂單 "
                               f"{tray.order_number} 不同，忽略合併，{then}")
            return

        if verdict == MOVED:
            anchor = info
            if secondary:
                sec.sec_log("讀取", f"同一張被移動，位置接回｜小傳票 {order_number}，{sec.primary_text(tray)}")
            else:
                logger.info(
                    f"[stub] tray={tray_id} 候選小傳票單號 {order_number} "
                    f"從沒跟同號的既有小傳票同時出現，判定為同一張被移動："
                    f"位置接回{'主位小傳票' if tray.stub is not None and anchor is tray.stub.item else '已合併的候選小傳票'}"
                    f"(missing_count={anchor.missing_count})，不加品項"
                )
            anchor_moved(anchor, target_item)
            drop("同一張小傳票被移動：位置接回既有小傳票，不加品項")
            return

        if not parsed_items:
            why = f"內容異常（{anomaly}）" if anomaly else "沒有解析出品項"
            then = failed(f"讀取失敗: 另一張小傳票但{why}")
            if secondary:
                sec.sec_log("讀取", f"{why}，{then}｜候選小傳票 {order_number}，{sec.primary_text(tray)}")
            else:
                logger.warning(f"[stub] tray={tray_id} 第二張小傳票單號 {order_number} {why}，{then}")
            return

        stub.result = parse
        stub.order_json = parse.to_order_json()
        target_item.is_checked = True
        self._log_parse(tray_id, stub, parse)
        reason = info

        if secondary or self.requirements is None:
            display = record_secondary(self.requirements, target_item, parsed_items, order_number, tray) \
                if self.requirements is not None else []
            sec.log_accepted(self.requirements, tray, STUB_KIND, order_number, display,
                             reason=f"候選票：{reason}")
            self.debug.ticket(tray_id, "ticket_extra", frame_crop, dt_boxes, rec_res, order_number,
                              parsed_items, accepted=False,
                              outcome=f"副票（小傳票）{reason}：只記錄不合併", **dbg)
        else:
            logger.info(f"[stub] tray={tray_id} 候選小傳票單號 {order_number} 判定為{reason}，合併品項")
            merge_into_order(self.requirements, self.bus, tray, tray_id, target_item, parsed_items,
                             order_number, label="小傳票")
            self.debug.ticket(tray_id, "ticket_extra", frame_crop, dt_boxes, rec_res, order_number,
                              parsed_items, accepted=True, outcome=f"合併品項：{reason}", **dbg)
        self.verify_cross(tray)

    def verify_cross(self, tray: Tray) -> None:
        """主票、副票兩類都讀出內容時，比對品項並寫 log（不影響訂單狀態與完成判定）。

        主票那一類 = 開單的那一類（大傳票或小傳票）全部算進來的紙；副票那一類 = 通過單號前提
        （主號跟主票相同，readers/secondary.py）算進來的紙，所以這裡不用再比單號。
        品名兩邊都先換成代表名：小傳票 POS 命中時帶的是 menus_mapping 原文
        （'牛丼･並 つゆだく' vs '牛丼・並つゆだく'），直接比永遠不一致。
        """
        if tray.opened_by is None:
            return
        prim = [t for t in tray.accepted_items(tray.opened_by) if t.parsed_items]
        sec_papers = sec.accepted_secondary(tray)
        if not prim or not sec_papers:
            return

        def count(items):
            cnt, unconfirmed = Counter(), []
            for t in items:
                for name, qty in t.parsed_items:
                    canon = self._canonical_ticket_name(name) or name
                    if qty is None:
                        unconfirmed.append(canon)
                        cnt[canon] += 1
                    else:
                        cnt[canon] += int(qty)   # 取消列是負數，加總就是扣完的數量
            return +cnt, unconfirmed

        p_cnt, p_unc = count(prim)
        s_cnt, s_unc = count(sec_papers)
        missing = dict(p_cnt - s_cnt)
        extra = dict(s_cnt - p_cnt)
        p_label, s_label = KIND_LABEL[tray.opened_by], KIND_LABEL[tray.secondary_kind]
        papers = (f"主票={p_label}({', '.join(str(t.order_number) for t in prim)}) "
                  f"副票={s_label}({', '.join(str(t.order_number) for t in sec_papers)})")
        unc = f"｜數量未確認 主票={p_unc} 副票={s_unc}" if p_unc or s_unc else ""
        # 每次傳票 OCR 回來都會呼叫，內容沒變就不重寫
        sig = f"{papers}|{sorted(p_cnt.items())}|{sorted(s_cnt.items())}|{p_unc}|{s_unc}"
        if sig == tray.secondary_cross_sig:
            return
        tray.secondary_cross_sig = sig
        if not missing and not extra:
            sec.sec_log("傳票比對", f"一致｜{papers}｜品項 {dict(p_cnt)}{unc}")
        else:
            sec.sec_log("傳票比對", f"不一致｜{papers}｜副票少 {missing}，副票多 {extra}"
                                    f"｜主票 {dict(p_cnt)}{unc}")
