"""
readers/paper_retry.py
======================
讀不出內容的傳票（大傳票 / 小傳票）：放棄、換 ROI 內別張讀、被挪動再讀一次。

2026-12-16 現場：ROI 裡同時有好幾張紙，其中一張是沒有菜單內容的小傳票（只印控え番号 /
注文番号的那一聯）。以前一張紙讀不出內容的處理是「丟掉、重新偵測」，但紙還在原地，
下一幀就被當成一張全新的紙（次數從 0 算、排隊順序最優先）又送 OCR，永遠讀不完：
  * 還沒開單：它佔著主位（tray.stub / tray.ticket）一直重讀，候選清單裡有菜單的那張
    在 WAITING_TICKET 根本不送 OCR —— 這一單就廢了
  * 已開單：它當候選（extra_*）每 1 秒左右重讀一次，每次都插在貼紙前面（跟貼紙排序
    修過的插隊問題同一種）
所以現在讀失敗記在那張紙上、紙留著繼續追蹤：

  1. 一張紙連續讀 N 次沒有有效內容（沒品項、內容異常、候選票單號對不上 / 讀不到）就「放棄」：
     記下放棄時的位置，之後不再送 OCR。N：大傳票 config.yaml order_guard.ticket_max_attempts，
     小傳票 stub_ticket.yaml max_attempts（兩個分開設，2026-12-16 使用者決定）。
  2. 還沒開單時主位放棄了：換 ROI 內同一類還沒放棄的候選，照出現時間最早的先（rotate）。
     沒有還沒試過的：失敗池裡最早放棄的那張再讀一次（輪流）；只有它一張就它自己再讀一次。
     所以 ROI 裡只有一張紙時跟以前一樣一直重讀（讀不到就是讀不到，沒有別張可換，
     也沒有貼紙會被拖慢）。
  3. 已開單後放棄的候選就一直放著，不跟貼紙搶 OCR。
  4. 不管有沒有開單，放棄的紙被挪動（中心離開放棄時的位置超過框短邊的
     order_guard.retry_moved_ratio）就再讀一次，又讀不出來就回到失敗池（使用者決定）。
     紙整張離開畫面再放回來是一張新的紙，次數重算。
小傳票開單後的主位、大傳票開的單裡的小傳票（副票）原本就有讀取次數上限，不走這裡。
"""

from __future__ import annotations

import time
from typing import List, Optional

from loguru import logger

from logic.geometry import center_shift_ratio
from logic.models import KIND_LABEL, STUB_KIND, TICKET_KIND, TrackedItem, Tray


def is_given_up(item: Optional[TrackedItem]) -> bool:
    return item is not None and item.gave_up_mono is not None


def give_up(item: TrackedItem) -> None:
    """這張紙讀了 N 次都沒內容：記下位置，之後不再送 OCR（ocr_candidates 會跳過）"""
    item.gave_up_bbox = tuple(item.bbox)
    item.gave_up_mono = time.monotonic()
    item.stable_frames = 0


def _present(item: TrackedItem) -> bool:
    """還在畫面上（候選票被判定離開、或已經離開的不算）"""
    return not item.is_missing and not item.departed and item.missing_count == 0


class PaperRetry:
    def __init__(self, ticket_max_attempts: int, stub_max_attempts, moved_ratio: float):
        """stub_max_attempts：callable，回傳小傳票的 max_attempts（小傳票功能關閉時不會用到）"""
        self.ticket_max_attempts = max(1, int(ticket_max_attempts))
        self._stub_max_attempts = stub_max_attempts
        self.moved_ratio = float(moved_ratio)

    @property
    def stub_max_attempts(self) -> int:
        return max(1, int(self._stub_max_attempts()))

    # ------------------------------------------------------------
    # 再給一次機會
    # ------------------------------------------------------------
    def regrant(self, tray: Tray, kind: str, item: TrackedItem) -> None:
        """清掉放棄記號，次數退回「剩最後一次」：再讀一次，又讀不出來就再放棄"""
        item.gave_up_bbox = None
        item.gave_up_mono = None
        if kind == TICKET_KIND:
            item.empty_reads = self.ticket_max_attempts - 1
        else:
            stub = tray.find_stub(item)
            if stub is not None:
                stub.attempts = self.stub_max_attempts - 1

    def _regrant_moved(self, tray_id: str, tray: Tray) -> None:
        papers = [(TICKET_KIND, t) for t in tray.group_items(TICKET_KIND)] + \
                 [(STUB_KIND, t) for t in tray.group_items(STUB_KIND)]
        for kind, item in papers:
            if not is_given_up(item) or item.is_ocr_busy or not _present(item):
                continue
            shift = center_shift_ratio(item.gave_up_bbox, item.bbox)
            if shift > self.moved_ratio:
                self.regrant(tray, kind, item)
                logger.info(
                    f"[傳票重讀] tray={tray_id} 已放棄的{KIND_LABEL[kind]}被挪動"
                    f"（位移 {shift:.0%} > 框短邊 {self.moved_ratio:.0%}），靜止後再讀一次"
                )

    # ------------------------------------------------------------
    # 還沒開單：主位放棄了就換別張
    # ------------------------------------------------------------
    @staticmethod
    def _waiting(items: List[TrackedItem]) -> Optional[TrackedItem]:
        """還沒試過（沒放棄、沒讀出內容）而且還在畫面上的，出現最早的那張"""
        waiting = [t for t in items
                   if not is_given_up(t) and not t.is_ticket_merged and not t.is_ocr_busy and _present(t)]
        return min(waiting, key=lambda t: t.first_seen_mono) if waiting else None

    @staticmethod
    def _oldest_given_up(items: List[TrackedItem]) -> Optional[TrackedItem]:
        given = [t for t in items if is_given_up(t) and not t.is_ticket_merged and _present(t)]
        return min(given, key=lambda t: t.gave_up_mono) if given else None

    def _rotate(self, tray_id: str, tray: Tray, kind: str) -> None:
        if kind == TICKET_KIND:
            cur = tray.ticket
            extras = list(tray.extra_tickets)
        else:
            cur = tray.stub.item if tray.stub is not None else None
            extras = [s.item for s in tray.extra_stubs
                      if s.result is None]
        if cur is None or not is_given_up(cur) or cur.is_ocr_busy:
            return
        label = KIND_LABEL[kind]
        nxt = self._waiting(extras)
        if nxt is not None:
            why = "換 ROI 內還沒讀過的那張（出現最早的先）"
        else:
            nxt = self._oldest_given_up(extras)
            if nxt is None:
                # ROI 裡只有這一張：沒有別張可換，它自己再讀一次（跟以前一樣一直重讀）。
                # 每讀兩次就會走到這裡，寫 DEBUG 就好；真的換紙才寫 WARNING
                self.regrant(tray, kind, cur)
                logger.debug(f"[傳票輪替] tray={tray_id} {label}讀不出內容、ROI 內沒有別張{label}，這張再讀一次")
                return
            self.regrant(tray, kind, nxt)
            why = "ROI 內每張都試過了，換最早放棄的那張再讀一次"
        self._swap(tray, kind, nxt)
        logger.warning(
            f"[傳票輪替] tray={tray_id} 主位{label}讀不出內容，先放下，{why}"
            f"｜ROI 內{label} {1 + len(extras)} 張"
        )

    @staticmethod
    def _swap(tray: Tray, kind: str, nxt: TrackedItem) -> None:
        """nxt 換到主位，原本主位那張降成候選繼續追蹤（還沒開單，候選不送 OCR）"""
        if kind == TICKET_KIND:
            tray.extra_tickets.remove(nxt)
            tray.extra_tickets.append(tray.ticket)
            tray.ticket = nxt
        else:
            stub = tray.find_stub(nxt)
            tray.extra_stubs.remove(stub)
            tray.extra_stubs.append(tray.stub)
            tray.stub = stub

    # ------------------------------------------------------------
    def step(self, tray_id: str, tray: Tray, stub_enabled: bool) -> None:
        """每幀呼叫（TrayStateMachine.rotate_failed_papers），在列 OCR 候選之前"""
        self._regrant_moved(tray_id, tray)
        if tray.opened_by is not None:
            return
        self._rotate(tray_id, tray, TICKET_KIND)
        if stub_enabled:
            self._rotate(tray_id, tray, STUB_KIND)
