"""
readers/sticker.py
==================
餐點貼紙的 OCR 結果怎麼套用到訂單：比對成功 -> 確認進度 / ITEM_CHECKED / TRAY_COMPLETED；
比對失敗 -> 錯誤品項確認次數、強證據、Unknown 通知（WRONG_ITEM_DETECTED）。

貼紙文字怎麼對到菜名是 StickerMatcher 的事（readers/sticker_matcher.py）；完成判定與
確認數交給 OrderRequirements。醬料包（偵測類別即身份）不經 OCR，但比對完同樣走
settle，由 TrayStateMachine.resolve_known_class_items 呼叫。
內容是從 TrayStateMachine 原封不動搬出來的。
"""

from __future__ import annotations

import time
from collections import Counter
from typing import Optional

from loguru import logger

from logic.models import Tray, TrackedItem, TrayState
from logic.order_requirements import OrderRequirements
from logic.readers import secondary
from logic.readers.base import find_task_item
from logic.readers.debug_hooks import NO_DEBUG


# 貼紙互換確認：新框出現的前後幾幀內，同名的已核對貼紙有過可疑的接回才算存疑（Tray.frame_no 幀數）。
# 2026-12-22 實驗機錄的兩次互換：可疑的接回跟新框出現差 0 幀與 4 幀
SWAP_WINDOW_FRAMES = 15
# 重讀讀不出字幾次就放棄確認、照舊流程
SWAP_MAX_TRIES = 2


def _is_subsequence(short: str, long: str) -> bool:
    """short 的每個字依序出現在 long 裡（可以不連續）。'黒カレー' 之於 '牛黒カレー'、'豚丼特盛' 之於 '豚丼超特盛'"""
    it = iter(long)
    return len(short) < len(long) and all(ch in it for ch in short)


def blocks_completion(ts) -> bool:
    """這張貼紙會不會擋住訂單完成。

    已成立的錯誤品項會擋（舊行為）。還在確認中、而且至少一次讀到「不在訂單內的
    品名」的也要擋：不然其他品項剛好在這時湊齊，訂單進 COMPLETED 後就不再送
    貼紙 OCR，這張真的放錯的貼紙永遠到不了確認次數，整筆被記成 OK。
    只讀不出菜名（Unknown）的不擋：那多半是字印得差、或根本不是貼紙。
    """
    return ts.is_wrong_item or any(kind == "WRONG" for kind, _ in ts.wrong_reads)


class StickerReader:
    def __init__(self, bus, sticker_matcher, requirements: OrderRequirements,
                 wrong_item_confirm: int = 0, wrong_item_strong_score: float = 0.0,
                 wrong_item_strong_conf: float = 0.9, date_label=None):
        self.bus = bus
        self.sticker_matcher = sticker_matcher
        self.requirements = requirements
        # 沙拉日期標籤（readers/date_label.py::DateLabelReader）。None = 關閉，貼紙全部照一般比對
        self.date_label = date_label

        # 錯誤品項確認次數（見 settle）。0 = 舊行為：第一次判錯就成立
        self.wrong_item_confirm = int(wrong_item_confirm or 0)
        if self.wrong_item_confirm > 0:
            logger.info(
                f"[wrong_confirm] 錯誤品項確認啟用：同一張貼紙連續 {self.wrong_item_confirm} 次"
                f"沒比對成功才通知前端；讀不出菜名的以 Unknown 通知，不擋完成、不寫 CSV"
            )
        # 強證據一次成立：比對分數 >= strong_score 且 rec 信心 >= strong_conf 的錯誤品名不必等滿次數。
        # 歷史 log 裡看錯字（模糊、遮擋）都落在模糊比對（分數 < 100），一字不差讀成別的菜名幾乎都是真的放錯。
        # 0 = 關閉（每次都要等滿 wrong_item_confirm 次）
        self.wrong_item_strong_score = float(wrong_item_strong_score or 0)
        self.wrong_item_strong_conf = float(wrong_item_strong_conf or 0)
        if self.wrong_item_confirm > 0 and self.wrong_item_strong_score > 0:
            logger.info(
                f"[wrong_confirm] 強證據一次成立：比對分數 >= {self.wrong_item_strong_score:g}"
                f" 且 rec 信心 >= {self.wrong_item_strong_conf:g}"
            )
        # 除錯總覽圖的收集 hooks，由 TrayStateMachine 注入；沒注入時是 no-op（見 readers/debug_hooks.py）
        self.debug = NO_DEBUG

    def apply_sticker_result(self, tray: Tray, tray_id: str, dt_boxes, rec_res, is_flip, task_bbox,
                             target=None, frame_crop=None):
        target_ts = find_task_item(tray.stickers, task_bbox, target)
        if target_ts is not None:
            target_ts.is_ocr_busy = False
            target_ts.last_result_mono = time.monotonic()
            if target_ts.swap_verify:
                self.resolve_swap(tray, tray_id, target_ts, dt_boxes, rec_res, is_flip, task_bbox, frame_crop)
                return
            if target_ts.is_checked:
                # 只有互換確認會送已核對的貼紙；確認在 OCR 途中被放棄（tracker._expire_swap_checks 會等 OCR 回來，
                # 正常不會走到這裡）時，結果不能當成一般讀取記到它身上
                logger.info(f"[貼紙互換] tray={tray.id} 已核對的 '{target_ts.item_name}' 重讀結果晚到，略過")
                if tray.state != TrayState.COMPLETED:
                    tray.state = TrayState.WAITING_STICKERS
                return

        # det 優先、參考圖輔助（readers/date_label.py）；det 一個字都沒讀到時也讓 CV 看一次
        label = self.date_label.read_with_cv(rec_res, frame_crop) if self.date_label is not None else None
        if label is not None:
            self.apply_date_label(tray, tray_id, target_ts, label, dt_boxes, rec_res, frame_crop)
            return

        matched_item = None
        match_status = "UNRECOGNIZED"

        if len(rec_res) > 0:
            matched_item, match_status = self.sticker_matcher.match(
                rec_res, dt_boxes, is_flip, tray.expected_items, tray.checked_items
            )

        if match_status in ("MATCHED", "WRONG_ITEM") and (
                self.moved_here(tray, target_ts, matched_item)
                or self.hold_for_swap_check(tray, target_ts, matched_item)):
            return

        raw_text = getattr(self.sticker_matcher, "last_raw_text", None) if len(rec_res) > 0 else None
        strong = match_status == "WRONG_ITEM" and self.is_strong_wrong(tray, matched_item)
        self.settle(tray, tray_id, target_ts, matched_item, match_status,
                    confirm=self.wrong_item_confirm, raw_text=raw_text, strong=strong)
        self.debug.sticker(tray, tray_id, target_ts, frame_crop, dt_boxes, rec_res, matched_item, match_status)

    def moved_here(self, tray: Tray, ts, name) -> bool:
        """ts 讀到訂單裡的 name：是不是那張已核對的同名貼紙被移到這裡來了。是就把位置接回
        那張（不計數、不判錯），移除 ts，回 True。醬料包（TrayStateMachine.resolve_known_class_items）也走這裡。

        貼紙被快速移動時，tracker 對不上舊框，新位置會建一個新的追蹤物件；舊的那張要
        sticker_missing_frame 幀（15 幀 ≈ 1.3 s）沒看到才算離開，這段期間它還算「在畫面上」：
          - 滿額時：新框在舊的離開前就讀完 wrong_item_confirm 次，被判成多一份
            （2026-11-06 實驗機單號 494，チーズ 1 份：移動後 0.9 s 內錯誤品項成立，舊框 1.3 s 後才離開）
          - 沒滿時：新框比對成功，checked_items 同時有新舊兩張，confirmed_counts 就被算成 2
        sticker_settle_frame 調小後新框讀得快，這兩種都更容易發生。
        計數規則是「同時在畫面上的份數」（confirmed_counts 取 high-water mark，兩份要同時出現
        才算 2），所以同名貼紙從沒同時出現過，不管是移動還是「包走一份、再放下一份」，都只算一份。
        判斷跟傳票一樣（readers/ticket.py::apply_extra_ticket_result）：一張紙同時只有一個框，
        兩張同名貼紙從沒在同一幀一起被偵測到（seen_with，由 tracker 記錄），就是同一張。
        """
        if ts is None or not name or ts.is_wrong_item:
            return False
        rname = self._report_name(tray, name)
        if name not in tray.expected_items and rname not in tray.expected_items:
            return False
        moved_from = [
            t for t in tray.stickers
            if t is not ts and t.is_checked and t.item_name == rname
            and t.missing_count > 0 and not t.has_notified_missing   # 這幀沒看到、還沒判定離開
            and id(t) not in ts.seen_with
        ]
        if not moved_from:
            return False
        self._reattach(tray, ts, min(moved_from, key=lambda t: t.missing_count),   # 剛被拿起來的那張消失最短
                       f"'{name}'，跟已核對的同名貼紙")
        return True

    # ------------------------------------------------------------------
    # 貼紙互換（2026-12-22 現場回報、實驗機錄影重現）
    #
    # tracker 只用 IoU 配對：B 被拿到 C、A 同時被放到 B 剛離開的位置，A 的框直接接上 B 的追蹤物件，
    # 身分還是「B、已核對」；C 的新框讀到 B，moved_here 找不到「消失中的 B」（B 的追蹤物件正被 A 撐著），
    # 結果判成多一份 B（或錯誤品項 B），A 的舊框倒數到了被當成拿走。畫面上其實一直是 A、B 各一張。
    # 同名的新框 + 同名的已核對貼紙剛有過可疑的接回 -> 先不算，重讀那張已核對的確認身分：
    #   讀到同名 -> 真的兩張同名，新框照舊流程讀
    #   讀到別的 -> 互換：B 的身分搬到新框的位置，原位當新的一張用這次結果走一般流程
    #               （是 A 就由 moved_here 接回 A 的舊框，不加計數、不判錯）
    # 確認期間已核對的貼紙不累計消失幀數（tracker），A 才不會在確認完之前被扣掉。
    # ------------------------------------------------------------------
    def hold_for_swap_check(self, tray: Tray, ts, name) -> bool:
        """ts（新框）讀到 name，畫面上有一張同名、剛被可疑接回的已核對 / 已判錯貼紙：先不算這次結果，
        讓那張重讀確認身分（TrayStateMachine.ocr_candidates 把它排第一個送）。是就回 True。"""
        if ts is None or not name or ts.first_frame < 0 or ts.is_checked:
            return False
        names = {name, self._report_name(tray, name)}
        suspects = [
            t for t in tray.stickers
            if t is not ts and (t.is_checked or t.is_wrong_item) and t.item_name in names
            and t.missing_count == 0 and not t.swap_verify and t.reassoc_frame >= 0
            and abs(t.reassoc_frame - ts.first_frame) <= SWAP_WINDOW_FRAMES
        ]
        if not suspects:
            return False
        s = max(suspects, key=lambda t: t.reassoc_frame)
        s.swap_verify, s.swap_since, s.swap_tries = True, tray.frame_no, 0
        ts.swap_hold = id(s)
        logger.info(
            f"[貼紙互換] tray={tray.id} 新框讀到 '{name}'，但畫面上同名的那張剛被接回過"
            f"（第 {s.reassoc_frame} 幀，新框第 {ts.first_frame} 幀出現），疑似互換：這次先不算，重讀那張確認身分"
        )
        if tray.state != TrayState.COMPLETED:
            tray.state = TrayState.WAITING_STICKERS
        return True

    def _identify(self, tray: Tray, rec_res, dt_boxes, is_flip, frame_crop) -> Optional[str]:
        """這次讀到的是哪個品名（日期標籤也算），讀不出來回 None。只認名字，不動訂單。"""
        label = self.date_label.read_with_cv(rec_res, frame_crop) if self.date_label is not None else None
        if label is not None:
            return self.date_label.label_item
        if not rec_res:
            return None
        item, status = self.sticker_matcher.match(rec_res, dt_boxes, is_flip, tray.expected_items, tray.checked_items)
        return item if status in ("MATCHED", "WRONG_ITEM") else None

    def resolve_swap(self, tray: Tray, tray_id: str, s, dt_boxes, rec_res, is_flip, task_bbox, frame_crop=None):
        """互換確認的重讀結果回來了（s = 身分存疑的那張已核對貼紙）。"""
        holders = [t for t in tray.stickers if t.swap_hold == id(s)]
        name = self._identify(tray, rec_res, dt_boxes, is_flip, frame_crop)

        def release(msg):
            logger.info(f"[貼紙互換] tray={tray.id} '{s.item_name}' {msg}")
            s.swap_verify = False
            s.reassoc_frame = -1
            for t in holders:
                t.swap_hold = None
            if tray.state != TrayState.COMPLETED:
                tray.state = TrayState.WAITING_STICKERS

        if not holders:
            return release("的身分確認結束：讀到同名的新框已經不在")
        if name is None:
            s.swap_tries += 1
            if s.swap_tries < SWAP_MAX_TRIES:
                logger.info(f"[貼紙互換] tray={tray.id} '{s.item_name}' 重讀沒讀出品名（{s.swap_tries}/{SWAP_MAX_TRIES}），再讀一次")
                if tray.state != TrayState.COMPLETED:
                    tray.state = TrayState.WAITING_STICKERS
                return
            return release(f"重讀 {SWAP_MAX_TRIES} 次都沒讀出品名，放棄確認，新框照舊流程讀")
        if s.item_name in (name, self._report_name(tray, name)):
            return release("重讀還是同名：不是互換，畫面上真的有兩張，新框照舊流程讀")

        h = max(holders, key=lambda t: t.first_frame)
        logger.info(
            f"[貼紙互換] tray={tray.id} 重讀讀到 '{name}'，不是 '{s.item_name}'：判定互換。"
            f"'{s.item_name}' 的身分搬到新框的位置（不加計數、不判錯），原位當新的一張重新比對"
        )
        old_bbox, old_xywhr = s.bbox, s.xywhr
        s.bbox, s.xywhr = h.bbox, h.xywhr
        s.seen_with |= h.seen_with
        s.missing_count, s.is_missing, s.has_notified_missing = 0, False, False
        s.swap_verify, s.reassoc_frame = False, -1
        tray.stickers = [t for t in tray.stickers if t is not h]
        for t in holders:
            t.swap_hold = None
        fresh = TrackedItem(bbox=old_bbox, xywhr=old_xywhr, cls_name=s.cls_name, first_frame=tray.frame_no)
        tray.stickers.append(fresh)
        # 原位那張用這次的讀取走一般流程：是消失中的已核對貼紙就由 moved_here 接回，否則照常比對 / 判錯
        self.apply_sticker_result(tray, tray_id, dt_boxes, rec_res, is_flip, fresh.bbox, target=fresh,
                                  frame_crop=frame_crop)

    def _reattach(self, tray: Tray, ts, anchor, what: str) -> None:
        """ts 是 anchor 被移動到新位置：位置接回 anchor，移除 ts（不計數、不判錯）"""
        logger.info(
            f"[貼紙移動] tray={tray.id} 新位置讀到 {what}從沒同時出現"
            f"（舊框 {anchor.missing_count} 幀沒看到），判定為同一張被移動："
            f"位置接回已核對的那張，不加計數、不判錯誤品項"
        )
        anchor.bbox, anchor.xywhr = ts.bbox, ts.xywhr
        anchor.missing_count = 0
        anchor.is_missing = False
        anchor.seen_with |= ts.seen_with
        tray.stickers.remove(ts)
        # set_ocr_busy 送出時改成 CHECKING_STICKERS，settle 沒跑到，要自己改回來
        if tray.state != TrayState.COMPLETED:
            tray.state = TrayState.WAITING_STICKERS

    # ------------------------------------------------------------------
    # 沙拉日期標籤（readers/date_label.py）
    #
    # 2026-12-02 客戶確認：每一份沙拉都一定要貼含日期的標籤，少一張就 NG。
    # 日期標籤是獨立的品項 date_label.label_item（サラダ(消費期限)），需求由
    # OrderRequirements 展開時加上（每份沙拉一張，見 _add_salad_label）：
    #   原味 サラダ   前端那一行換成 サラダ(消費期限)，只有日期標籤能打勾；
    #                サラダ 一般貼紙貼了也收（optional_items），不算完成條件、不通知前端
    #   口味沙拉     ポテトサラダ 等照常要，另外多一行 サラダ(消費期限)
    # 所以日期標籤就是一張普通的已知身份貼紙：還有缺就 MATCHED，不缺就是多的（錯誤品項）。
    # v3.4.1 ~ 2026-12-01 的「一般貼紙與日期標籤成組、口味沙拉的標籤先收著」已拿掉。
    # ------------------------------------------------------------------
    @staticmethod
    def _report_name(tray: Tray, item):
        """settle 會把純異寫改成主變體寫法再記到貼紙上，比對移動時用對外的寫法"""
        return getattr(tray, "report_alias", {}).get(item, item)

    def apply_date_label(self, tray: Tray, tray_id: str, ts, label, dt_boxes, rec_res, frame_crop=None):
        item = self.date_label.label_item
        text = label.describe(self.date_label.item)
        if ts is not None:
            ts.date_label = text
        matched_item, match_status = self.sticker_matcher.match_known_item(
            item, tray.expected_items, tray.checked_items)
        if self.moved_here(tray, ts, item) or self.hold_for_swap_check(tray, ts, item):
            return
        logger.info(
            f"[沙拉日期] {text}：" + (f"核對 {item}" if match_status == "MATCHED"
                                     else f"這筆訂單沒有缺日期標籤的沙拉，照錯誤品項（{item}）處理")
            + f" tray={tray.id} 單號={tray.order_number}")
        # 上一張貼紙比對留下的原始文字，不能被當成這張的 matched_text 送給前端
        self.sticker_matcher.last_matched_text = None
        self.settle(tray, tray_id, ts, matched_item, match_status,
                    confirm=self.wrong_item_confirm, raw_text=text)
        self.debug.sticker(tray, tray_id, ts, frame_crop, dt_boxes, rec_res, matched_item, match_status)

    def is_strong_wrong(self, tray: Tray, matched_item) -> bool:
        """這次讀到的錯誤品名是不是強證據，可以不等滿 wrong_item_confirm 次就成立。

        分數、信心夠高之外，還要排除三種「讀得很清楚但其實不是放錯」的情況
        （2026-10-20 重放 S12~S14，都是 K 次確認本來擋得住、強證據會直接誤報成 NGtoOK）：
          1. 不是真的一字不差：ねぎ 前綴邏輯會把漏字的 'ネギ塩丼小' 以 100 分對到 'ねぎラー油'
          2. 品名本來就在訂單裡（只是數量已滿）：已核對的餐點被推開、tracker 換了新框，
             舊框還沒判定消失前新框就讀到同名 —— 真的多放一份同名則多等一次
          3. 品名跟還沒核對的品項互為子序列：'牛黒カレー' 左邊被遮住讀成 '黒カレー'、
             '豚丼超特盛' 漏一字成 '豚丼特盛'，遮擋造成的剛好是另一個真菜名
        """
        sm = self.sticker_matcher
        if self.wrong_item_strong_score <= 0 or not matched_item:
            return False
        if getattr(sm, "last_match_score", 0) < self.wrong_item_strong_score:
            return False
        if getattr(sm, "last_match_conf", 0) < self.wrong_item_strong_conf:
            return False
        if not getattr(sm, "last_match_exact", False):
            return False
        if matched_item in tray.expected_items:
            return False
        fold = getattr(sm, "_fold", None) or (lambda s: s)
        got = fold(matched_item)
        remaining = Counter(tray.expected_items) - Counter(tray.checked_items)
        for item in remaining:
            want = fold(item)
            if _is_subsequence(got, want) or _is_subsequence(want, got):
                return False
        return True

    def confirm_wrong_read(self, ts, kind: str, text: str, confirm: int, strong: bool = False):
        """累積一次沒比對成功的讀取，回傳 (成立種類, 名稱)；還沒到確認次數回 (None, None)。

        品名不要求每次相同：rec 信心在 0.5 上下時，同一張貼紙每次對到的品名不一定一樣。
        確認次數內只要有一次讀到真的品名就算錯誤品項，名稱取出現最多的（同票取最後一次）；
        全部都讀不出菜名才是 Unknown，名稱帶最後一次讀到的字。
        strong = 這次是強證據（一字不差讀成別的菜名），直接以這次的品名成立。
        """
        ts.wrong_reads.append((kind, text))
        del ts.wrong_reads[:-confirm]
        if strong and kind == "WRONG":
            return "WRONG", text
        if len(ts.wrong_reads) < confirm:
            return None, None
        names = [t for k, t in ts.wrong_reads if k == "WRONG"]
        if names:
            counts = Counter(names)
            best = max(counts.values())
            return "WRONG", [n for n in names if counts[n] == best][-1]
        return "UNKNOWN", f"Unknown:{ts.wrong_reads[-1][1]}"

    @staticmethod
    def _note_wrong(tray: Tray, ts, name: str) -> None:
        """ts 的錯誤品項 name 剛成立（呼叫前已設好 is_wrong_item / item_name）：更新 wrong_counts。

        計數是「同時在畫面上的張數」的歷史最高值，跟 confirmed_counts 同一個規則。
        「同時」看 seen_with（曾在同一幀一起被偵測到 = 確實是不同的紙，跟 moved_here 同一個依據）：
        被手遮住太久、tracker 丟掉舊框再建新框的同一張，以及剛被移動、舊框還沒判定離開的同一張，
        都跟新框從沒同時出現過，所以只算 1 張。
        """
        tray.ever_had_wrong_item = True
        together = 1 + sum(
            1 for t in tray.stickers
            if t is not ts and t.is_wrong_item and t.item_name == name
            and not t.is_missing and id(t) in ts.seen_with
        )
        before = tray.wrong_counts.get(name, 0)
        tray.wrong_counts[name] = max(before, together)
        logger.info(
            f"[wrong_count] tray={tray.id} 錯誤品項 '{name}' 同時在畫面上 {together} 張，"
            f"記錄 {before} -> {tray.wrong_counts[name]}（只記同時出現的最高張數）"
        )

    def settle(self, tray: Tray, tray_id: str, ts, matched_item, match_status,
               confirm: int = 0, raw_text: Optional[str] = None, strong: bool = False):
        """
        比對結果的共用收尾:不管身份是 OCR 得來或分類器直讀得來,
        「核對成功/失敗後該做什麼」都是同一套業務邏輯。

        confirm = 錯誤品項要連續幾次才成立（0 = 第一次就成立，舊行為；醬料包固定走 0，
        它看的是偵測類別，已經有 wrong_item_margin 多等幾幀）。成立前不通知前端、
        不記 CSV。raw_text 是這次讀到的原始文字，讀不出菜名時拿來組 Unknown 名稱。
        strong = 這次讀到的是強證據（見 wrong_item_strong_score），不必等滿次數。
        """
        wrong_alert = None  # 這次要對前端發 WRONG_ITEM_DETECTED 的名稱（None = 不發）
        # 副票（另一類傳票）在背後再比一次，只寫 log。要在下面改成對外名稱之前：副票展開出來的
        # 也是比對用的品名。只是記錄，出錯不能影響主票的核對
        try:
            secondary.on_sticker(self.requirements, tray, ts, matched_item, match_status)
        except Exception:
            logger.exception("[副票][貼紙] 副票比對失敗（不影響主票）")
        # 純異寫群組（牛丼小 / 牛丼小盛）統一用主變體的寫法對外，否則前端會
        # 收到一個它沒在 TICKET_READY 列出來的品名，進度對不起來。
        # 比對本身已經完成（用的是含所有寫法的聯集），這裡只改對外的名字。
        if matched_item:
            renamed = getattr(tray, "report_alias", {}).get(matched_item)
            if renamed and renamed != matched_item:
                logger.info(
                    f"[tray_state_machine] 貼紙比到 '{matched_item}'，"
                    f"對外統一回報為主變體寫法 '{renamed}'"
                )
                matched_item = renamed
        if ts is not None:
            if match_status == "MATCHED":
                ts.is_checked = True
                ts.item_name = matched_item
                if (ts.wrong_reads or ts.is_unknown_item) and not ts.is_wrong_item:
                    # 還沒成立就比對成功 = 先前是一時看錯字（模糊、遮擋），什麼都不記
                    logger.info(
                        f"[wrong_confirm] tray={tray.id} 貼紙先前 {len(ts.wrong_reads)} 次沒比對成功"
                        f" {ts.wrong_reads}，這次比對成功 '{matched_item}'，視為看錯字、不記錯誤"
                    )
                ts.wrong_reads.clear()
                ts.is_unknown_item = False
                if ts.is_wrong_item:
                    # 這個實體之前被判為多餘/錯誤，現在重新比對成功了 ——
                    # 一定要解除警示，否則訂單永遠無法完成。
                    #
                    # 2026-09-22 實測的卡單（傳票 519，現場放了兩份牛丼並）：
                    #   1. 兩份牛丼並 -> A 判 MATCHED、B 判 WRONG_ITEM
                    #   2. 拿走多餘的一份，tracker 把「消失」歸給 A（兩張貼紙
                    #      幾乎同位置，IoU 配對無法保證配到哪一個），
                    #      handle_missing_items() 把牛丼並從 checked_items 扣掉
                    #   3. B 還在畫面上會被重新送 OCR，此時 remaining 又空出
                    #      牛丼並 -> B 這次判 MATCHED
                    #   4. 舊版只設 is_checked，is_wrong_item 留著沒清
                    #   5. B 實體還在，tracker 每幀把 is_missing 歸零（見
                    #      single_order_tracker 的貼紙更新），所以
                    #      resolve_wrong_item_removal() 那條「實體離開才解除」
                    #      的路徑永遠碰不到它 -> has_unresolved_wrong_item
                    #      永遠是 True -> 永久卡在 WAITING_STICKERS，
                    #      而且 heartbeat_wrong_items() 會一直對前端重發
                    #      WRONG_ITEM_DETECTED
                    #
                    # 只有「這個品項確實屬於本訂單、而且還有沒填滿的需求」時
                    # StickerMatcher 才會回 MATCHED（它看的是
                    # expected_items - checked_items），所以這裡解除警示不會
                    # 放過真正的錯餐點：不屬於訂單的貼紙下一次仍然判 WRONG_ITEM。
                    #
                    # tray.ever_had_wrong_item / wrong_counts 刻意不清 ——
                    # 這筆訂單確實發生過錯誤，那是要寫進 CSV 的稽核紀錄。
                    logger.info(
                        f"[tray_state_machine] 原本被判定為錯誤/多餘的 "
                        f"'{matched_item}' 重新比對成功，解除警示 tray={tray.id}"
                    )
                    ts.is_wrong_item = False
            else:
                ts.stable_frames = 0
                if confirm <= 0:
                    # 舊行為：第一次判錯就成立
                    if match_status == "WRONG_ITEM":
                        newly = not ts.is_wrong_item
                        ts.is_wrong_item = True
                        ts.item_name = matched_item
                        if newly:
                            # 只在「第一次」被判定為 wrong item 時計數，
                            # 避免同一個物件之後重複送 OCR 或 heartbeat 通知造成重複計數
                            self._note_wrong(tray, ts, matched_item)
                        ts.last_wrong_notify_ts = time.time()
                        wrong_alert = matched_item
                elif ts.is_wrong_item:
                    # 已成立：照舊重發警示，名稱固定用成立時那個（之後每次讀到的品名可能不同）
                    if match_status == "WRONG_ITEM":
                        ts.last_wrong_notify_ts = time.time()
                        wrong_alert = ts.item_name
                else:
                    # 確認中：讀到不在訂單內的品名，或讀出了字但比對不到菜名，都算一次。
                    # 一個字都沒讀到不算（沒有證據），也不歸零。
                    kind, text = None, None
                    if match_status == "WRONG_ITEM":
                        kind, text = "WRONG", matched_item
                    elif raw_text:
                        kind, text = "UNKNOWN", raw_text
                    verdict, name = (self.confirm_wrong_read(ts, kind, text, confirm, strong=strong)
                                     if kind else (None, None))
                    if verdict == "WRONG":
                        ts.is_wrong_item = True
                        ts.is_unknown_item = False
                        ts.item_name = name
                        # 只在成立的那一次計數（一張貼紙只算一次）
                        self._note_wrong(tray, ts, name)
                        ts.last_wrong_notify_ts = time.time()
                        wrong_alert = name
                        reason = ("強證據（一字不差、信心夠高）" if strong
                                  else f"連續 {confirm} 次沒比對成功")
                        logger.warning(
                            f"[wrong_confirm] tray={tray.id} {reason} {ts.wrong_reads}"
                            f" -> 錯誤品項成立 '{name}'"
                        )
                    elif verdict == "UNKNOWN":
                        if not ts.is_unknown_item:
                            logger.warning(
                                f"[wrong_confirm] tray={tray.id} 連續 {confirm} 次讀不出菜名 {ts.wrong_reads}"
                                f" -> 通知 '{name}'（不擋完成、不寫 CSV）"
                            )
                        ts.is_unknown_item = True
                        ts.item_name = name
                        ts.last_wrong_notify_ts = time.time()
                        wrong_alert = name
                    elif kind:
                        logger.info(
                            f"[wrong_confirm] tray={tray.id} 疑似錯誤 {len(ts.wrong_reads)}/{confirm}"
                            f" {ts.wrong_reads}，先不通知"
                        )
        elif match_status == "WRONG_ITEM":
            if confirm <= 0:
                wrong_alert = matched_item  # 舊行為：對不到追蹤中的貼紙也照發
            else:
                logger.warning(f"[wrong_confirm] tray={tray.id} OCR 結果對不到追蹤中的貼紙，無法累積確認次數: '{matched_item}'")

        if match_status == "MATCHED":
            # --------------------------------------------------
            # 1. checked_items = 現在畫面上存在的已確認餐點
            # --------------------------------------------------
            tray.checked_items.append(matched_item)

            # --------------------------------------------------
            # 2. confirmed_counts = 歷史最高確認進度
            #    只有真的突破歷史最高值，才通知 frontend
            # --------------------------------------------------
            before = self.requirements.report_checked_items(tray)
            confirmed_increased = self.requirements.update_confirmed_count(
                tray,
                matched_item
            )
            items_list = self.requirements.report_checked_items(tray)
            if confirmed_increased and items_list == before:
                # 貼了也收、但不在前端清單上的品項（optional_items：換湯 optional 多貼的 みそ汁、
                # 原味 サラダ 的一般貼紙），不通知
                logger.info(f"[tray_state_machine] '{matched_item}' 是貼了也收、不在前端清單的那張，"
                            f"不送 ITEM_CHECKED tray={tray.id}")
                confirmed_increased = False

            if confirmed_increased:

                payload = {
                    "tray_id": tray_id,
                    "status": "ITEM_CHECKED",
                    "items": items_list
                }
                # 新增欄位：這次實際從貼紙上讀到的原始文字。顯示名是折疊後
                # 選出的代表菜名（跟傳票同一種寫法），但店家貼紙可能印的是
                # 另一種寫法 —— 兩個都給，前端才能顯示得跟現場一致。
                raw_text = getattr(self.sticker_matcher, "last_matched_text", None)
                if raw_text and raw_text != matched_item:
                    payload["matched_text"] = raw_text
                self.bus.publish_det_status(payload)

            # --------------------------------------------------
            # 3. 判斷整份訂單是否完成
            #    多重假設：任一個貼紙組合變體被湊齊就算完成，不需要把
            #    「所有變體的聯集」都湊滿（那會等一份永遠不會來的品項）。
            # --------------------------------------------------
            all_completed = self.requirements.is_order_satisfied(tray, tray.confirmed_counts)

            has_unresolved_wrong_item = any(
                blocks_completion(t)
                for t in tray.stickers
            )

            # 已經完成就不再送：換湯 show_removed: optional 時，完成後才貼上的那張 みそ汁 也會走到這裡，
            # 不擋的話前端會收到第二次 TRAY_COMPLETED（完成後不會退回，只有合併第二張傳票會，那時 state 已改掉）
            if all_completed and not has_unresolved_wrong_item and tray.state != TrayState.COMPLETED:
                tray.state = TrayState.COMPLETED

                items_list = self.requirements.report_checked_items(tray)

                self.bus.publish_det_status({
                    "tray_id": tray_id,
                    "status": "TRAY_COMPLETED",
                    "items": items_list
                })

        elif wrong_alert is not None:
            self.bus.publish_det_status({
                "tray_id": tray_id,
                "status": "WRONG_ITEM_DETECTED",
                "items": [{wrong_alert: 1}]
            })

        if tray.state != TrayState.COMPLETED:
            tray.state = TrayState.WAITING_STICKERS
