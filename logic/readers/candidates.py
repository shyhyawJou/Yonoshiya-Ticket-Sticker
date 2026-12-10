"""
readers/candidates.py
=====================
候選票（同一筆訂單的第二張以後的紙）怎麼判斷：大傳票、小傳票共用同一套規則。

一筆訂單裡每一類傳票（大傳票 order_ticket / 小傳票 small_order_ticket）各自有一個主位
加上候選（Tray.ticket + extra_tickets、Tray.stub + extra_stubs）。候選讀出單號後只跟
**同一類**、已經算進來的紙比，大小傳票永遠不互相比、不互相合併：

  1. 主號不同（50 vs 51）或讀不到單號    → 別筆訂單，淘汰
  2. 主號相同、後綴不同（50 vs 50-01）    → 一定是另一張紙（加點單），合併
  3. 單號完全相同（50 vs 50）             → 跟每一張同號的紙都在同一幀出現過才算另一張
                                            （長單第二頁），合併；否則是已知那張被移動，
                                            只把位置接回去、不加品項

「合併」對主票那一類是真的加進訂單（readers/ticket.py、readers/stub.py 各自做）；對副票
那一類只記在那張紙上，訂單結束時算「副票自己會不會完成」（TrayStateMachine）。
"""

from __future__ import annotations

from typing import List, Optional, Tuple

from loguru import logger

from logic.models import Tray, TrackedItem, TrayState
from logic.readers import cancellations


def order_number_key(order_number) -> Optional[tuple]:
    """
    把單號轉成可比較的形式：'50' -> (50,)、'50-01' -> (50, 1)。

    以數字比較，'50-1' 跟 '50-01'、'050' 跟 '50' 視為同一個單號（OCR 對前導零
    不穩）。讀不到（None）或狀態機的「未確認」佔位 '000' 回傳 None —— 未知的
    單號不能拿來判斷任何事。
    """
    if not order_number or order_number == "000":
        return None
    try:
        return tuple(int(part) for part in str(order_number).split("-"))
    except ValueError:
        return None


# classify_candidate 的結果
OTHER_ORDER = "other_order"
MOVED = "moved"
MERGE = "merge"


def classify_candidate(
    tray: Tray, kind: str, target: TrackedItem, order_number
) -> Tuple[str, object]:
    """判斷一張讀出單號的候選票是什麼。

    Returns:
        (OTHER_ORDER, None)      別筆訂單 / 單號未確認
        (MOVED, anchor)          已知那張（anchor，同一類裡的 TrackedItem）被移到這裡
        (MERGE, reason)          同一筆訂單的另一張紙，reason 是寫 log 用的說明
    """
    # --- 1. 主號（連字號前那段）不同 = 別筆訂單 ---
    # 50、50-01、50-02 是同一筆訂單（-01、-02 是加點單）。讀不到單號或訂單
    # 單號未確認（'000'）時無從判斷，一樣淘汰。
    new_key = order_number_key(order_number)
    order_key = order_number_key(tray.order_number)
    if new_key is None or order_key is None or new_key[0] != order_key[0]:
        return OTHER_ORDER, None

    # --- 2. 是另一張紙，還是已知那張被拿起來移動了？ ---
    # 一張紙移動不會換單號，所以單號跟每一張已知的票都不同（50 之後來了
    # 50-01）就一定是另一張紙。單號跟某張已知的票完全相同時才分不出來：
    # 長單會印出兩張同號傳票。這時看這張候選在追蹤期間有沒有跟「每一張同號
    # 的票」在同一幀一起被偵測到（seen_with，由 SingleOrderTracker 記錄）——
    # 同時出現過就是兩張紙；有任何一張同號的票從沒跟它同時出現，就是那張被
    # 移到這裡來了。
    # 不再比對兩次 OCR 的內容像不像：同一張票第一次漏讀一行、移動後重讀
    # 讀全了，內容就會「不像」，以前因此被當成第二張而重複疊加品項
    # （2026-10-13 實驗機單號 87：から揚げ3個 被算成 2 份）。
    contributors = contributors_of(tray, kind, exclude=target)
    same_number = [c for c in contributors if order_number_key(c.order_number) == new_key]
    relocated_from = [c for c in same_number if id(c) not in target.seen_with]
    if relocated_from:
        # 剛被拿起來的那張消失最短；很久以前就離開的同號票 missing_count 會大很多
        missing = [c for c in relocated_from if c.missing_count > 0]
        anchor = min(missing or relocated_from, key=lambda c: c.missing_count)
        return MOVED, anchor

    # --- 3. 另一張紙 ---
    reason = "單號不同的另一張（原單/加點單）" if not same_number else "同號的另一張傳票（曾同時出現）"
    return MERGE, reason


def contributors_of(tray: Tray, kind: str, exclude=None) -> List[TrackedItem]:
    """這筆訂單裡同一類、已經讀出內容算進來的每一張紙（不含 exclude）。

    只看同一類：大傳票的候選只跟大傳票比、小傳票只跟小傳票比。主位那張即使是之後
    才被頂替下來的，只要 is_ticket_merged 就算。
    """
    return [t for t in tray.group_items(kind)
            if t is not exclude and t.is_ticket_merged and not t.has_notified_missing]


def merge_into_order(requirements, bus, tray: Tray, tray_id: str, target: TrackedItem,
                     parsed_items, order_number, label: str) -> None:
    """主票那一類的候選票是同一筆訂單的另一張紙：品項疊加進訂單，重送 TICKET_READY。

    label 只用在 log（"ticket" / "小傳票"）。target 留在候選清單裡（is_ticket_merged），
    之後離開畫面時訂單不動、照算它（TrayStateMachine.resolve_missing_extra_tickets）。
    任何一張紙帶取消品項時改成整筆重算（readers/cancellations.py），取消可能扣到別張紙的品項；
    取消後已核對的貼紙比需求多的，改報錯誤品項。
    """
    target.order_number = order_number
    target.parsed_items = list(parsed_items)
    target.is_ticket_merged = True  # 保留在候選清單裡，供之後「主位消失頂替」使用
    papers = tray.accepted_items(tray.opened_by or "ticket")
    if not any(p is target for p in papers):   # 保險：target 應該已在 extra_tickets / extra_stubs 裡
        papers = papers + [target]
    with_cancel = any(cancellations.has_cancellations(p.parsed_items) for p in papers)

    if with_cancel:
        cancellations.rebuild_order(requirements, tray, tray_id, f"{label} {order_number} 合併", papers)
    else:
        expanded_expected_items, expected_items_list, combos, report_alias = \
            requirements.expand_parsed_items(parsed_items)
        requirements.log_mapping(tray_id, order_number, expected_items_list, tag="（第二張合併）")

        tray.expected_items.extend(expanded_expected_items) # ex: ["菜單名"]
        tray.expected_items_display.extend(expected_items_list) # ex: [{"菜單名": 數量}]
        target.contributed_display = expected_items_list
        target.contributed_combos = combos
        tray.report_alias.update(report_alias)   # 第二張票只追加，不覆蓋主票的
        for item, n in requirements.last_optional_items.items():
            tray.optional_items[item] = tray.optional_items.get(item, 0) + n
        # 兩張票的假設要做笛卡兒積：各自可能有多個變體
        requirements.recompute_expected_combos(tray)

    if tray.state == TrayState.COMPLETED:
        tray.state = TrayState.WAITING_STICKERS  # 加了新品項，不再算完成

    logger.info(f"[tray_state_machine] {label} 單號 {order_number} 品項追加合併完成, 並發送資訊: {tray.expected_items_display}")
    # 直接複用 TICKET_READY，整包覆寫 expected_items，前端不用新增事件處理
    bus.publish_det_status({
        "tray_id": tray_id,
        "status": "TICKET_READY",
        "expected_items": tray.expected_items_display,
        "order_number": tray.order_number,
    })
    if with_cancel:
        why = f"{label} {order_number} 合併"
        # 取消前已經放上去、現在多出來的那幾份：照「已經放夠還多放」的規則報錯誤品項
        cancellations.flag_excess_stickers(requirements, bus, tray, tray_id, why)
        # 取消扣掉的可能剛好是還沒放的那幾樣：剩下的都核對過就直接完成（多出來的錯誤品項會擋住）
        cancellations.check_completed(requirements, bus, tray, tray_id, why)


# 副票主位讀失敗最多重讀幾次（含第一次）。副票只是記錄，讀不出來不能一直佔著 OCR
SECONDARY_MAX_READS = 3


def record_secondary(requirements, target: TrackedItem, parsed_items, order_number,
                     tray: Optional[Tray] = None) -> list:
    """副票讀出內容：照主票一樣展開（規則全套），但只記在這張紙上，不碰訂單。

    回傳展開後的顯示清單（寫 log 用）。expand_parsed_items 會改寫 requirements.last_*，
    那些欄位只給「剛展開完」的呼叫端用，副票這裡不讀，也不影響主票之後的展開。
    副票那一類有紙帶取消品項時（readers/cancellations.py），同類的每張紙一起扣完重新展開（給 tray 才做；
    結束時算「副票自己會不會完成」靠的是各張紙的 contributed_combos）。
    """
    target.order_number = order_number
    target.parsed_items = list(parsed_items)
    target.is_ticket_merged = True   # 算進副票這一類（候選票比單號、結束時算完成用）
    papers = tray.accepted_items(tray.secondary_kind) if tray is not None and tray.secondary_kind else [target]
    if not any(p is target for p in papers):   # 用身份比：dataclass 的 == 會比欄位
        papers = papers + [target]
    if any(cancellations.has_cancellations(p.parsed_items) for p in papers):
        cancellations.rebuild_contributions(requirements, papers)
        return list(target.contributed_display)
    _, display, combos, _ = requirements.expand_parsed_items(parsed_items)
    target.contributed_display = list(display)
    target.contributed_combos = combos
    target.contributed_optional = dict(requirements.last_optional_items)
    return display


def anchor_moved(anchor: TrackedItem, target: TrackedItem) -> None:
    """已知那張被移到 target 的位置：位置接回 anchor，離開計數歸零"""
    anchor.bbox = target.bbox
    anchor.xywhr = target.xywhr
    anchor.missing_count = 0
    anchor.is_missing = False
    anchor.has_notified_missing = False
    anchor.departed = False
