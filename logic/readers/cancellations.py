"""
readers/cancellations.py
========================
傳票上的取消品項：同一筆訂單裡，某張紙寫「這幾樣不要了」。

怎麼讀到（各自的 parser）：
  大傳票  ▲▲取消▲▲ 段落標題下方的品項列，到下一個 ■■追加■■ 標題（或表格結束）為止
          （CV 輔助 logic/yoshinoya/ticket_cv_assist.py、legacy logic/yoshinoya/order_parser.py 都認）
  小傳票  POS 左邊多印一個「消」的品項列（logic/yoshinoya/stub_parser.py）

表示法：parser 回傳的 parsed_items 裡，取消列的數量是**負數**（("牛丼並", -1) = 取消 1 份 牛丼並）。
取消列的數量讀不到時一律當 -1（取消段落裡一份最常見；讀不到就不取消的話，店員會被要求做一份不要的餐點）。
負數只存在 parsed_items（每張紙的原始解析結果）裡；OrderRequirements.expand_parsed_items 只收扣完的正數列。

怎麼扣：net_cancellations 把同一類（大傳票 / 小傳票，兩類永遠不互扣，跟合併規則一樣）所有算進來的紙的取消
加總，按品名（parser 已換成代表菜名）從每張紙的正數列扣掉，從第一張紙、由上往下扣；扣到 0 的列整列拿掉，
所以不會送前端。數量未確認（None）的列無從扣起，跳過。扣不完的（取消的品項還沒出現在任何一張紙上，例如
取消單先被讀到）留著，之後有紙合併進來、重算時再扣。

有任何一張紙帶取消時，合併改由 rebuild_order 從每張紙的 parsed_items 重新展開（扣完再展開），不走
「這張紙的貢獻疊加」的增量路徑：取消可能扣到別張紙的品項，增量路徑表達不了。沒有取消時完全走原本的路徑。

已合併的紙離開畫面，訂單不動（取消不撤回、加的品項不扣回，見 TrayStateMachine.resolve_missing_extra_tickets）。

取消前已經核對、放在桌上的貼紙，比扣完的需求多出來的，改報錯誤品項（flag_excess_stickers）：跟
「已經放夠還多放一份」同一個規則（2026-12-09 使用者決定）。

總開關 AUTO_DEDUCT：v3.6.0 先關掉（2026-12-11 會議：等客戶回覆），2026-12-15 使用者決定打開，
v3.6.1 起使用。關閉（False）時 to_cancel_qty 不轉負數，取消列照讀到的數量當一般品項送前端、要求核對；
parsed_items 裡就沒有負數，上面這些扣除 / 重算 / 多的報錯誤品項 / 補完成判定全部不會觸發，
認段落標題（▲▲取消▲▲ 不會被當成品項）和小傳票拿掉「消」記號照舊。要關掉只改這個常數。
"""

from __future__ import annotations

import time
from collections import Counter, defaultdict
from typing import List, Optional, Sequence, Tuple

from loguru import logger

from logic.models import Tray, TrayState

# 取消品項自動從訂單扣除的總開關（見模組說明）。False = 取消列當一般品項（v3.6.0 的行為）
AUTO_DEDUCT = True


def is_cancel(qty) -> bool:
    return qty is not None and qty < 0


def has_cancellations(parsed_items) -> bool:
    return any(is_cancel(q) for _, q in (parsed_items or []))


def paper_contributes(paper) -> bool:
    """這張紙對訂單有沒有影響：有展開出品項，或帶取消（只有取消列的紙展開後是空的，但它扣了別張紙的品項）。
    離開扣回 / 主位被頂替時用來判斷這張紙還要不要追蹤。"""
    return bool(paper.contributed_display) or has_cancellations(paper.parsed_items)


def net_cancellations(papers: Sequence[Sequence[tuple]]) -> Tuple[List[List[tuple]], Counter, Counter]:
    """papers：每張紙的 parsed_items（主位在前，可含負數的取消列）。

    回傳 (每張紙扣完的品項清單（只剩正數 / None 列）, 取消合計, 扣不完的取消)。
    """
    cancels: Counter = Counter()
    for items in papers:
        for name, qty in items or []:
            if is_cancel(qty):
                cancels[name] += -int(qty)
    remaining = cancels.copy()
    out: List[List[tuple]] = []
    for items in papers:
        kept = []
        for name, qty in items or []:
            if is_cancel(qty):
                continue
            if qty is not None and remaining[name] > 0:
                take = min(int(qty), remaining[name])
                remaining[name] -= take
                qty = int(qty) - take
                if qty <= 0:
                    continue
            kept.append((name, qty))
        out.append(kept)
    return out, cancels, +remaining


def describe(cancels: Counter, leftover: Counter) -> str:
    """log 用：「取消 {牛丼並: 1}；扣不到 {…}」"""
    txt = f"取消 {dict(cancels)}"
    if leftover:
        txt += f"；其中 {dict(leftover)} 在這筆訂單的紙上找不到可扣的品項（之後有紙合併進來再扣）"
    return txt


def net_single_paper(parsed_items, where: str) -> list:
    """開單那張紙自己扣自己（開單時訂單裡還沒有別張紙）。沒有取消時原樣回傳。"""
    if not has_cancellations(parsed_items):
        return list(parsed_items or [])
    (kept,), cancels, leftover = net_cancellations([parsed_items])
    logger.info(f"[取消品項] {where}：{describe(cancels, leftover)}｜扣完 {kept}")
    return kept


def rebuild_contributions(requirements, papers) -> Tuple[list, list, Counter, dict, list, Counter, Counter]:
    """每張紙用「扣完取消」的品項重新展開，寫回各自的 contributed_*（離開扣回 / 副票結束判定都靠它們）。

    回傳 (expected_items, expected_items_display, optional_items, report_alias, 數量未確認的品名, 取消合計, 扣不完的)。
    display 裡的 dict 跟各張紙 contributed_display 裡的是同一批物件（resolve_missing_extra_tickets 用 id 扣回）。
    """
    effective, cancels, leftover = net_cancellations([p.parsed_items or [] for p in papers])
    expected, display, alias, unconfirmed = [], [], {}, []
    optional: Counter = Counter()
    for paper, items in zip(papers, effective):
        exp, disp, combos, al = requirements.expand_parsed_items(items)
        paper.contributed_display = list(disp)
        paper.contributed_combos = combos
        paper.contributed_optional = dict(requirements.last_optional_items)
        expected.extend(exp)
        display.extend(disp)
        alias.update(al)          # 跟增量路徑一樣：主位的在前，後面的紙只追加 / 覆蓋同名
        optional.update(requirements.last_optional_items)
        unconfirmed.extend(getattr(requirements, "last_unconfirmed_quantity", []) or [])
    return expected, display, optional, alias, unconfirmed, cancels, leftover


def rebuild_order(requirements, tray: Tray, tray_id: str, why: str, papers=None) -> None:
    """開單那一類算進訂單的紙全部重新扣取消、重新展開，整份換掉 tray 的待核對清單與組合假設。

    已核對的貼紙在這裡不動；比新需求多出來的由呼叫端接著 flag_excess_stickers 處理。
    """
    if papers is None:
        papers = tray.accepted_items(tray.opened_by or "ticket")
    expected, display, optional, alias, unconfirmed, cancels, leftover = rebuild_contributions(requirements, papers)
    tray.expected_items = expected
    tray.expected_items_display = display
    tray.optional_items = dict(optional)
    tray.report_alias = alias
    requirements.last_unconfirmed_quantity = unconfirmed
    requirements.recompute_expected_combos(tray)
    logger.info(
        f"[取消品項] tray={tray_id} {why}：{len(papers)} 張紙（{', '.join(str(p.order_number) for p in papers)}）"
        f"重新扣除取消、重新展開｜{describe(cancels, leftover)}｜送前端 expected_items={display}"
    )


def flag_excess_stickers(requirements, bus, tray: Tray, tray_id: str, why: str) -> None:
    """取消讓需求變少之後，桌上已核對的同名貼紙比需求多出來的，改報錯誤品項。

    跟「已經放夠還多放一份」同一個規則：多的那張變成錯誤品項（WRONG_ITEM_DETECTED、算進 wrong_counts /
    CSV、擋住完成），拿走之後由 resolve_wrong_item_removal 重新判定完成；之後再送 OCR，還有缺額就重新
    比對成功、解除警示（StickerReader.settle）。挑最後放上去的那幾張。
    confirmed_counts（只增不減的進度）壓到新的需求量：不然多的那張拿走後，進度還停在取消前的數字。
    """
    from logic.readers.sticker import StickerReader   # 避免 import 循環
    need = Counter(tray.expected_items)
    for name in list(tray.confirmed_counts):
        capped = min(tray.confirmed_counts[name], need.get(name, 0))
        if capped != tray.confirmed_counts[name]:
            logger.info(f"[取消品項] tray={tray_id} {name} 已確認進度 {tray.confirmed_counts[name]} → {capped}（需求只剩 {need.get(name, 0)}）")
            tray.confirmed_counts[name] = capped
        if name in tray.locked_items:
            tray.locked_items[name] = min(tray.locked_items[name], need.get(name, 0))

    on_table = defaultdict(list)
    for t in tray.stickers:
        if t.is_checked and not t.is_wrong_item and not t.is_missing and not t.has_notified_missing:
            on_table[t.item_name].append(t)
    for name, stickers in on_table.items():
        excess = len(stickers) - need.get(name, 0)
        if excess <= 0:
            continue
        for t in stickers[-excess:]:
            t.is_checked = False
            t.is_wrong_item = True
            t.stable_frames = 0
            t.wrong_reads.clear()
            StickerReader._note_wrong(tray, t, name)
            t.last_wrong_notify_ts = time.time()
            if name in tray.checked_items:
                tray.checked_items.remove(name)
        logger.warning(f"[取消品項] tray={tray_id} {why}：{name} 桌上已核對 {len(stickers)} 份、需求只剩 "
                       f"{need.get(name, 0)} 份 → 多的 {excess} 份改報錯誤品項")
        bus.publish_det_status({
            "tray_id": tray_id,
            "status": "WRONG_ITEM_DETECTED",
            "items": [{name: 1}],
        })


def check_completed(requirements, bus, tray: Tray, tray_id: str, why: str) -> bool:
    """取消扣掉品項之後，剩下的可能已經全部核對完：補一次完成判定（跟其他 TRAY_COMPLETED 路徑同一個來源）。"""
    from logic.readers.sticker import blocks_completion   # 避免 import 循環
    if (not tray.expected_items
            or tray.state not in (TrayState.WAITING_STICKERS, TrayState.CHECKING_STICKERS)
            or any(blocks_completion(t) and not t.has_notified_missing for t in tray.stickers)
            or not requirements.is_order_satisfied(tray, tray.confirmed_counts)):
        return False
    tray.state = TrayState.COMPLETED
    logger.info(f"[取消品項] tray={tray_id} {why}後剩下的品項都已核對 → 訂單完成")
    bus.publish_det_status({
        "tray_id": tray_id,
        "status": "TRAY_COMPLETED",
        "items": requirements.report_checked_items(tray),
    })
    return True


def to_cancel_qty(qty: Optional[int], label: str) -> Optional[int]:
    """parser 用：取消列的數量轉成負數；讀不到當 1 份（見模組說明）。
    AUTO_DEDUCT 關閉時原樣回傳（正數或 None），取消列當一般品項。"""
    if not AUTO_DEDUCT:
        logger.info(f"[取消品項] {label}×{qty if qty is not None else '?'} 在取消段落，"
                    f"自動扣除暫停中 → 照一般品項送前端")
        return qty
    if qty is None or int(qty) <= 0:
        logger.warning(f"[取消品項] {label} 數量讀不到，當作取消 1 份")
        return -1
    logger.info(f"[取消品項] {label}×{int(qty)} 在取消段落 → 從訂單扣掉")
    return -int(qty)
