"""
readers/secondary.py
====================
副票（不是開單那一類的傳票）在背後做的比對，以及它們的 log。

一筆訂單的主票 / 副票用類別分（Tray.opened_by）：開單的那一類跟前端互動、決定完成；另一類
是副票，只在背後比對、寫 log，不送 MQTT、不影響完成。

  前提   副票的主號跟主票相同才算同一筆訂單、才開始比對（same_order_as_primary）。
         單號不同 / 讀不出來 / 主票自己單號未確認 → 這張不比對，原因記在紙上（secondary_note）。
  讀取   [副票][讀取]     副票讀出來、單號相同 → 開始比對；不同 → 別筆，不比對
  傳票   [副票][傳票比對] 主票、副票兩類傳票的品項互比（StubReader.verify_cross）
  貼紙   [副票][貼紙]     每張貼紙主票判完之後，再拿副票的品項比一次（on_sticker）
  結束   [副票][結束]     訂單結束時副票「若當主票會不會完成」（log_outcome）

貼紙的計數跟主票分開：主票判錯貼的貼紙不會進 confirmed_counts，但對副票可能是對的
（兩張傳票內容不一致時最想抓的就是這種），所以每張貼紙辨識出的品名都記在
TrackedItem.identified_name，Tray.identified_counts 是「同時在畫面上的份數」的歷史最高值，
跟 confirmed_counts 同一種算法、只是不看主票要不要。

log 全部用自訂等級 SECOND（數值 22，介於 INFO 與 WARNING 之間），檔案裡等級欄是
`SECOND`，搜 `| SECOND` 就只剩副票的行；終端機上是洋紅粗體。每行開頭固定 `[副票][段落]`，
接著先寫結果（一致 / 不一致、開始比對 / 不比對），細節放後面。
"""

from __future__ import annotations

from collections import Counter
from typing import List, Optional, Tuple

from loguru import logger

from logic.models import KIND_LABEL, Tray, TrackedItem, TrayState
from logic.readers.candidates import order_number_key

SECONDARY_LEVEL = "SECOND"
SECONDARY_LEVEL_NO = 22

try:
    logger.level(SECONDARY_LEVEL)
except ValueError:
    logger.level(SECONDARY_LEVEL, no=SECONDARY_LEVEL_NO, color="<magenta><bold>")


def sec_log(section: str, message: str) -> None:
    """寫一行副票 log：`[副票][section] message`，等級 SECOND（log 裡的出處是呼叫端）"""
    logger.opt(depth=1).log(SECONDARY_LEVEL, f"[副票][{section}] {message}")


# ---------------------------------------------------------------------------
# 前提：同一筆訂單才比對
# ---------------------------------------------------------------------------

def same_order_as_primary(tray: Tray, order_number) -> Tuple[bool, str]:
    """副票的主號跟主票相同才算同一筆訂單（50 跟 50-01 算同一筆）。回傳 (是否相同, 原因)"""
    order_key = order_number_key(tray.order_number)
    if order_key is None:
        return False, "主票單號未確認"
    key = order_number_key(order_number)
    if key is None:
        return False, "單號讀不出來"
    if key[0] != order_key[0]:
        return False, "單號不同"
    return True, "單號相同"


def paper_text(kind: str, order_number) -> str:
    """'大傳票 397' / '小傳票（單號未讀出）'"""
    shown = order_number if order_number and order_number != "000" else "（單號未讀出）"
    return f"{KIND_LABEL[kind]} {shown}"


def primary_text(tray: Tray) -> str:
    return f"主票={KIND_LABEL[tray.opened_by]} {tray.order_number}"


def accepted_secondary(tray: Tray) -> List[TrackedItem]:
    """副票那一類讀出內容、通過單號前提、算進來的紙"""
    if tray.opened_by is None:
        return []
    return [t for t in tray.accepted_items(tray.secondary_kind) if t.parsed_items]


def log_rejected(tray: Tray, kind: str, target: TrackedItem, order_number, why: str,
                 retry: Optional[str] = None) -> None:
    """副票單號對不上：這張不比對。retry = 還要重讀時的說明（'第 1/3 次'），None = 不再讀"""
    target.secondary_note = f"{paper_text(kind, order_number)}（{why}）"
    if retry:
        sec_log("讀取", f"{why}，等待重讀（{retry}）｜{paper_text(kind, order_number)}，{primary_text(tray)}")
    else:
        sec_log("讀取", f"{why} → 別筆訂單，不比對｜{paper_text(kind, order_number)}，{primary_text(tray)}")


def log_accepted(requirements, tray: Tray, kind: str, order_number, display, reason: str = "") -> None:
    """副票通過單號前提、展開完成：寫一行，並補比對副票讀到之前已經放好的貼紙"""
    extra = f"，{reason}" if reason else ""
    sec_log("讀取", f"單號相同 → 開始比對｜{paper_text(kind, order_number)}，{primary_text(tray)}{extra}"
                    f"｜展開={display}")
    if tray.identified_counts:
        parts = [f"{name} {_verdict_text(requirements, tray, name)}"
                 for name in sorted(tray.identified_counts)]
        sec_log("貼紙", f"補比對（副票讀到之前已辨識的貼紙）：{'；'.join(parts)}")


# ---------------------------------------------------------------------------
# 每張貼紙
# ---------------------------------------------------------------------------

def _visible_counts(tray: Tray) -> Counter:
    return Counter(
        t.identified_name for t in tray.stickers
        if t.identified_name and not t.is_missing
    )


def note_identified(tray: Tray, ts: TrackedItem, name: Optional[str]) -> bool:
    """記下這張貼紙辨識出的品名，更新 identified_counts。回傳 True = 品名有變（第一次辨識或改判）"""
    if ts is None or not name or ts.identified_name == name:
        return False
    old = ts.identified_name
    ts.identified_name = name
    visible = _visible_counts(tray)
    if old:
        # 同一張貼紙改判（上次讀錯）：它當初撐起來的那一份收回，否則舊品名會多算一份
        high = tray.identified_counts.get(old, 0)
        if high > visible.get(old, 0):
            tray.identified_counts[old] = max(visible.get(old, 0), high - 1)
            if tray.identified_counts[old] == 0:
                del tray.identified_counts[old]
    tray.identified_counts[name] = max(tray.identified_counts.get(name, 0), visible.get(name, 0))
    return True


def _secondary_combos(requirements, tray: Tray) -> List[Counter]:
    papers = accepted_secondary(tray)
    groups = [t.contributed_combos for t in papers if t.contributed_combos]
    if not groups:
        return []
    return requirements.cartesian_merge(groups)


def _secondary_optional(tray: Tray) -> Counter:
    optional: Counter = Counter()
    for t in accepted_secondary(tray):
        optional.update(t.contributed_optional or {})
    return optional


def _secondary_verdict(requirements, tray: Tray, name: str) -> Tuple[bool, str]:
    """這個品名對副票來說對不對。回傳 (符合?, 'n/需要' 之類的說明)"""
    combos = _secondary_combos(requirements, tray)
    need = max((c.get(name, 0) for c in combos), default=0)
    optional = _secondary_optional(tray).get(name, 0)
    count = tray.identified_counts.get(name, 0)
    if need > 0 and count <= need:
        return True, f"符合 {count}/{need}"
    if count <= need + optional:
        return True, f"符合（可多貼，{count}/{need}）"
    if need > 0:
        return False, f"超過 {count}/{need}"
    return False, "副票沒有這項"


def _primary_ok_now(tray: Tray, name: str) -> bool:
    return tray.confirmed_counts.get(name, 0) >= tray.identified_counts.get(name, 0) > 0


def _verdict_text(requirements, tray: Tray, name: str) -> str:
    p_ok = _primary_ok_now(tray, name)
    s_ok, s_text = _secondary_verdict(requirements, tray, name)
    return f"{'一致' if p_ok == s_ok else '不一致'}（主票={'符合' if p_ok else '不符'}｜副票={s_text}）"


def on_sticker(requirements, tray: Tray, ts: Optional[TrackedItem], name: Optional[str],
               primary_status: str) -> None:
    """主票判完一張貼紙後呼叫（StickerReader.settle）：記品名，副票已經在比對時寫一行。

    同一張貼紙重讀（錯貼確認中、移動後重讀）品名沒變就不再寫，避免 log 洗版。
    UNRECOGNIZED 沒有品名，對副票一樣讀不出來，不寫。
    """
    if tray.opened_by is None or primary_status not in ("MATCHED", "WRONG_ITEM"):
        return
    if not note_identified(tray, ts, name):
        return
    if not accepted_secondary(tray):
        return
    p_ok = primary_status == "MATCHED"
    s_ok, s_text = _secondary_verdict(requirements, tray, name)
    sec_log("貼紙", f"{'一致' if p_ok == s_ok else '不一致'} {name}："
                    f"主票={'符合' if p_ok else '不符'}｜副票={s_text}（單號 {tray.order_number}）")


# ---------------------------------------------------------------------------
# 訂單結束
# ---------------------------------------------------------------------------

def log_outcome(requirements, tray: Tray) -> None:
    """訂單結束時，副票若當主票會不會完成。不多讀貼紙，用 identified_counts（每張辨識出的貼紙）。"""
    if tray.opened_by is None:
        return
    sec_kind = tray.secondary_kind
    present = tray.group_items(sec_kind)
    if not present:
        return
    primary_done = tray.state == TrayState.COMPLETED
    head = (f"單號 {tray.order_number} 主票={KIND_LABEL[tray.opened_by]} "
            f"{'完成' if primary_done else '未完成'}")
    papers = accepted_secondary(tray)
    if not papers:
        notes = [t.secondary_note for t in present if t.secondary_note]
        why = "；".join(notes) if notes else "沒有讀出內容"
        sec_log("結束", f"沒有比對｜{head}｜副票 {len(present)} 張：{why}")
        return

    numbers = ", ".join(str(t.order_number) for t in papers)
    combos = _secondary_combos(requirements, tray)
    counts = tray.identified_counts
    if not combos:
        sec_log("結束", f"無法判斷｜{head}｜副票={KIND_LABEL[sec_kind]}({numbers}) 品項數量全部未確認")
        return

    def shortfall(combo) -> int:
        return sum(max(0, need - counts.get(item, 0)) for item, need in combo.items())

    best = min(combos, key=shortfall)
    optional = _secondary_optional(tray)
    short = {item: need - counts.get(item, 0) for item, need in best.items()
             if counts.get(item, 0) < need}
    extra = {item: n - best.get(item, 0) - optional.get(item, 0) for item, n in counts.items()
             if n > best.get(item, 0) + optional.get(item, 0)}
    sec_done = not short
    detail = "".join([f"，缺 {short}" if short else "", f"，多 {extra}" if extra else ""])
    agree = sec_done == primary_done and not extra
    sec_log("結束", f"{'一致' if agree else '不一致'}｜{head}｜副票={KIND_LABEL[sec_kind]}({numbers}) "
                    f"若當主票 {'完成' if sec_done else '未完成'}{detail}｜已辨識貼紙 {dict(counts)}")
