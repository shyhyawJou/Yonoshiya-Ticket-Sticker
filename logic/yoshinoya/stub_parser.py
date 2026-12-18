"""
stub_parser.py
==============
吉野家客戶聯小票（stub / small_order_ticket）解析器。

負責：
1. 表頭解析（時間、傳票單號）
2. 品項區解析（4 碼 POS 代碼、易混淆 POS 修正、品名模糊比對、雙開關品名反查 POS 碼）
3. 數量欄解析與 CV 補強重讀（StandaloneRecDLA 重讀、垂直對齊數量欄補框、右側漏檢墨跡補抓、細長字體 21->1 校正）
4. 轉換為標準客戶聯 JSON 結構（to_order_json）
"""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
import yaml
from loguru import logger
from rapidfuzz import fuzz, process

from logic.menu_alias import FoldedMatcher
from logic.text_utils import normalize_text
from logic.yoshinoya.stub_cv_det import (
    find_horizontal_lines,
    find_horizontal_line_spans,
    find_rightmost_ink,
    compute_qty_column_x,
    build_aligned_qty_rect,
)
from logic.yoshinoya.stub_layout import (
    Box,
    StubRow,
    crop_box,
    crop_rect,
    filter_Rotated_boxes,
    group_rows,
    split_row_columns,
    to_boxes,
)


_TIME_RE = re.compile(r"(\d{1,2})\s*[:：.\-]\s*(\d{2})")
_POS_CODE_RE = re.compile(r"(?<!\d)(\d{4})(?!\d)")
_UNIT_SUFFIX_RE = re.compile(r"^(?:ml|l|g|kg|個|丁|食|倍|円|%|％|枚|本|回|人)", re.IGNORECASE)
_PARTIAL_POS_TOKEN_RE = re.compile(r"^[\s\-:：.・]*([0-9OoＯ〇Il|｜丨！!ZzSsB０-９]{2,5})(?![0-9OoＯ〇Il|｜丨！!ZzSsB０-９])")
_PURE_DIGITS_RE = re.compile(r"^\d{1,4}$")
_QTY_RE = re.compile(r"^([1-9]\d?)$")
# 取消列：POS 左邊多印一個「消」（readers/cancellations.py 把這列從訂單扣掉）。rec 對這個字不穩：
# 2026-12-09 第一張取消小傳票同一列讀了 7 次，讀成 汁 / 温 / 漬 / 漬 / 漬 / 月，沒有一次是「消」。
# 7 次都跟 POS 黏在同一個 det 框裡（「漬1228TO…」）。一般品項列一定是 POS 數字（或 TO）開頭，所以
# 「同一個框裡 POS 前面黏著一個漢字」就當成取消列，不管讀成哪個字。獨立一個框的只認「消」：
# /tmp/stubreg 有 4 張疊了別張紙的 crop，別張紙的單字（丼 / 醤 / 豚 / 数）自己一個框、被排進品項列最前面
_CANCEL_MARK_RE = re.compile(r"^\s*消\s*")                         # 獨立的框，或框裡開頭
_CANCEL_GLUED_RE = re.compile(r"^\s*[\u3400-\u9fff](?=\d{3,5})")   # 同一個框裡緊貼 POS 的任何漢字
# 表頭單號後面多一個連字號：改單的小傳票印「147-」（2026-12-09）。單號只取數字
_NO_TRAIL_DASH_RE = re.compile(r"^(\d{2,4})[\-‐－−ー—–]+$")
# 表頭單號帶加點單的副號：「666-01」（2026-12-10）。rec 讀到整段就照樣保留成「主號-副號」，跟大傳票一樣
# （candidates.order_number_key 拆成 (666, 1)：主號相同算同一筆訂單）。以前只留數字、而且 _TIME_RE 的
# 分隔符包含 '-'，「666-01」裡的「66-01」被當成時間，剩下的 6 變成單號
_NO_SUFFIX_RE = re.compile(r"^(\d{1,4})\s*[\-‐－−ー—–]\s*(\d{1,2})$")
# 時間列框裡時間後面的數字（「22:09 666-01」黏在同一個框）：副號一起抓
_NO_TOKEN_RE = re.compile(r"\d+(?:\s*[\-‐－−ー—–]\s*\d{1,2}(?!\d))?")
_SERVICE_MARK_PREFIX_RE = re.compile(r"^(?:TO|T0|1O|7O|TD)(?=[\s　]|[^\x00-\x7F]|$)\s*", re.IGNORECASE)

# 對應 StandaloneRecDLA.predict_quantity 內部的 cx = int(cx) + 10 偏移補償
QTY_REC_X_OFFSET = 10.0

_DIGIT_CONFUSION = str.maketrans({
    "O": "0", "o": "0", "Ｏ": "0", "〇": "0",
    "I": "1", "l": "1", "|": "1", "｜": "1", "丨": "1", "！": "1", "!": "1",
    "Z": "2", "z": "2",
    "S": "5", "s": "5",
    "B": "8",
    "０": "0", "１": "1", "２": "2", "３": "3", "４": "4",
    "５": "5", "６": "6", "７": "7", "８": "8", "９": "9",
})

_DEFAULT_POS_LOOKUP: Dict[str, str] = {}

_DEFAULT_POS_CONFUSION: Dict[str, str] = {
    "9996": "5996",
    "5677": "9677",
    "9948": "9748",
}

_POS_CONFUSION_PAIRS: Dict[Tuple[str, str], float] = {
    ("5", "9"): 0.35, ("9", "5"): 0.35,
    ("7", "9"): 0.35, ("9", "7"): 0.35,
    ("1", "7"): 0.40, ("7", "1"): 0.40,
    ("0", "8"): 0.40, ("8", "0"): 0.40,
    ("3", "8"): 0.40, ("8", "3"): 0.40,
    ("6", "8"): 0.40, ("8", "6"): 0.40,
    ("1", "4"): 0.45, ("4", "1"): 0.45,
    ("2", "7"): 0.50, ("7", "2"): 0.50,
    ("0", "6"): 0.50, ("6", "0"): 0.50,
}


def _pos_weighted_distance(a: str, b: str) -> float:
    """計算兩個 4 碼 POS 字串的加權漢明距離。長度不同回傳 99.0。"""
    if len(a) != 4 or len(b) != 4:
        return 99.0
    if a == b:
        return 0.0
    dist = 0.0
    for ca, cb in zip(a, b):
        if ca != cb:
            dist += _POS_CONFUSION_PAIRS.get((ca, cb), 1.0)
    return dist


def _pos_weighted_edit_distance(
    a: str,
    b: str,
    ins_cost: float = 0.80,
    del_cost: float = 0.80,
) -> float:
    """計算實測 POS 字串 a 與標準 4 碼 POS 字串 b 的字形加權編輯距離（Weighted Levenshtein）。"""
    if not a or not b:
        return 99.0
    if a == b:
        return 0.0
    m, n = len(a), len(b)
    prev = [j * ins_cost for j in range(n + 1)]
    for i in range(1, m + 1):
        ca = a[i - 1]
        curr = [i * del_cost]
        for j in range(1, n + 1):
            cb = b[j - 1]
            sub_cost = 0.0 if ca == cb else _POS_CONFUSION_PAIRS.get((ca, cb), 1.0)
            curr.append(min(
                prev[j] + del_cost,
                curr[j - 1] + ins_cost,
                prev[j - 1] + sub_cost,
            ))
        prev = curr
    return float(prev[-1])

_DEFAULT_QTY_CORRECTIONS: Dict[str, int] = {
    "21": 1,
}


def _one_edit_codes(reads: Sequence[str], table) -> set:
    """跟任一個讀到的數字字串只差一個字（替換 / 多一碼 / 少一碼）的 4 碼合法 POS（含本身）。"""
    out = set()
    digits = "0123456789"
    for r in reads:
        r = "".join(ch for ch in (r or "") if ch.isdigit())
        if not r:
            continue
        cand = {r}
        if len(r) == 4:
            cand |= {r[:i] + d + r[i + 1:] for i in range(4) for d in digits}
        elif len(r) == 3:
            cand |= {r[:i] + d + r[i:] for i in range(4) for d in digits}
        elif len(r) == 5:
            cand |= {r[:i] + r[i + 1:] for i in range(5)}
        out |= {c for c in cand if len(c) == 4 and c in table}
    return out


def _normalize_digits(s: str) -> str:
    return (s or "").translate(_DIGIT_CONFUSION).strip()


def _no_token(tok: str) -> str:
    """'666 - 01' / '666－01' → '666-01'；沒有副號的照原樣"""
    m = _NO_SUFFIX_RE.match(tok.strip())
    return f"{m.group(1)}-{m.group(2)}" if m else tok.strip()


def ticket_no_key(no) -> Optional[Tuple[int, ...]]:
    """'666-01' → (666, 1)、'0666' → (666,)；比較單號用（跟 readers/candidates.order_number_key 同一套）"""
    try:
        return tuple(int(p) for p in str(no).split("-")) if no else None
    except ValueError:
        return None


def _same_ticket_no(det, cv) -> bool:
    """det 跟 CV 讀的單號算不算一致：數值相同（0666 = 666、666-1 = 666-01）；det 帶副號、CV 只讀到主號
    （副號在框外 / 連字號沒認出來）也算，CV 確認了主號，副號照 det 的。反過來（CV 有副號、det 沒有）不算"""
    a, b = ticket_no_key(det), ticket_no_key(cv)
    if a is None or b is None:
        return False
    return a == b or (len(a) == 2 and len(b) == 1 and a[0] == b[0])


def _order_no_value(no) -> Any:
    """寫進客戶聯 JSON / 易讀 log 的 order_no：純數字轉 int，帶副號的（666-01）保留字串，不把連字號吃掉"""
    if not no:
        return None
    return int(no) if str(no).isdigit() else str(no)


@dataclass
class StubItem:
    pos_code: Optional[str]                        # 4 碼字串（如 "1102"），未確認為 None
    name: Optional[str]                            # 比對出之標準菜單名稱，未確認為 None
    raw_name: str                                  # OCR 原始品名文字（已剝離前綴 POS 與 TO）
    quantity: Optional[int]                        # 數量（1~99），未確認一律為 None（禁止填 default_1）
    score: float = 0.0                             # 品名模糊比對分數（0.0 ~ 100.0）
    qty_source: str = "missing"                    # "det" | "rec_box" | "cv_ink" | "aligned_col" | "missing"
    qty_conf: float = 0.0                          # 數量欄 OCR rec 信心（0.0 ~ 1.0），未確認為 0.0
    pos_source: str = "missing"                    # "det" | "confusion_fix" | "fuzzy_pos" | "partial_pos_fuzzy" | "custom_pos_lookup" | "name_lookup" | "name_lookup_to" | "name_lookup_ambiguous" | "missing"
    pos_conf: float = 0.0                          # POS 碼信心（0.0 ~ 1.0）
    raw_pos: Optional[str] = None                  # OCR 原始讀到的 POS 字串（修正前，含殘缺 2~5 碼）
    pos_candidates: Tuple[str, ...] = ()           # 當由品名反查或模糊平手時對應多個 POS 碼的候選清單
    name_source: str = "missing"                   # "pos_exact" | "fuzzy_name" | "pos_override_conflict" | "raw" | "missing"
    sub_items: Tuple[str, ...] = ()                # 命中 small_order_ticket 時直接帶出對應的貼紙組合
    stickerless: bool = False                      # 是否命中獨立無貼紙補充清單（僅辨識紀錄，不送 OrderRequirements 核對）
    pos_uncertain: bool = False                    # POS 重讀裁決後仍不確定（StubReader 會換一幀重讀，最後一次才照樣開單）
    pos_note: str = ""                             # POS 重讀裁決的說明（log 用）
    qty_uncertain: bool = False                    # 數量欄補救後仍不確定（同 pos_uncertain：換一幀重讀）
    qty_note: str = ""                             # 數量補救的說明（log 用）
    cancelled: bool = False                        # POS 左邊印「消」的取消列（quantity 仍是正數，StubReader 轉成負數）


@dataclass
class StubParse:
    time_str: Optional[str] = None                 # 表頭時間（"HH:MM"），未讀到為 None
    ticket_no: Optional[str] = None                # 傳票號碼（"397"，加點單帶副號 "666-01"），未讀到為 None（已移除 table_no）
    ticket_no_conf: float = 0.0                    # 傳票號碼 OCR rec 信心（0.0 ~ 1.0）
    ticket_no_source: str = "missing"              # "time_row_rightmost" | "fallback_row_rightmost" | "missing"
    items: List[StubItem] = field(default_factory=list)
    total_qty: Optional[int] = None                # 所有已確認數量之加總（若無任何已確認數量則為 None）
    raw_lines: List[str] = field(default_factory=list)
    fallback_rects: List[Tuple[int, int, int, int]] = field(default_factory=list)
    pos_rescued_polys: List[List[List[float]]] = field(default_factory=list)
    ticket_no_uncertain: bool = False              # 單號 CV 交叉確認不一致 / 讀不到（換一幀重讀）
    ticket_no_note: str = ""  # POS 由重讀那一塊決定的四邊形（crop 座標，疊圖洋紅）

    @property
    def ok(self) -> bool:
        return bool(self.ticket_no or self.items)

    def as_pairs(self) -> List[Tuple[str, Optional[int]]]:
        return [(it.name, it.quantity) for it in self.items if it.name]

    def as_pos_qty_pairs(self) -> List[Tuple[Optional[str], Optional[int]]]:
        """回傳 [(pos_code, quantity), ...] 供下游比對使用。"""
        return [(it.pos_code, it.quantity) for it in self.items]

    def to_order_json(self) -> Dict[str, Any]:
        """產生標準客戶聯 JSON 結構（未確認欄位明確回報 None，不填假值）。"""
        order_no_val: Any = _order_no_value(self.ticket_no)

        item_dict: Dict[str, Dict[str, Any]] = {}
        confirmed_total_qty = 0
        unconfirmed_qty_count = 0
        for idx, it in enumerate(self.items, start=1):
            q = it.quantity
            if q is not None:
                confirmed_total_qty += q
            else:
                unconfirmed_qty_count += 1

            pos_val: Any = None
            if it.pos_code:
                p_digits = "".join(ch for ch in str(it.pos_code) if ch.isdigit())
                pos_val = int(p_digits) if p_digits else it.pos_code

            conf = round(float(it.score) / 100.0, 2) if it.score else 0.0
            item_dict[str(idx)] = {
                "pos_no": pos_val,
                "pos_code": it.pos_code,
                "pos_source": it.pos_source,
                "pos_confidence": round(float(it.pos_conf), 2),
                "name": it.name or it.raw_name or "",
                "name_source": it.name_source,
                "quantity": q,
                "qty_source": it.qty_source,
                "qty_confidence": round(float(it.qty_conf), 2),
                "confidence": conf,
                "sub_items": list(it.sub_items),
                "pos_uncertain": bool(it.pos_uncertain),
                "qty_uncertain": bool(it.qty_uncertain),
                "cancelled": bool(it.cancelled),
            }

        total_val: Optional[int] = (
            0 if not self.items
            else (confirmed_total_qty if unconfirmed_qty_count < len(self.items) else None)
        )
        return {
            "order_no": order_no_val,
            "ticket_no_source": self.ticket_no_source,
            "ticket_no_confidence": round(float(self.ticket_no_conf), 2),
            "quantity": len(self.items),
            "total": total_val,
            "unconfirmed_qty_count": unconfirmed_qty_count,
            "item": item_dict,
        }

    def to_readable_yaml(self, indent: str = "  ") -> str:
        """產生易讀的標準 YAML 排版格式（空值與缺少欄位明確輸出不省略）。"""
        order_no_val: Any = _order_no_value(self.ticket_no)

        lines: List[str] = [
            f"{indent}- order_no: {order_no_val if order_no_val is not None else 'null'}",
            f"{indent}  time: {self.time_str if self.time_str is not None else 'null'}",
            f"{indent}  items:",
        ]
        if not self.items:
            lines.append(f"{indent}    []")
        else:
            for it in self.items:
                pos_str = str(it.pos_code) if it.pos_code is not None else "null"
                name_str = it.name or it.raw_name or ""
                qty_str = str(it.quantity) if it.quantity is not None else "null"
                lines.append(f"{indent}    - pos_code: {pos_str}")
                lines.append(f"{indent}      name: {name_str}")
                if it.sub_items:
                    lines.append(f"{indent}      sub_items:")
                    for sub in it.sub_items:
                        lines.append(f"{indent}        - {sub}")
                else:
                    lines.append(f"{indent}      sub_items: []")
                lines.append(f"{indent}      quantity: {qty_str}")
                if it.cancelled:
                    lines.append(f"{indent}      cancelled: true")
        return "\n".join(lines)


@dataclass
class StubTicketConfig:
    enabled: bool = False
    class_name: str = "small_order_ticket"
    stable_frames: int = 2
    max_attempts: int = 3
    enable_candidate_fallback: bool = False
    enable_full_image_fallback: bool = False
    enable_roi_refinement: bool = False
    max_tilt_deg: float = 25.0
    row_y_overlap: float = 0.45
    qty_min_x_ratio: float = 0.55
    qty_default_x_ratio: float = 0.87
    qty_max_width_ratio: float = 0.25
    header_max_y_ratio: float = 0.28
    footer_min_y_ratio: float = 0.82
    fuzzy_cutoff: float = 55.0
    noise_keywords: Tuple[str, ...] = (
        "テーブル", "ﾃｰﾌﾞﾙ", "人数", "伝票", "合計", "小計",
        "預り", "お釣", "釣り", "領収", "番号", "No", "NO",
        "係", "担当", "レジ", "税込", "税抜", "内税", "外税", "対象", "点", "名",
    )
    enable_pos_fuzzy: bool = True
    pos_max_weighted_dist: float = 0.85
    enable_pos_partial_fuzzy: bool = True    # 方案 A：當讀到 2~5 碼殘缺/多碼 POS 時，啟用字形加權編輯距離 + Top-K 菜名聯合打分
    pos_partial_max_weighted_dist: float = 1.35
    pos_edit_ins_cost: float = 0.80
    pos_edit_del_cost: float = 0.80
    stickerless_file: Optional[str] = "stub_stickerless.yaml"
    stickerless_items: Dict[str, List[str]] = field(default_factory=dict)
    # POS 重讀裁決（logic/yoshinoya/stub_pos_reader.py）：POS 跟品名對不上、或 POS 是補出來的時候，
    # 把 POS 那一段單獨切出來重讀，原文 / 重讀 / 品名提名的候選比像素分數
    enable_pos_reread: bool = True
    pos_reread_agree: float = 70.0           # 品名跟 POS 的菜名相似度 >= 這個 = 對得上
    pos_reread_nominate: float = 85.0        # 品名跟某個 POS 的菜名相似度 >= 這個，才提名那個 POS 當候選
    pos_reread_margin: float = 3.0           # 第一名比第二名高多少 log 機率才採用（不到 = 不確定）
    # 數量欄補救（logic/yoshinoya/stub_qty_reader.py）：轉正、全部列投票找數量欄、欄上找墨跡重讀。false = 舊的最右墨跡補救
    enable_qty_rescue: bool = True
    enable_ticket_no_rescue: bool = True     # 單號（stub_ticket_no.py）：右上角 CV 補讀 / 交叉確認
    qty_rescue_margin: float = 3.0           # 數量重讀第一名比第二名高多少才採用（不到 = 數量存疑）
    enable_pos_lookup: bool = False          # 開關 1 (方案 A)：當 OCR 沒讀到 4 碼 POS 時，是否允許由品名反查補齊 POS 碼
    enable_custom_pos_lookup: bool = False   # 開關 2 (方案 B)：是否啟用 stub_ticket.yaml 內的 pos_lookup 手動覆寫表
    pos_lookup: Dict[str, str] = field(default_factory=dict)
    pos_confusion: Dict[str, str] = field(default_factory=lambda: dict(_DEFAULT_POS_CONFUSION))
    qty_corrections: Dict[str, int] = field(default_factory=lambda: dict(_DEFAULT_QTY_CORRECTIONS))

    @classmethod
    def from_yaml(cls, path: Optional[str]) -> "StubTicketConfig":
        if not path or not os.path.isfile(path):
            return cls()
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        layout = raw.get("layout") or {}
        mmr_cv = raw.get("mmr_cv_enhance") or {}
        kw = layout.get("noise_keywords")

        enable_pos_fuzzy = bool(layout.get("enable_pos_fuzzy", raw.get("enable_pos_fuzzy", True)))
        pos_max_weighted_dist = float(layout.get("pos_max_weighted_dist", raw.get("pos_max_weighted_dist", 0.85)))
        enable_pos_partial_fuzzy = bool(
            layout.get("enable_pos_partial_fuzzy", raw.get("enable_pos_partial_fuzzy", True))
        )
        pos_partial_max_weighted_dist = float(
            layout.get("pos_partial_max_weighted_dist", raw.get("pos_partial_max_weighted_dist", 1.35))
        )
        pos_edit_ins_cost = float(layout.get("pos_edit_ins_cost", raw.get("pos_edit_ins_cost", 0.80)))
        pos_edit_del_cost = float(layout.get("pos_edit_del_cost", raw.get("pos_edit_del_cost", 0.80)))
        stickerless_file = layout.get("stickerless_file", raw.get("stickerless_file", "stub_stickerless.yaml"))
        stickerless_items = cls._load_stickerless_items(path, stickerless_file, layout.get("stickerless_items"))
        enable_pos_lookup = bool(layout.get("enable_pos_lookup", raw.get("enable_pos_lookup", False)))
        reread = layout.get("pos_reread") or {}
        enable_custom_pos_lookup = bool(
            layout.get("enable_custom_pos_lookup", raw.get("enable_custom_pos_lookup", False))
        )
        pos_lookup_raw = layout.get("pos_lookup")
        pos_lookup = (
            {str(k): str(v) for k, v in pos_lookup_raw.items()}
            if isinstance(pos_lookup_raw, dict)
            else {}
        )

        pos_confusion = dict(_DEFAULT_POS_CONFUSION)
        if isinstance(layout.get("pos_confusion"), dict):
            for k, v in layout["pos_confusion"].items():
                pos_confusion[str(k)] = str(v)

        qty_corrections = dict(_DEFAULT_QTY_CORRECTIONS)
        if isinstance(layout.get("qty_corrections"), dict):
            for k, v in layout["qty_corrections"].items():
                qty_corrections[str(k)] = int(v)

        return cls(
            enabled=bool(raw.get("enabled", True)),
            class_name=str(raw.get("class_name", cls.class_name)),
            stable_frames=int(raw.get("stable_frames", cls.stable_frames)),
            max_attempts=int(raw.get("max_attempts", cls.max_attempts)),
            enable_candidate_fallback=bool(mmr_cv.get("enable_candidate_fallback", False)),
            enable_full_image_fallback=bool(mmr_cv.get("enable_full_image_fallback", False)),
            enable_roi_refinement=bool(mmr_cv.get("enable_roi_refinement", False)),
            max_tilt_deg=float(layout.get("max_tilt_deg", cls.max_tilt_deg)),
            row_y_overlap=float(layout.get("row_y_overlap", cls.row_y_overlap)),
            qty_min_x_ratio=float(layout.get("qty_min_x_ratio", cls.qty_min_x_ratio)),
            qty_default_x_ratio=float(layout.get("qty_default_x_ratio", cls.qty_default_x_ratio)),
            qty_max_width_ratio=float(layout.get("qty_max_width_ratio", cls.qty_max_width_ratio)),
            header_max_y_ratio=float(layout.get("header_max_y_ratio", cls.header_max_y_ratio)),
            footer_min_y_ratio=float(layout.get("footer_min_y_ratio", cls.footer_min_y_ratio)),
            fuzzy_cutoff=float(layout.get("fuzzy_cutoff", cls.fuzzy_cutoff)),
            noise_keywords=tuple(kw) if kw else cls.noise_keywords,
            enable_pos_fuzzy=enable_pos_fuzzy,
            pos_max_weighted_dist=pos_max_weighted_dist,
            enable_pos_partial_fuzzy=enable_pos_partial_fuzzy,
            pos_partial_max_weighted_dist=pos_partial_max_weighted_dist,
            pos_edit_ins_cost=pos_edit_ins_cost,
            pos_edit_del_cost=pos_edit_del_cost,
            stickerless_file=stickerless_file,
            stickerless_items=stickerless_items,
            enable_qty_rescue=bool((layout.get("qty_rescue") or {}).get("enabled", cls.enable_qty_rescue)),
            enable_ticket_no_rescue=bool((layout.get("ticket_no_rescue") or {}).get("enabled", cls.enable_ticket_no_rescue)),
            qty_rescue_margin=float((layout.get("qty_rescue") or {}).get("margin", cls.qty_rescue_margin)),
            enable_pos_reread=bool(reread.get("enabled", cls.enable_pos_reread)),
            pos_reread_agree=float(reread.get("agree", cls.pos_reread_agree)),
            pos_reread_nominate=float(reread.get("nominate", cls.pos_reread_nominate)),
            pos_reread_margin=float(reread.get("margin", cls.pos_reread_margin)),
            enable_pos_lookup=enable_pos_lookup,
            enable_custom_pos_lookup=enable_custom_pos_lookup,
            pos_lookup=pos_lookup,
            pos_confusion=pos_confusion,
            qty_corrections=qty_corrections,
        )

    @staticmethod
    def _load_stickerless_items(
        cfg_path: str,
        stickerless_file: Optional[str],
        inline_items: Any = None,
    ) -> Dict[str, List[str]]:
        """讀取無貼紙補充清單檔案（與 stub_ticket.yaml 同目錄）及內嵌設定。"""
        out: Dict[str, List[str]] = {}

        def _merge(raw_map: Any) -> None:
            if not isinstance(raw_map, dict):
                return
            for name, pos_vals in raw_map.items():
                n = str(name or "").strip()
                if not n:
                    continue
                if isinstance(pos_vals, (list, tuple)):
                    codes = [str(p).strip() for p in pos_vals if str(p).strip()]
                elif pos_vals is not None:
                    codes = [str(pos_vals).strip()]
                else:
                    codes = []
                if codes:
                    cur = out.setdefault(n, [])
                    for c in codes:
                        if c not in cur:
                            cur.append(c)

        if stickerless_file:
            sf = str(stickerless_file).strip()
            target_path = sf if os.path.isabs(sf) else os.path.join(os.path.dirname(os.path.abspath(cfg_path)), sf)
            if os.path.isfile(target_path):
                with open(target_path, "r", encoding="utf-8") as fh:
                    doc = yaml.safe_load(fh) or {}
                if isinstance(doc, dict):
                    _merge(doc.get("stickerless_items") if "stickerless_items" in doc else doc)
        _merge(inline_items)
        return out


class StubParser:
    def __init__(
        self,
        menus: Sequence[str],
        cfg: Optional[StubTicketConfig] = None,
        folded: Optional[FoldedMatcher] = None,
        menu_index=None,
        small_order_ticket: Optional[Sequence[Any]] = None,
    ):
        self.cfg = cfg or StubTicketConfig()
        self.folded = folded or FoldedMatcher(menu_index)
        self._pos_reader = None              # StubPosReader，第一次需要裁決時用 rec_pred 建
        self._qty_reader = None              # StubQtyReader（同上）
        self.last_pos_rereads: int = 0
        self.max_item_qty: int = 20          # 數量候選上限；StubReader 會設成 config.yaml order_guard.max_item_qty
        self.vocab = list(dict.fromkeys(menus or []))
        self.last_qty_calls: int = 0
        self.last_qty_ms: float = 0.0
        self._cur_fallback_rects: List[Tuple[int, int, int, int]] = []

        self.pos_to_entry: Dict[str, Tuple[str, Tuple[str, ...]]] = {}
        self.name_to_pos_list: Dict[str, List[str]] = {}
        self.custom_folded_to_pos: Dict[str, str] = {}
        self.stickerless_pos_codes: set[str] = set()
        self.stickerless_folded_keys: set[str] = set()
        self.primary_folded_keys: set[str] = {
            self._fold_key(m) for m in self.vocab if m
        }

        from config import format_pos_code_str

        def _register_pos_entry(
            pos_code: Optional[str],
            name: str,
            sub_items: Tuple[str, ...],
            *,
            is_stickerless: bool = False,
            prepend_pos: bool = False,
        ) -> None:
            if not pos_code or not name:
                return
            if is_stickerless and pos_code in self.pos_to_entry:
                # 已有 menus_mapping.yaml 有貼紙定義時，以主表為準絕不覆寫
                return
            self.pos_to_entry[pos_code] = (name, sub_items)
            fk = self._fold_key(name)
            cands = self.name_to_pos_list.setdefault(fk, [])
            if prepend_pos:
                if pos_code in cands:
                    cands.remove(pos_code)
                cands.insert(0, pos_code)
            elif pos_code not in cands:
                cands.append(pos_code)
            self.vocab.append(name)
            if is_stickerless:
                self.stickerless_pos_codes.add(pos_code)
                self.stickerless_folded_keys.add(fk)
            else:
                self.primary_folded_keys.add(fk)

        if small_order_ticket:
            for r in small_order_ticket:
                p_raw = getattr(r, "pos_code", None) or (r.get("pos_code") if isinstance(r, dict) else None)
                pos_code = format_pos_code_str(p_raw)
                n_raw = getattr(r, "name", None) or (r.get("name") if isinstance(r, dict) else "")
                name = str(n_raw).strip()
                subs_raw = getattr(r, "sub_items", None) or (r.get("sub_items") if isinstance(r, dict) else ())
                sub_items = tuple(str(s).strip() for s in (subs_raw or ()) if str(s).strip())
                _register_pos_entry(pos_code, name, sub_items, is_stickerless=False)

        if self.cfg.enable_custom_pos_lookup and self.cfg.pos_lookup:
            for k_name, v_pos in self.cfg.pos_lookup.items():
                pos_str = format_pos_code_str(v_pos)
                if not pos_str:
                    continue
                fk = self._fold_key(k_name)
                self.custom_folded_to_pos[fk] = pos_str
                if pos_str not in self.pos_to_entry:
                    _register_pos_entry(pos_str, k_name, (), is_stickerless=False, prepend_pos=True)
                else:
                    cands = self.name_to_pos_list.setdefault(fk, [])
                    if pos_str in cands:
                        cands.remove(pos_str)
                    cands.insert(0, pos_str)
                    self.vocab.append(k_name)
                    self.primary_folded_keys.add(fk)

        if self.cfg.stickerless_items:
            for s_name, s_pos_list in self.cfg.stickerless_items.items():
                name = str(s_name).strip()
                if not name:
                    continue
                pos_iter = s_pos_list if isinstance(s_pos_list, (list, tuple)) else [s_pos_list]
                for p_raw in pos_iter:
                    pos_code = format_pos_code_str(p_raw)
                    _register_pos_entry(pos_code, name, (), is_stickerless=True)

        # 若無貼紙折疊名與主表任一品項同名，主表優先
        self.stickerless_folded_keys -= self.primary_folded_keys

        self.vocab = list(dict.fromkeys(self.vocab))
        self._folded_map = self.folded.folded_map(self.vocab)
        self._folded_keys = list(self._folded_map.keys())

    def _fold_key(self, text: str) -> str:
        if not text:
            return ""
        return self.folded.fold(normalize_text(text, ignore_space=True))

    def _predict_qty_timed(
        self,
        rec_pred,
        frame_crop: np.ndarray,
        cx: float,
        cy: float,
        h: float,
        w: float,
        is_flip: bool = False,
    ) -> Tuple[Optional[str], float]:
        t0 = time.perf_counter()
        try:
            text, score = rec_pred.predict_quantity(
                frame_crop, cx=cx, cy=cy, h=h, w=w, is_flip=is_flip
            )
        except TypeError:
            # 向下相容僅接收單一裁切圖參數的舊式或輕量測試替身
            text, score = rec_pred.predict_quantity(frame_crop)
        self.last_qty_calls += 1
        self.last_qty_ms += (time.perf_counter() - t0) * 1000.0
        return text, float(score or 0.0)

    def _clean_qty_str(self, raw_text: Optional[str]) -> Optional[int]:
        if not raw_text:
            return None
        s = _normalize_digits(str(raw_text))
        if s in self.cfg.qty_corrections:
            return self.cfg.qty_corrections[s]
        for k, v in self.cfg.qty_corrections.items():
            if k in s:
                return v
        m = _QTY_RE.match(s)
        if m:
            return int(m.group(1))
        digits = "".join(ch for ch in s if ch.isdigit())
        if digits in self.cfg.qty_corrections:
            return self.cfg.qty_corrections[digits]
        if digits and 1 <= int(digits) <= 99:
            return int(digits)
        return None

    def parse(
        self,
        dt_boxes: Sequence,
        rec_res: Sequence[Tuple[str, float]],
        img: Optional[np.ndarray] = None,
        rec_pred=None,
        is_flip: bool = False,
    ) -> StubParse:
        self.last_qty_calls = 0
        self.last_qty_ms = 0.0
        self.last_pos_rereads = 0
        self._cur_fallback_rects = []
        self._cur_pos_rescued = []
        self._last_check_poly = None
        result = StubParse()
        self._img_shape = img.shape[:2] if (img is not None and img.size > 0) else None

        raw_boxes = to_boxes(dt_boxes, rec_res)
        if not raw_boxes:
            return result

        boxes = filter_Rotated_boxes(raw_boxes, self.cfg.max_tilt_deg)
        if not boxes:
            return result

        if img is not None and img.size > 0:
            height, width = float(img.shape[0]), float(img.shape[1])
        else:
            width = max(b.x1 for b in boxes)
            height = max(b.y1 for b in boxes)

        rows = group_rows(boxes, self.cfg.row_y_overlap)
        result.raw_lines = [" ".join(b.text for b in r.boxes) for r in rows]

        header_cut, separator_x_end = self._locate_bands(rows, img, height)
        # 表頭與品項之間的橫線（有找到才有）：單號 CV 用它當表頭的下界
        self._separator_y = float(header_cut) if separator_x_end is not None else None
        header_rows, item_rows = self._split_header_and_items(
            rows,
            width=width,
            height=height,
            header_cut=header_cut,
            has_separator=(separator_x_end is not None),
        )

        self._parse_header(header_rows, width, result)
        self._parse_items(
            item_rows,
            width,
            img,
            rec_pred,
            result,
            separator_x_end=separator_x_end,
            is_flip=is_flip,
        )
        self._check_ticket_no(result, rec_pred)
        result.fallback_rects = list(self._cur_fallback_rects)
        result.pos_rescued_polys = list(self._cur_pos_rescued)
        return result

    def _check_ticket_no(self, out: "StubParse", rec_pred) -> None:
        """單號（logic/yoshinoya/stub_ticket_no.py）：det 從時間那一列讀到 → CV 交叉確認，不一致就存疑；
        det 沒讀到或只靠退而求其次的規則（常抓到時間的分鐘、別張紙的數字）→ 用 CV 讀到的，CV 也讀不到就存疑。"""
        if not self.cfg.enable_ticket_no_rescue:
            return
        ctx = getattr(self, "_last_qty_ctx", None)
        det, src = out.ticket_no, out.ticket_no_source
        if ctx is None or not self._ensure_readers(rec_pred):
            if src != "time_row_rightmost":
                out.ticket_no_uncertain = True
                out.ticket_no_note = "沒有轉正座標，CV 讀不了單號"
            return
        from logic.yoshinoya.stub_ticket_no import read_ticket_no
        sep = getattr(self, "_separator_y", None)
        sep_d = None
        shp = getattr(self, "_img_shape", None)
        if sep is not None and shp:
            sep_d = float(ctx.to_d([[shp[1] / 2.0, sep]])[0][1])      # 橫線中點換到轉正座標
        cv, note = read_ticket_no(ctx, self._pos_reader, item_rids=getattr(self, "_item_rids", None),
                                  separator_y=sep_d)
        agree = cv is not None and _same_ticket_no(det, cv.number)
        if src == "time_row_rightmost" and det:
            if cv is not None and not agree:
                out.ticket_no_uncertain = True
                out.ticket_no_note = f"det 讀到 {det}（時間那一列），CV {note}，不一致"
                logger.warning(f"[單號存疑] {out.ticket_no_note}")
            elif cv is not None:
                logger.info(f"[單號重讀] 確認 {det}：{note}")
            return
        if cv is not None and det and not agree:
            # det 只靠退而求其次的規則讀到、CV 又讀出不同的數字：兩邊都不夠可靠，存疑（換一幀重讀）
            out.ticket_no_uncertain = True
            out.ticket_no_note = f"det {det}（{src}）跟 CV {cv.number} 不一致：{note}"
            logger.warning(f"[單號存疑] {out.ticket_no_note}")
            return
        if cv is not None:
            if agree and len(ticket_no_key(det) or ()) > len(ticket_no_key(cv.number) or ()):
                # det 有副號（666-01）、CV 只確認到主號：留 det 的完整單號，不被 CV 縮短
                out.ticket_no_note = f"{det}（{src}）CV 確認主號 {cv.number}：{note}"
                logger.info(f"[單號重讀] {out.ticket_no_note}")
                return
            out.ticket_no_note = f"{det or '-'}（{src}）→ {cv.number}：{note}"
            logger.info(f"[單號重讀] {out.ticket_no_note}")
            if not agree:
                self._cur_pos_rescued.append(cv.poly)      # det 沒讀到、CV 補回來的才畫洋紅
            out.ticket_no, out.ticket_no_source, out.ticket_no_conf = cv.number, "cv_header", cv.conf
            return
        out.ticket_no_uncertain = True
        out.ticket_no_note = f"det {det or '-'}（{src}），CV {note}"
        logger.warning(f"[單號存疑] {out.ticket_no_note}")

    def _locate_bands(
        self,
        rows: List[StubRow],
        img: Optional[np.ndarray],
        height: float,
    ) -> Tuple[float, Optional[float]]:
        spans = find_horizontal_line_spans(img)
        top_spans = [(y_c, x0, x1) for (y_c, x0, x1) in spans if 0.08 * height <= y_c <= 0.50 * height]

        separator_x_end: Optional[float] = None
        if top_spans:
            # 優先取上方有文字框的第一條水平分隔線，記錄其 Y 座標與右邊界（尾端 x1）
            valid_top = [sp for sp in top_spans if any(r.cy < sp[0] for r in rows)] or top_spans
            first_sep = valid_top[0]
            header_cut = float(first_sep[0])
            separator_x_end = float(first_sep[2])
        else:
            header_cut = height * self.cfg.header_max_y_ratio
            for r in rows:
                joined = "".join(b.text for b in r.boxes)
                if _TIME_RE.search(joined) and r.y1 < height * 0.45:
                    header_cut = max(header_cut, r.y1 + 2.0)
                    break

        return header_cut, separator_x_end

    def _is_explicit_item_row(self, row: StubRow, width: float) -> bool:
        """判斷無水平分隔線時，位於備援切線內的列是否明確為菜單品項列（避免誤吞第一道菜）。"""
        body_boxes, _ = split_row_columns(
            row, width, self.cfg.qty_min_x_ratio, self.cfg.qty_max_width_ratio
        )
        body_text = " ".join(b.text.strip() for b in body_boxes if b.text.strip()).strip()
        body_boxes, body_text, _, _ = self._strip_cancel_mark(body_boxes, body_text)
        if not body_text or self._is_noise_row(body_text):
            return False

        raw_pos, _, partial_pos, _, has_to_mark, clean_name = self._extract_pos_and_body(
            body_boxes, body_text
        )
        if not clean_name:
            return False

        norm_pos = self.cfg.pos_confusion.get(raw_pos, raw_pos) if raw_pos else None
        if norm_pos and self.pos_to_entry and norm_pos in self.pos_to_entry:
            return True
        if not self.pos_to_entry and raw_pos and has_to_mark:
            return True
        if has_to_mark and (raw_pos or partial_pos):
            matched_name, score = self._match_name(clean_name)
            if matched_name and score >= 85.0:
                return True
        return False

    def _split_header_and_items(
        self,
        rows: List[StubRow],
        width: float,
        height: float,
        header_cut: float,
        has_separator: bool,
    ) -> Tuple[List[StubRow], List[StubRow]]:
        """依分隔線或備援高度切分表頭與品項區；無分隔線時保護緊貼時間列下方的明確品項不被比例線硬切掉。"""
        header_rows = [r for r in rows if r.cy <= header_cut]
        item_rows = [r for r in rows if r.cy > header_cut]

        if not has_separator and header_rows:
            time_y1: Optional[float] = None
            for r in header_rows:
                joined = "".join(b.text for b in r.boxes)
                if _TIME_RE.search(joined) and r.y1 < height * 0.45:
                    time_y1 = r.y1
                    break

            first_item_idx: Optional[int] = None
            for idx, r in enumerate(header_rows):
                if time_y1 is not None and r.cy <= time_y1:
                    continue
                if self._is_explicit_item_row(r, width):
                    first_item_idx = idx
                    break

            if first_item_idx is not None:
                item_rows = header_rows[first_item_idx:] + item_rows
                header_rows = header_rows[:first_item_idx]

        # 若表頭切分導致品項區為空，退回從非表頭列取品項
        if not item_rows and len(rows) > 1:
            header_rows = rows[:1]
            item_rows = rows[1:]

        return header_rows, item_rows

    def _parse_header(self, rows: List[StubRow], width: float, out: StubParse) -> None:
        """
        解析小傳票表頭（時間、傳票單號 ticket_no）：
        1. 逐列檢查時間框與最右側數字框。
        2. 每一列若有多個數字框，只取該列最右側（cx 最大）的數字框連同 conf。
        3. 優先將「與時間框同一水平列」的最右側數字指定為 ticket_no（ticket_no_source = "time_row_rightmost"）。
        4. 若時間列無數字或未定位時間，取右側候選數字長度 >= 2 的最後一列數字為 ticket_no（ticket_no_source = "fallback_row_rightmost"）。
        5. 已徹底移除 table_no。
        """
        time_row_idx: Optional[int] = None
        row_rightmost_nums: List[Tuple[int, float, str, float]] = []  # (r_idx, cx, tok, conf)

        for r_idx, r in enumerate(rows):
            # 若整列僅為外帶服務標記（如 'TO'），略過不計入號碼列
            joined_plain = "".join(b.text.strip() for b in r.boxes)
            if _SERVICE_MARK_PREFIX_RE.fullmatch(joined_plain):
                continue

            row_nums: List[Tuple[float, str, float]] = []
            for b in r.boxes:
                t = b.text.strip()
                if not t:
                    continue
                cleaned = _normalize_digits(t)
                # 帶副號的單號（666-01）先認：_TIME_RE 的分隔符包含 '-'，不先攔下來會被當成時間。
                # 只認右半部的框（時間印在左邊），時間讀成「22-09」才不會被當成單號
                suffixed = _NO_SUFFIX_RE.match(cleaned) if b.cx >= width * 0.45 else None
                if suffixed:
                    row_nums.append((b.cx, _no_token(cleaned), float(b.conf)))
                    continue
                m = _TIME_RE.search(t)
                if m:
                    if out.time_str is None:
                        out.time_str = f"{int(m.group(1)):02d}:{m.group(2)}"
                    time_row_idx = r_idx
                    rest = (t[:m.start()] + " " + t[m.end():]).strip()
                    for tok in _NO_TOKEN_RE.findall(rest):
                        row_nums.append((b.cx + 1.0, _no_token(tok), float(b.conf)))
                    continue

                dash = _NO_TRAIL_DASH_RE.match(cleaned)
                if dash:
                    cleaned = dash.group(1)
                if _PURE_DIGITS_RE.match(cleaned):
                    row_nums.append((b.cx, cleaned, float(b.conf)))
                elif b.cx >= width * 0.45:
                    # 僅當框位於右半部且以 2~4 碼數字結尾（如 'No.381'）時才擷取，排除左側 '枚7番号' 類雜訊
                    m_tail = re.search(r"(\d{2,4})$", t)
                    if m_tail:
                        row_nums.append((b.cx, m_tail.group(1), float(b.conf)))

            if row_nums:
                # 同一水平列只取最右側（cx 最大）的數字
                rightmost = max(row_nums, key=lambda x: x[0])
                row_rightmost_nums.append((r_idx, rightmost[0], rightmost[1], rightmost[2]))

        if not row_rightmost_nums:
            return

        # 優先規則：與時間（如 16:50 / 12:12）同一水平列的最右側數字即為 ticket_no
        if time_row_idx is not None:
            same_row_hits = [item for item in row_rightmost_nums if item[0] == time_row_idx]
            if same_row_hits:
                _, _, tok, conf = same_row_hits[-1]
                out.ticket_no = tok
                out.ticket_no_conf = conf
                out.ticket_no_source = "time_row_rightmost"
                return

        # 次要規則（時間漏讀或未同列時）：取長度 >= 2 的最後一列數字
        valid_cands = [item for item in row_rightmost_nums if len(item[2]) >= 2]
        if valid_cands:
            _, _, tok, conf = valid_cands[-1]
            out.ticket_no = tok
            out.ticket_no_conf = conf
            out.ticket_no_source = "fallback_row_rightmost"

    @staticmethod
    def _strip_cancel_mark(body_boxes: List[Box], body_text: str) -> Tuple[List[Box], str, bool, bool]:
        """列首的「消」（取消列記號，或 POS 前面黏著的任何一個漢字，見 _CANCEL_MARK_RE）拿掉，後面照一般品項列解析。

        回傳 (框, 文字, 是不是取消列, 「消」是不是跟 POS 在同一個 det 框裡)。「消」自己一個框就整個拿掉；
        跟 POS 框在一起（「消4340」）只改那個框的文字，框的位置不變（POS 重讀會切到「消」，見 _check_pos）。
        """
        if not body_boxes:
            return body_boxes, body_text, False, False
        i = next((k for k, b in enumerate(body_boxes) if b.text.strip()), None)
        if i is None:
            return body_boxes, body_text, False, False
        first = body_boxes[i]
        if _CANCEL_GLUED_RE.match(first.text):
            rest = _CANCEL_GLUED_RE.sub("", first.text, count=1)
        elif _CANCEL_MARK_RE.match(first.text):
            rest = _CANCEL_MARK_RE.sub("", first.text, count=1)
        else:
            return body_boxes, body_text, False, False
        if rest.strip():
            boxes = body_boxes[:i] + [replace(first, text=rest)] + body_boxes[i + 1:]
            in_box = True
        else:
            boxes = body_boxes[:i] + body_boxes[i + 1:]
            in_box = False
        text = " ".join(b.text.strip() for b in boxes if b.text.strip()).strip()
        return boxes, text, True, in_box

    def _is_noise_row(self, text: str) -> bool:
        if not text:
            return True
        if _TIME_RE.search(text):
            return True
        return any(kw in text for kw in self.cfg.noise_keywords)

    def _strip_item_prefix(self, text: str) -> str:
        """剝離品名前綴殘留的 1~5 碼不完整 POS 數字與外帶服務標記（如 '961TO 黒カレー' -> '黒カレー'）。"""
        s = re.sub(r"^[\d\s\-:：.・]+", "", text or "").strip()
        s = _SERVICE_MARK_PREFIX_RE.sub("", s).strip()
        s = re.sub(r"^[\s\-:：.・]+", "", s).strip()
        return s

    def _extract_pos_and_body(
        self,
        body_boxes: List[Box],
        body_text: str,
    ) -> Tuple[Optional[str], float, Optional[str], float, bool, str]:
        """從品項列左側文字中萃取 4 碼或殘缺 2~5 碼 POS、信心度、TO 標記與乾淨品名。"""
        raw_pos: Optional[str] = None
        raw_pos_conf: float = 0.0
        partial_pos: Optional[str] = None
        partial_pos_conf: float = 0.0
        name_text = body_text

        # 1. 先嘗試抽取完整 4 碼 POS（保留原範圍檢查與單位保護）
        m = _POS_CODE_RE.search(body_text)
        if m and m.start() <= 6 and not _UNIT_SUFFIX_RE.match(body_text[m.end():]):
            raw_pos = m.group(1)
            name_text = (body_text[:m.start()] + body_text[m.end():]).strip()
            for b in body_boxes:
                if raw_pos in b.text:
                    raw_pos_conf = float(b.conf)
                    break
        elif body_boxes:
            first_norm = _normalize_digits(body_boxes[0].text)
            if re.fullmatch(r"\d{4}", first_norm) and len(body_boxes) > 1:
                raw_pos = first_norm
                raw_pos_conf = float(body_boxes[0].conf)
                name_text = " ".join(b.text.strip() for b in body_boxes[1:]).strip()

        # 2. 若未抽到標準 4 碼，檢查開頭混淆 4 碼（如 90O1）或 2~5 碼殘缺/多碼 POS（方案 A）
        if raw_pos is None:
            if body_boxes:
                first_norm = _normalize_digits(body_boxes[0].text)
                if (
                    self.cfg.enable_pos_partial_fuzzy
                    and re.fullmatch(r"\d{2,5}", first_norm)
                    and len(body_boxes) > 1
                ):
                    rest_boxes = " ".join(b.text.strip() for b in body_boxes[1:]).strip()
                    if rest_boxes and not _UNIT_SUFFIX_RE.match(rest_boxes):
                        partial_pos = first_norm
                        partial_pos_conf = float(body_boxes[0].conf)
                        name_text = rest_boxes

            if raw_pos is None and partial_pos is None:
                pm = _PARTIAL_POS_TOKEN_RE.match(body_text)
                if pm:
                    after = body_text[pm.end():]
                    norm_tok = _normalize_digits(pm.group(1))
                    if (
                        after.strip()
                        and not _UNIT_SUFFIX_RE.match(after.lstrip())
                        and re.fullmatch(r"\d{2,5}", norm_tok)
                    ):
                        tok_conf = float(body_boxes[0].conf) if body_boxes else 0.0
                        for b in body_boxes:
                            if pm.group(1) in b.text:
                                tok_conf = float(b.conf)
                                break
                        if len(norm_tok) == 4:
                            raw_pos = norm_tok
                            raw_pos_conf = tok_conf
                        elif self.cfg.enable_pos_partial_fuzzy:
                            partial_pos = norm_tok
                            partial_pos_conf = tok_conf
                        name_text = after.strip()

        # 先剝離前置數字再檢查 TO 標記，確保 '910 TO 豚丼・並' / '961TO 黒カレー' 能正確辨識 has_to_mark
        rest_after_num = re.sub(r"^[\d\s\-:：.・]+", "", name_text or "").strip()
        has_to_mark = bool(
            _SERVICE_MARK_PREFIX_RE.search(rest_after_num)
            or _SERVICE_MARK_PREFIX_RE.search(body_text)
        )
        clean_name = self._strip_item_prefix(name_text)
        return raw_pos, raw_pos_conf, partial_pos, partial_pos_conf, has_to_mark, clean_name

    def _resolve_partial_pos(
        self,
        partial_pos: str,
        partial_pos_conf: float,
        name_cands: List[Tuple[str, float]],
        has_to_mark: bool,
    ) -> Optional[Tuple[Optional[str], str, float, Tuple[str, ...], Optional[str], str, float, Tuple[str, ...]]]:
        """方案 A：結合字形加權編輯距離與 Top-K 菜名候選進行雙向聯合打分。"""
        if not partial_pos or not self.pos_to_entry:
            return None

        ins_cost = float(self.cfg.pos_edit_ins_cost)
        del_cost = float(self.cfg.pos_edit_del_cost)
        is_short_2 = len(partial_pos) == 2
        max_dist = (2.0 * ins_cost + 1e-6) if is_short_2 else (float(self.cfg.pos_partial_max_weighted_dist) + 1e-6)

        # (rank_cost, raw_dist, pos_code, entry_name, entry_subs, cand_score)
        scored_cands: List[Tuple[float, float, str, str, Tuple[str, ...], float]] = []
        seen_pairs: set[Tuple[str, str]] = set()

        for cand_name, cand_score in name_cands:
            if is_short_2 and cand_score < 90.0:
                continue
            fk = self._fold_key(cand_name)
            for c_pos in self.name_to_pos_list.get(fk, []):
                if (c_pos, fk) in seen_pairs:
                    continue
                seen_pairs.add((c_pos, fk))
                dist = _pos_weighted_edit_distance(partial_pos, c_pos, ins_cost=ins_cost, del_cost=del_cost)
                if dist > max_dist:
                    continue
                if is_short_2 and dist > 2.0 * ins_cost + 1e-6:
                    continue
                # 原本有 TO 標記就偏好 9 開頭的 POS（-0.15）。2026-12-04 拿掉：現場的單都是外帶、每列都有 TO，
                # 這條讓 258（1258 変更とん汁）被補成 9258
                rank_cost = dist - 0.005 * (cand_score / 100.0)
                entry_name, entry_subs = self.pos_to_entry.get(c_pos, (cand_name, ()))
                scored_cands.append((rank_cost, dist, c_pos, entry_name, entry_subs, float(cand_score)))

        if scored_cands:
            scored_cands.sort(key=lambda x: (x[0], x[1], x[2]))
            best_rank = scored_cands[0][0]
            tied = [item for item in scored_cands if abs(item[0] - best_rank) <= 1e-5]

            if len(tied) == 1:
                _, _, win_pos, win_name, win_subs, win_score = tied[0]
                return (
                    win_pos,
                    "partial_pos_fuzzy",
                    float(partial_pos_conf),
                    (win_pos,),
                    win_name,
                    "fuzzy_name",
                    float(win_score),
                    win_subs,
                )

            # 多個最佳候選平手時：僅當全體指向相同折疊菜名與相同貼紙組合才安全採用
            unique_identities = {(self._fold_key(t[3]), t[4]) for t in tied}
            tied_codes = tuple(dict.fromkeys(t[2] for t in tied))
            if len(unique_identities) == 1 and not is_short_2:
                _, _, win_pos, win_name, win_subs, win_score = tied[0]
                return (
                    win_pos,
                    "partial_pos_fuzzy",
                    float(partial_pos_conf),
                    tied_codes,
                    win_name,
                    "fuzzy_name",
                    float(win_score),
                    win_subs,
                )

            # 跨不同品項/貼紙平手：保守不強猜 pos_code，只紀錄候選清單
            return (
                None,
                "missing",
                0.0,
                tied_codes,
                name_cands[0][0],
                "fuzzy_name",
                float(name_cands[0][1]),
                (),
            )

        # 菜名無命中或候選皆超距，且為 3 碼缺 1 碼時：全庫僅檢索純缺 1 碼（無替換錯字）且唯一者
        if not name_cands and len(partial_pos) == 3:
            pure_ins_max = ins_cost + 1e-6
            global_hits: List[Tuple[str, str, Tuple[str, ...]]] = []
            for p_valid, (e_name, e_subs) in self.pos_to_entry.items():
                if _pos_weighted_edit_distance(partial_pos, p_valid, ins_cost=ins_cost, del_cost=del_cost) <= pure_ins_max:
                    global_hits.append((p_valid, e_name, e_subs))
            # 原本有 TO 標記時只留 9 開頭的；2026-12-04 拿掉，理由同上（每列都有 TO）
            if len(global_hits) == 1 or (
                len(global_hits) > 1
                and len({(self._fold_key(h[1]), h[2]) for h in global_hits}) == 1
            ):
                win_pos, win_name, win_subs = global_hits[0]
                return (
                    win_pos,
                    "partial_pos_fuzzy",
                    float(partial_pos_conf),
                    tuple(h[0] for h in global_hits),
                    win_name,
                    "pos_exact",
                    100.0 if len(global_hits) == 1 else 90.0,
                    win_subs,
                )
        return None

    def _resolve_pos_and_name(
        self,
        raw_pos: Optional[str],
        raw_pos_conf: float,
        clean_name: str,
        has_to_mark: bool = False,
        partial_pos: Optional[str] = None,
        partial_pos_conf: float = 0.0,
    ) -> Tuple[Optional[str], str, float, Tuple[str, ...], Optional[str], str, float, Tuple[str, ...], bool]:
        """
        雙向互驗、方案 A 加權編輯距離與雙開關反查邏輯：
        回傳: (pos_code, pos_source, pos_conf, pos_candidates, name, name_source, score, sub_items, stickerless)
        """
        pos_code: Optional[str] = raw_pos
        pos_source: str = "det" if raw_pos else "missing"
        pos_conf: float = float(raw_pos_conf) if raw_pos else 0.0
        pos_candidates: Tuple[str, ...] = ()

        # 1. 易混碼修正
        if raw_pos and raw_pos in self.cfg.pos_confusion:
            pos_code = self.cfg.pos_confusion[raw_pos]
            pos_source = "confusion_fix"
            pos_conf = float(raw_pos_conf)

        # 2. 品名匹配（Top-K 供方案 A 使用，Top-1 供既有流程使用）
        name_cands = self._match_name_candidates(clean_name, top_k=30)
        matched_name, score = self._match_name(clean_name)
        name: Optional[str] = matched_name
        name_source: str = "fuzzy_name" if matched_name else ("raw" if clean_name else "missing")
        sub_items: Tuple[str, ...] = ()

        # 3. 當 pos_code 存在且在 self.pos_to_entry 中（正向查表與互驗）
        if pos_code and pos_code in self.pos_to_entry:
            entry_name, entry_subs = self.pos_to_entry[pos_code]
            if not matched_name or self._fold_key(matched_name) == self._fold_key(entry_name):
                name = entry_name
                name_source = "pos_exact"
                score = max(score, 100.0 if not matched_name else score)
                sub_items = entry_subs
            else:
                # matched_name 與 entry_name 折疊後不一致
                cands = self.name_to_pos_list.get(self._fold_key(matched_name), [])
                fuzzy_cand = None
                min_dist = float("inf")
                if self.cfg.enable_pos_fuzzy:
                    for c_pos in cands:
                        d = _pos_weighted_distance(raw_pos or pos_code, c_pos)
                        if d <= self.cfg.pos_max_weighted_dist and d < min_dist:
                            min_dist = d
                            fuzzy_cand = c_pos
                if fuzzy_cand is not None:
                    pos_code = fuzzy_cand
                    pos_source = "fuzzy_pos"
                    name = matched_name
                    name_source = "fuzzy_name"
                    sub_items = self.pos_to_entry.get(fuzzy_cand, (matched_name, ()))[1]
                else:
                    name = entry_name
                    name_source = "pos_override_conflict"
                    sub_items = entry_subs

        # 4. 當 pos_code 存在但不在 self.pos_to_entry 中（且 self.pos_to_entry 非空）
        elif pos_code and self.pos_to_entry:
            fixed_pos = None
            if self.cfg.enable_pos_fuzzy:
                cands = self.name_to_pos_list.get(self._fold_key(matched_name), []) if matched_name else []
                min_dist = float("inf")
                for c_pos in cands:
                    d = _pos_weighted_distance(pos_code, c_pos)
                    if d <= self.cfg.pos_max_weighted_dist and d < min_dist:
                        min_dist = d
                        fixed_pos = c_pos
                if fixed_pos is None:
                    # 在全體 pos_to_entry 找唯一最小距離
                    best_cands = []
                    min_global_dist = self.cfg.pos_max_weighted_dist
                    for p_valid in self.pos_to_entry:
                        d = _pos_weighted_distance(pos_code, p_valid)
                        if d < min_global_dist:
                            min_global_dist = d
                            best_cands = [p_valid]
                        elif d == min_global_dist:
                            best_cands.append(p_valid)
                    if len(best_cands) == 1:
                        fixed_pos = best_cands[0]

            if fixed_pos is not None:
                pos_code = fixed_pos
                pos_source = "fuzzy_pos"
                entry_name, entry_subs = self.pos_to_entry[fixed_pos]
                name = entry_name
                name_source = "fuzzy_name" if matched_name else "pos_exact"
                sub_items = entry_subs
            else:
                # 仍不在合法集合中
                if self.cfg.enable_pos_lookup and matched_name:
                    pos_code = None

        # 4B. 方案 A：無滿 4 碼但讀到 2~5 碼殘缺/多碼 POS 時，使用加權編輯距離 + Top-K 菜名聯合打分
        elif not pos_code and partial_pos and self.cfg.enable_pos_partial_fuzzy and self.pos_to_entry:
            partial_hit = self._resolve_partial_pos(
                partial_pos=partial_pos,
                partial_pos_conf=partial_pos_conf,
                name_cands=name_cands,
                has_to_mark=has_to_mark,
            )
            if partial_hit is not None:
                (
                    pos_code, pos_source, pos_conf, pos_candidates,
                    p_name, p_name_src, p_score, sub_items
                ) = partial_hit
                if p_name is not None:
                    name = p_name
                    name_source = p_name_src
                    score = p_score

        # 5. 當無有效 pos_code 且 matched_name 存在時 — 檢查開關 1（enable_pos_lookup，無數字列維持受此開關控制）
        if not pos_code and matched_name:
            if not self.cfg.enable_pos_lookup:
                pos_code = None
                pos_source = "missing"
                pos_conf = 0.0
                if not pos_candidates:
                    pos_candidates = ()
                name = name or matched_name
                name_source = "fuzzy_name"
                sub_items = ()
            else:
                fk = self._fold_key(matched_name)
                if self.cfg.enable_custom_pos_lookup and fk in self.custom_folded_to_pos:
                    pos_code = self.custom_folded_to_pos[fk]
                    pos_source = "custom_pos_lookup"
                    pos_candidates = tuple(self.name_to_pos_list.get(fk, [pos_code]))
                    pos_conf = round(score / 100.0, 2)
                    sub_items = self.pos_to_entry.get(pos_code, (matched_name, ()))[1]
                else:
                    cands = self.name_to_pos_list.get(fk, [])
                    if cands:
                        pos_candidates = tuple(cands)
                        cands_9 = [c for c in cands if c.startswith("9")]
                        if has_to_mark and cands_9:
                            pos_code = cands_9[0]
                            pos_source = "name_lookup_to"
                        else:
                            pos_code = cands[0]
                            pos_source = "name_lookup" if len(cands) == 1 else "name_lookup_ambiguous"
                        pos_conf = round(score / 100.0, 2)
                        sub_items = self.pos_to_entry.get(pos_code, (matched_name, ()))[1]
                    else:
                        pos_code = None
                        pos_source = "missing"
                        pos_conf = 0.0
                        pos_candidates = ()
                        sub_items = ()

        # 6. 保底品名與來源
        if not name:
            if pos_code and pos_code in self.pos_to_entry:
                name = self.pos_to_entry[pos_code][0]
                name_source = "pos_exact"
                sub_items = self.pos_to_entry[pos_code][1]
            elif clean_name:
                name = clean_name
                name_source = "raw"
            else:
                name = None
                name_source = "missing"

        # 7. 無貼紙補充清單判別（以主表優先，絕不誤將有貼紙品項標為無貼紙）
        stickerless = False
        if pos_code and pos_code in self.stickerless_pos_codes:
            stickerless = True
            sub_items = ()
        elif not pos_code and name and self._fold_key(name) in self.stickerless_folded_keys:
            stickerless = True
            sub_items = ()

        return (
            pos_code, pos_source, pos_conf, pos_candidates,
            name, name_source, score, sub_items, stickerless
        )

    # ------------------------------------------------------------------
    # POS 重讀裁決（2026-12-04）
    # ------------------------------------------------------------------
    def _ensure_readers(self, rec_pred) -> bool:
        """POS 重讀與數量欄補救共用同一個 rec 模型（StandaloneRecDLA），第一次用到才建。"""
        if self._pos_reader is not None:
            return True
        if rec_pred is None or not hasattr(rec_pred, "rec_model"):
            return False
        from logic.yoshinoya.stub_pos_reader import StubPosReader, ctc_log_probs
        from logic.yoshinoya.stub_qty_reader import StubQtyReader
        self._pos_reader = StubPosReader(rec_pred)
        self._ctc = ctc_log_probs
        self._qty_reader = StubQtyReader(self._pos_reader, max_qty=self.max_item_qty,
                                         margin=self.cfg.qty_rescue_margin)
        return True

    def _name_sim(self, clean_name: str, pos_code: Optional[str]) -> float:
        """品名跟這個 POS 的菜名有多像（0~100）。OCR 常把 持帰り 讀成 特帰り，先換回來再比。"""
        entry = self.pos_to_entry.get(pos_code or "")
        if not entry or not clean_name:
            return 0.0
        a = self._fold_key(clean_name.replace("特帰", "持帰"))
        b = self._fold_key(entry[0])
        return float(fuzz.WRatio(a, b)) if a and b else 0.0

    def _check_pos(
        self,
        body_boxes: List[Box],
        img: Optional[np.ndarray],
        rec_pred,
        raw_pos: Optional[str],
        partial_pos: Optional[str],
        clean_name: str,
        resolved: Tuple,
        has_pos_column: bool,
        cancel_in_box: bool = False,
    ) -> Tuple[Tuple, bool, str]:
        """POS 為主、品名只在對不上時觸發、最後由像素決定。回傳 (resolved, 不確定, 說明)。

        - 原文 4 碼合法、品名對得上（或品名讀不出來）：不重讀，照原文。
        - 其餘（對不上、POS 是補出來的、det 框從 TO 開始）：POS 那一段單獨重讀
          （logic/yoshinoya/stub_pos_reader.py），候選 = 原文 / 目前的結果 / 重讀 /
          整張 POS 表的像素第一名 / 品名提名且跟讀到的只差一碼的 POS；第一名比第二名高
          pos_reread_margin 以上、而且品名也支持（或就是原文）才採用，否則不確定。
        - 讀到乾淨的 4 碼但不在 POS 表、重讀也一樣：照原樣保留（菜單缺漏），不修正成別的碼。
        """
        cfg = self.cfg
        self._last_check_poly = None
        if not cfg.enable_pos_reread or img is None or rec_pred is None or not hasattr(rec_pred, "rec_model"):
            return resolved, False, ""
        pos_code = resolved[0]
        usable = len(self._fold_key(clean_name or "")) >= 2
        if (pos_code and pos_code in self.pos_to_entry and raw_pos == pos_code
                and (not usable or self._name_sim(clean_name, pos_code) >= cfg.pos_reread_agree)):
            return resolved, False, ""
        if not body_boxes or not self.pos_to_entry:
            return resolved, False, ""
        if cancel_in_box:
            # 取消列的「消」跟 POS 在同一個 det 框：重讀往框左緣切，切到的是「消」不是 POS，不重讀。
            # det 原文是合法 4 碼就照用：重讀要防的是 det 框左緣切掉第一碼（4340 → 1340），這裡框的左緣在
            # 「消」上，第一碼不會被切掉。取消列的品名是反白印的（黑底白字，2026-12-09），rec 讀不出來，
            # 所以品名對不上很正常，不能拿來否決 POS
            if pos_code and pos_code in self.pos_to_entry and raw_pos == pos_code:
                return resolved, False, (f"取消列：POS {pos_code} 跟「消」同一個 det 框，照 det 原文"
                                         f"（品名「{clean_name}」反白讀不準，不比）")
            return resolved, True, (f"「{clean_name}」取消列的「消」跟 POS 在同一個 det 框，不重讀"
                                    f"（原文 {raw_pos or partial_pos or '-'}）")
        left_of_box = not (raw_pos or partial_pos)
        if left_of_box and not has_pos_column:
            return resolved, False, ""          # 這張小傳票本來就沒印 POS（例：2026-11-13 的 TO ※ご飯軽め）

        self._ensure_readers(rec_pred)
        px = self._pos_reader.read(img, body_boxes[0].poly, left_of_box=left_of_box)
        self.last_pos_rereads += 1
        name_ok = (not usable) or (pos_code in self.pos_to_entry
                                   and self._name_sim(clean_name, pos_code) >= cfg.pos_reread_agree)
        if px is None:
            if left_of_box:
                return resolved, True, f"「{clean_name}」det 框從 TO 開始，框左邊找不到 POS"
            return resolved, not name_ok, f"「{clean_name}」重讀切不到 POS 那一段（原文 {raw_pos or partial_pos}）"

        if raw_pos and raw_pos not in self.pos_to_entry and px.greedy == raw_pos:
            return resolved, False, f"POS {raw_pos} 不在小傳票 POS 表（重讀也是 {raw_pos}），照原樣保留"

        # 候選：跟原文 / 重讀只差一碼以內的合法 POS（加上目前的結果）。像素分數在這群裡比，
        # 第二名也從這群來，所以「差距」是跟最像的鄰居比，不是跟整張表裡不相干的碼比
        reads = [x for x in (raw_pos, partial_pos, px.greedy) if x]
        pool = _one_edit_codes(reads, self.pos_to_entry)
        if pos_code in self.pos_to_entry:
            pool.add(pos_code)
        if not pool:
            return resolved, True, (f"原文 {raw_pos or partial_pos or '-'}、重讀 {px.greedy or '-'}"
                                    f"{'（框左邊）' if left_of_box else ''}：差一碼以內沒有合法 POS")
        pool = sorted(pool)
        sc = self._ctc(px.lp, pool)
        order = np.argsort(-sc)
        best = pool[int(order[0])]
        second = pool[int(order[1])] if len(pool) > 1 else "-"
        margin = float(sc[order[0]] - sc[order[1]]) if len(pool) > 1 else 99.0
        # 列在 log 裡的候選：像素前 3 名 + 品名提名的
        cands = [pool[int(i)] for i in order[:3]]
        if usable:
            cands += [c for c in pool if c not in cands and self._name_sim(clean_name, c) >= cfg.pos_reread_nominate]
        sim_best = self._name_sim(clean_name, best) if usable else 0.0
        detail = (f"原文 {raw_pos or partial_pos or '-'}、重讀 {px.greedy or '-'}"
                  f"{'（框左邊）' if left_of_box else ''}、候選 {'/'.join(cands)}｜"
                  f"{best} 比 {second} 高 {margin:.1f}，品名「{clean_name}」相似度 {sim_best:.0f}")
        accept = margin >= cfg.pos_reread_margin and (
            not usable or sim_best >= cfg.pos_reread_agree or best == raw_pos)
        if not accept:
            return resolved, True, detail
        if best != raw_pos:
            # 最後的 POS 是重讀那一塊決定的（不是 det 原文）：疊圖畫洋紅，跟大傳票的 CV 補救一樣
            self._last_check_poly = px.poly
        if best == pos_code:
            return resolved, False, "確認 " + detail
        entry_name, entry_subs = self.pos_to_entry[best]
        stickerless = best in self.stickerless_pos_codes
        new = (best, "pos_reread", round(min(1.0, margin / 10.0), 2), tuple(cands),
               entry_name, "pos_exact", max(float(resolved[6] or 0.0), sim_best),
               () if stickerless else entry_subs, stickerless)
        return new, False, f"{pos_code or '-'} → {best}：" + detail

    def _parse_items(
        self,
        rows: List[StubRow],
        width: float,
        img: Optional[np.ndarray],
        rec_pred,
        out: StubParse,
        separator_x_end: Optional[float] = None,
        is_flip: bool = False,
    ) -> None:
        img_w = int(img.shape[1]) if (img is not None and img.size > 0) else int(width)
        img_h = int(img.shape[0]) if (img is not None and img.size > 0) else 0

        all_box_hs = [b.h for r in rows for b in r.boxes if b.h > 4]
        ref_box_h = float(np.median(all_box_hs)) if all_box_hs else 24.0

        aligned_cx = compute_qty_column_x(
            rows,
            img_w,
            qty_min_x_ratio=self.cfg.qty_min_x_ratio,
            default_x_ratio=self.cfg.qty_default_x_ratio,
            separator_x_end=separator_x_end,
            ref_box_h=ref_box_h,
        )

        # 這張小傳票有沒有印 POS 欄（有一列開頭是數字就算）。沒有的話，從 TO 開始的列不去框左邊找 POS
        has_pos_column = any(
            re.match(r"^\s*(?:消\s*|[\u3400-\u9fff](?=\d))?\d{3,5}", " ".join(b.text for b in r.boxes)) for r in rows
        )

        # 數量欄（logic/yoshinoya/stub_qty_reader.py）：整張轉正、全部列一起投票找出數量欄
        split = [split_row_columns(r, width, self.cfg.qty_min_x_ratio, self.cfg.qty_max_width_ratio)
                 for r in rows]
        qty_ctx = None
        self._last_qty_ctx = None
        self._item_rids = []                    # 真的解析出品項的列（單號找表頭時用）
        if (self.cfg.enable_qty_rescue or self.cfg.enable_ticket_no_rescue) and img is not None and img.size > 0 and self._ensure_readers(rec_pred):
            from logic.yoshinoya.stub_qty_reader import build_context
            qty_ctx = build_context(img, [b for r in rows for b in r.boxes],
                                    [(i, sp[0]) for i, sp in enumerate(split)])
            self._last_qty_ctx = qty_ctx            # 單號（_check_ticket_no）也用這套轉正座標
            if not self.cfg.enable_qty_rescue:
                qty_ctx = None

        for rid, r in enumerate(rows):
            body_boxes, qty_box = split[rid]
            body_text = " ".join(b.text.strip() for b in body_boxes if b.text.strip()).strip()
            if not body_text:
                continue

            if self._is_noise_row(body_text):
                continue

            body_text_orig = body_text.strip()
            body_boxes, body_text, cancelled, cancel_in_box = self._strip_cancel_mark(body_boxes, body_text)
            if not body_text:
                continue

            (
                raw_pos, raw_pos_conf, partial_pos, partial_pos_conf, has_to_mark, clean_name
            ) = self._extract_pos_and_body(body_boxes, body_text)
            if not clean_name and raw_pos is None and partial_pos is None:
                continue

            (
                pos_code, pos_source, pos_conf, pos_candidates,
                matched_name, name_source, score, sub_items, stickerless
            ) = self._resolve_pos_and_name(
                raw_pos=raw_pos,
                raw_pos_conf=raw_pos_conf,
                clean_name=clean_name or body_text,
                has_to_mark=has_to_mark,
                partial_pos=partial_pos,
                partial_pos_conf=partial_pos_conf,
            )

            if matched_name is None and pos_code is None:
                continue

            # POS 重讀裁決：對不上 / 補出來的 POS 才做（見 _check_pos）
            resolved, pos_uncertain, pos_note = self._check_pos(
                body_boxes, img, rec_pred, raw_pos, partial_pos, clean_name or body_text,
                (pos_code, pos_source, pos_conf, pos_candidates,
                 matched_name, name_source, score, sub_items, stickerless),
                has_pos_column,
                cancel_in_box=cancel_in_box,
            )
            (
                pos_code, pos_source, pos_conf, pos_candidates,
                matched_name, name_source, score, sub_items, stickerless
            ) = resolved
            if pos_note:
                if pos_uncertain:
                    logger.warning(f"[POS存疑] {pos_note}")
                else:
                    logger.info(f"[POS重讀] {pos_note}")
            if self._last_check_poly is not None:
                self._cur_pos_rescued.append(np.asarray(self._last_check_poly, dtype=np.float32).tolist())

            # 3. 讀取數量
            qty_uncertain, qty_note = False, ""
            if qty_ctx is not None:
                qr = self._qty_reader.read(qty_ctx, rid, body_boxes)
                qty, qty_src, qty_conf = qr.qty, qr.source, qr.conf
                qty_uncertain, qty_note = qr.uncertain, qr.note
                if qr.rect is not None and qr.rect not in self._cur_fallback_rects:
                    self._cur_fallback_rects.append(qr.rect)
                fallback = ""
                if qr.uncertain and qty is None:
                    # 存疑時退回舊的補救（最右墨跡 / 對齊欄）的讀數（2026-12-04 使用者決定：店員看不懂
                    # 「數量未確認」，不一定會 reset）。存疑標記保留：還有讀取次數時照樣先換一幀重讀，
                    # 最後一次才用這個值開單
                    qty, qty_src, qty_conf = self._read_qty(
                        r, body_boxes, qty_box, img, rec_pred,
                        aligned_cx=aligned_cx, img_w=img_w, img_h=img_h,
                        separator_x_end=separator_x_end,
                        is_flip=is_flip,
                        has_valid_item=bool(matched_name or pos_code),
                    )
                    fallback = f"，退回舊方法 {qty if qty is not None else '-'}（{qty_src}）"
                    qty_note += fallback
                if qr.note:
                    tag = "[數量存疑]" if qr.uncertain else "[數量重讀]"
                    msg = (f"{tag} 「{matched_name or clean_name}」{qr.note}"
                           + (fallback or (f" → {qty}" if qty is not None else "")))
                    (logger.warning if qr.uncertain else logger.info)(msg)
            else:
                qty, qty_src, qty_conf = self._read_qty(
                    r, body_boxes, qty_box, img, rec_pred,
                    aligned_cx=aligned_cx, img_w=img_w, img_h=img_h,
                    separator_x_end=separator_x_end,
                    is_flip=is_flip,
                    has_valid_item=bool(matched_name or pos_code),
                )

            self._item_rids.append(rid)
            out.items.append(
                StubItem(
                    pos_code=pos_code,
                    name=matched_name,
                    raw_name=clean_name or body_text,
                    quantity=qty,
                    score=score,
                    qty_source=qty_src,
                    qty_conf=qty_conf,
                    pos_source=pos_source,
                    pos_conf=pos_conf,
                    raw_pos=raw_pos or partial_pos,
                    pos_candidates=pos_candidates,
                    name_source=name_source,
                    sub_items=sub_items,
                    stickerless=stickerless,
                    pos_uncertain=pos_uncertain,
                    pos_note=pos_note,
                    qty_uncertain=qty_uncertain,
                    qty_note=qty_note,
                    cancelled=cancelled,
                )
            )
            if cancelled:
                logger.info(f"[小傳票] 取消列（POS 左邊有「消」，rec 讀成「{body_text_orig[:1]}」）：{matched_name or clean_name}"
                            f"({pos_code or '-'})×{qty if qty is not None else '?'}（扣不扣看 cancellations.AUTO_DEDUCT）")

        confirmed_total = 0
        has_confirmed = False
        for it in out.items:
            if it.quantity is not None:
                confirmed_total += it.quantity
                has_confirmed = True
        out.total_qty = confirmed_total if has_confirmed else None

    def _match_name_candidates(self, raw_name: str, top_k: int = 30) -> List[Tuple[str, float]]:
        """回傳 Top-K 菜名模糊比對候選 [(標準菜名, 用於門檻之分數 0~100)]。

        WRatio 在目標字串長度大於查詢詞 1.5 倍時會改用 partial_ratio*0.9（固定給 90.0），
        導致「差 1 個份量字」的 4 字短名（如 とん丼並=85.7）反而排在含括號長菜名（90.0）之後。
        因此此處保留 WRatio >= fuzzy_cutoff 過濾，但以 (0.4*WRatio + 0.6*ratio) 作為排序與
        候選品質度量（並將候選回傳值維持在合理的有效分數區間供後續聯合打分）。
        """
        if not raw_name or not self._folded_keys:
            return []
        query = self.folded.fold(normalize_text(raw_name, ignore_space=True))
        if not query:
            return []
        if query in self._folded_map:
            return [(self._folded_map[query], 100.0)]

        hits: List[Tuple[str, float]] = []
        if hasattr(process, "extract"):
            extracted = process.extract(
                query,
                self._folded_keys,
                scorer=fuzz.WRatio,
                score_cutoff=self.cfg.fuzzy_cutoff,
                limit=None,
            )
            ratio_fn = getattr(fuzz, "ratio", lambda a, b: 0.0)
            scored = []
            for key, w_score, _ in extracted or []:
                r_score = float(ratio_fn(query, key))
                blend = 0.4 * float(w_score) + 0.6 * r_score
                scored.append((key, float(w_score), r_score, blend))
            ranked = sorted(scored, key=lambda item: (-round(item[3], 4), -round(item[1], 4)))
            seen: set[str] = set()
            limit_k = max(1, int(top_k))
            for key, w_score, _, blend in ranked:
                canon_name = self._folded_map[key]
                if canon_name not in seen:
                    seen.add(canon_name)
                    # 以 max(w_score, blend) 會留 90.0；改為回傳實際代表整體親和度的 max(min(w_score, blend+5), ...) 讓同家族長詞不再壓死短詞
                    hits.append((canon_name, round(max(blend, self.cfg.fuzzy_cutoff), 2)))
                    if len(hits) >= limit_k:
                        break
        else:
            hit = process.extractOne(
                query,
                self._folded_keys,
                scorer=fuzz.WRatio,
                score_cutoff=self.cfg.fuzzy_cutoff,
            )
            if hit:
                key, score, _ = hit
                hits.append((self._folded_map[key], float(score)))
        return hits

    def _match_name(self, raw_name: str) -> Tuple[Optional[str], float]:
        if not raw_name or not self._folded_keys:
            return None, 0.0
        query = self.folded.fold(normalize_text(raw_name, ignore_space=True))
        if not query:
            return None, 0.0
        if query in self._folded_map:
            return self._folded_map[query], 100.0
        hit = process.extractOne(
            query,
            self._folded_keys,
            scorer=fuzz.WRatio,
            score_cutoff=self.cfg.fuzzy_cutoff,
        )
        if not hit:
            return None, 0.0
        key, score, _ = hit
        return self._folded_map[key], float(score)

    def _read_qty(
        self,
        row: StubRow,
        body_boxes: List[Box],
        qty_box: Optional[Box],
        img: Optional[np.ndarray],
        rec_pred,
        aligned_cx: float = 0.0,
        img_w: int = 0,
        img_h: int = 0,
        separator_x_end: Optional[float] = None,
        is_flip: bool = False,
        has_valid_item: bool = False,
    ) -> Tuple[Optional[int], str, float]:
        # Step 1. 直接從 det 數量框的 rec 文字解析
        if qty_box is not None:
            q = self._clean_qty_str(qty_box.text)
            if q is not None:
                return q, "det", float(qty_box.conf)

        # Step 2. 先由 CV 墨跡偵測或水平線右尾端垂直對齊決定唯一的 target_cx，再呼叫 1 次 predict_quantity
        ref_boxes = body_boxes if body_boxes else row.boxes
        by0 = min(b.y0 for b in ref_boxes) if ref_boxes else row.y0
        by1 = max(b.y1 for b in ref_boxes) if ref_boxes else row.y1
        body_cy = (by0 + by1) / 2.0
        body_h = max(16.0, float(by1 - by0))
        size_w = max(body_h * 1.2, 26.0)

        target_cx: Optional[float] = None
        src_tag = "aligned_col"
        fallback_rect: Optional[Tuple[int, int, int, int]] = None

        if qty_box is not None:
            target_cx = float(qty_box.cx)
            src_tag = "rec_box"
            fallback_rect = (int(qty_box.x0), int(qty_box.y0), int(qty_box.x1), int(qty_box.y1))
        else:
            # 2a. 在該列右側水平帶執行 CV 墨跡團塊偵測（右界不超過第一條水平線尾端 separator_x_end + 8）
            if img is not None and img.size > 0:
                h_img, w_img = img.shape[:2]
                pad_y = max(2, int(row.h * 0.15))
                ry0 = max(0, int(round(by0)) - pad_y)
                ry1 = min(h_img, int(round(by1)) + pad_y)
                band = img[ry0:ry1, 0:w_img]
                max_x_bound = int(round(separator_x_end)) + 8 if separator_x_end else None
                ink = find_rightmost_ink(
                    band,
                    min_x_ratio=max(0.65, self.cfg.qty_min_x_ratio),
                    max_x=max_x_bound,
                )
                if ink is not None:
                    ix0, iy0, ix1, iy1 = ink
                    target_cx = (ix0 + ix1) / 2.0
                    src_tag = "cv_ink"

            # 2b. 若 CV 未檢出墨跡，採用以第一條水平線右尾端為基準算出的垂直對齊線 aligned_cx
            if target_cx is None and aligned_cx > 0:
                target_cx = float(aligned_cx)
                src_tag = "aligned_col"

            if target_cx is not None and img_w > 0 and img_h > 0:
                fallback_rect = build_aligned_qty_rect(by0, by1, target_cx, img_w, img_h)
                if fallback_rect is not None and fallback_rect not in self._cur_fallback_rects:
                    self._cur_fallback_rects.append(fallback_rect)

        if (
            target_cx is not None
            and rec_pred is not None
            and img is not None
            and img.size > 0
        ):
            text, pred_score = self._predict_qty_timed(
                rec_pred,
                img,
                cx=target_cx - QTY_REC_X_OFFSET,
                cy=body_cy,
                h=body_h,
                w=size_w,
                is_flip=is_flip,
            )
            q = self._clean_qty_str(text)
            if q is not None:
                if (
                    qty_box is not None
                    and fallback_rect is not None
                    and fallback_rect not in self._cur_fallback_rects
                ):
                    self._cur_fallback_rects.append(fallback_rect)
                return q, src_tag, float(pred_score or 0.0)

        # Step 3. 讀不到有效數量時一律回傳 missing，絕不填 default_1
        return None, "missing", 0.0
