"""
stub_qty_reader.py
==================
小傳票每道菜的數量：det 漏框時，靠「數量欄」把它找回來。

為什麼要重寫（2026-12-04 回歸，POS 讀對的 1659 列：對 1586、錯 21、沒讀到 52）：
約 3 成的列 det 沒框到數量，舊的補救（stub_cv_det.find_rightmost_ink / compute_qty_column_x）
在該列的「水平帶」裡挑**最右邊**的墨跡：
- 小傳票是斜的，水平帶在右邊會偏離那一列；
- 最右邊常是別張紙、紙邊、陰影或手指（讀出 45、91）；
- 右界用表頭橫線的尾端，數量欄在它更右邊時整欄被排除，框落在品名尾巴上（1 讀成 6、7）；
- det 把數量併進品名框（`※変更ご飯増量(無料 1`）時也找不到。

做法（使用者保證：有 POS 就一定有數量，而且同一張單的數量都對齊在同一欄）：
1. 用 det 長框的角度算整張的傾斜，把整張小傳票轉正（只是座標與一張小圖，不影響主流程的圖）。
2. 每一列在右半邊找「像數字」的墨跡塊（Otsu 只在那一列的小範圍內算，紙偏灰偏暗也照樣分得出字），
   全部列一起投票：真的數量每列都在同一個 x，金額雜訊、別張紙、陰影不會每列都對齊。
   det 有框到的數量框是最可靠的票（權重 3）。得票最多的 x 就是數量欄。
3. 每一列只在數量欄附近找墨跡，切出來送 rec（只看 0~9），對 1 ~ 上限的每個值算 CTC 機率，
   第一名要贏第二名 margin 以上才採用，不夠就「數量存疑」（跟 POS 存疑一樣換一幀重讀）。
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from logic.yoshinoya.stub_pos_reader import ctc_log_probs

_QTY_TEXT_RE = re.compile(r"^\s*([1-9]\d?)\s*$")
# POS（至少 3 碼）或 TO 開頭；10:43、拆開的分鐘 10 不算。取消列在 POS 左邊多一個「消」（rec 常讀成別的漢字）
_ITEM_ROW_RE = re.compile(r"^\s*(?:消\s*|[\u3400-\u9fff](?=[0-9OoIlDB]))?(?:[0-9OoIlDB]{3,5}(?![:：.0-9])|T[O0D])")


@dataclass
class QtyToken:
    x0: float
    x1: float
    y0: float
    y1: float

    @property
    def cx(self) -> float:
        return 0.5 * (self.x0 + self.x1)


@dataclass
class QtyRead:
    qty: Optional[int]
    source: str                    # "det" | "cv_col" | "missing"
    conf: float
    uncertain: bool
    note: str
    rect: Optional[Tuple[int, int, int, int]] = None   # 切去重讀的範圍（原本 crop 座標的外接矩形，疊圖橘框）


@dataclass
class QtyContext:
    """一張小傳票的轉正座標與數量欄。"""
    img_d: np.ndarray              # 轉正後的小傳票（BGR）
    gray_d: np.ndarray
    M: np.ndarray                  # 原 crop → 轉正（2x3）
    Minv: np.ndarray
    theta: float                   # 傾斜角（度）
    th: float                      # 字高（px，轉正後）
    col_x: Optional[float] = None  # 數量欄 x（轉正後），None = 投票不出來
    col_votes: str = ""
    det_qty: List[Tuple[float, float, float, int, float]] = field(default_factory=list)  # (cx, y0, y1, qty, conf)
    tokens: Dict[int, List[QtyToken]] = field(default_factory=dict)                     # 每列的數字狀墨跡
    row_spans: List[Tuple[float, float]] = field(default_factory=list)                  # 像品項的列的上下範圍（轉正後）
    span_by_rid: Dict[int, Tuple[float, float]] = field(default_factory=dict)

    def to_d(self, pts) -> np.ndarray:
        p = np.asarray(pts, dtype=np.float32).reshape(-1, 1, 2)
        return cv2.transform(p, self.M).reshape(-1, 2)

    def rect_back(self, x0, y0, x1, y1) -> Tuple[int, int, int, int]:
        p = np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]).reshape(-1, 1, 2)
        q = cv2.transform(p, self.Minv).reshape(-1, 2)
        return (int(q[:, 0].min()), int(q[:, 1].min()), int(math.ceil(q[:, 0].max())), int(math.ceil(q[:, 1].max())))


def _skew_deg(boxes) -> float:
    """det 長框（寬 > 2.5 倍高）上緣的角度中位數。"""
    angs = [b.angle_deg for b in boxes if b.w > 2.5 * max(b.h, 1.0) and abs(b.angle_deg) < 15]
    return float(np.median(angs)) if angs else 0.0


def _row_tokens(gray: np.ndarray, y0: float, y1: float, x_from: float, th: float,
                x_to: Optional[float] = None, close: bool = False) -> List[QtyToken]:
    """轉正後某一列的帶狀區域 [x_from, x_to) 裡，像 1~2 位數字的墨跡塊。

    門檻（Otsu）只在這個範圍內算。close=True：先把垂直方向斷開的筆畫接起來（字很淡、被切成上下兩段時）。"""
    H, W = gray.shape
    pad = 0.2 * th
    ry0, ry1 = max(0, int(y0 - pad)), min(H, int(math.ceil(y1 + pad)))
    rx0 = max(0, int(x_from))
    rx1 = W if x_to is None else min(W, int(math.ceil(x_to)))
    if ry1 - ry0 < 6 or rx1 - rx0 < 6:
        return []
    band = gray[ry0:ry1, rx0:rx1]
    if float(band.std()) < 6.0:                      # 整片都是同一個亮度：沒有字
        return []
    _, bw = cv2.threshold(band, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    if close:
        bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(3, int(0.25 * th)))))
    num, _, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    parts = []
    for i in range(1, num):
        x, y, w, h, a = (int(v) for v in stats[i])
        # 大小先放寬（淡的 1 會斷成上下兩小段），合併之後再檢查
        if h > 1.35 * th or w > 1.1 * th or a < 4:
            continue
        if y <= 0 and y + h >= bw.shape[0]:          # 上下都貼邊：直線 / 紙邊，不是字
            continue
        parts.append([x, x + w, y, y + h, a])
    parts.sort()
    toks: List[List[float]] = []
    narrow = 0.75 * th
    for p in parts:
        # 只有窄字（像數字）跟窄字才併：兩位數、斷掉的筆畫（同一欄上下兩段，x 重疊）。
        # 漢字約一個字寬，不跟數字併：141337 的數量 1 離品名最後一個字「料」很近，併進去就變成一長串被丟掉
        is_narrow = p[1] - p[0] <= narrow
        if toks and toks[-1][5] and is_narrow and p[0] - toks[-1][1] <= 0.35 * th:
            t = toks[-1]
            t[1] = max(t[1], p[1]); t[2] = min(t[2], p[2]); t[3] = max(t[3], p[3]); t[4] += p[4]
        else:
            toks.append(p[:5] + [is_narrow])
    out = []
    for x0, x1, yy0, yy1, area, _ in toks:
        if not (0.45 * th <= yy1 - yy0 <= 1.35 * th) or area < max(6, 0.04 * th * th):
            continue
        if x1 - x0 > 1.7 * th:                       # 比兩位數還寬：是字串，不是數量
            continue
        if rx0 + x1 >= W - 1:                        # 貼著右緣：紙邊 / 被切掉的別張紙
            continue
        out.append(QtyToken(rx0 + x0, rx0 + x1, ry0 + yy0, ry0 + yy1))
    return out


def build_context(img: np.ndarray, all_boxes, item_rows: Sequence[Tuple[int, Sequence]]) -> Optional[QtyContext]:
    """img：轉正後的小傳票 crop；all_boxes：品項區所有 det 框（stub_layout.Box）；
    item_rows：[(列編號, 該列品名 / POS 框)]。"""
    if img is None or img.size == 0 or not all_boxes:
        return None
    theta = _skew_deg(all_boxes)
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), theta, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * sin + w * cos + 0.5), int(h * cos + w * sin + 0.5)
    M[0, 2] += nw / 2.0 - w / 2.0
    M[1, 2] += nh / 2.0 - h / 2.0
    img_d = cv2.warpAffine(img, M, (nw, nh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    gray_d = cv2.cvtColor(img_d, cv2.COLOR_BGR2GRAY) if img_d.ndim == 3 else img_d
    ctx = QtyContext(img_d=img_d, gray_d=gray_d, M=M, Minv=cv2.invertAffineTransform(M), theta=theta, th=0.0)

    hs = []
    for b in all_boxes:
        q = ctx.to_d(b.poly)
        hs.append(float(q[:, 1].max() - q[:, 1].min()))
    # 框高含上下留白，字高約框高的 0.8
    ctx.th = max(8.0, 0.8 * float(np.median(hs)))

    # det 框到的數量（只有 1~2 位數、窄、在右半邊）
    for b in all_boxes:
        m = _QTY_TEXT_RE.match(str(b.text or "").translate(str.maketrans("０１２３４５６７８９", "0123456789")))
        if not m:
            continue
        q = ctx.to_d(b.poly)
        x0, x1, y0, y1 = q[:, 0].min(), q[:, 0].max(), q[:, 1].min(), q[:, 1].max()
        if x1 - x0 > 2.2 * ctx.th or 0.5 * (x0 + x1) < 0.5 * nw:
            continue
        ctx.det_qty.append((0.5 * (x0 + x1), y0, y1, int(m.group(1)), float(b.conf)))

    # 只有像品項的列（開頭是 POS 數字或 TO）參與：表頭的時間 / 單號、疊在後面別張紙的表頭不算
    item_rows = [(rid, boxes) for rid, boxes in item_rows
                 if boxes and _ITEM_ROW_RE.match(" ".join(str(b.text or "") for b in boxes))]
    row_spans = []
    for rid, boxes in item_rows:
        q = np.concatenate([ctx.to_d(b.poly) for b in boxes])
        row_spans.append((float(q[:, 1].min()), float(q[:, 1].max())))
        ctx.span_by_rid[rid] = row_spans[-1]
    ctx.row_spans = row_spans
    ctx.det_qty = [d for d in ctx.det_qty
                   if any(y0 - 0.3 * ctx.th <= 0.5 * (d[1] + d[2]) <= y1 + 0.3 * ctx.th for y0, y1 in row_spans)]

    # 每列的數字狀墨跡，再加上 det 數量框，一起投票找數量欄。
    # 落在品名 / POS 的 det 框裡的墨跡不算（是品名的字塊，例：ドレ、ット）；
    # 例外：框的文字以數字結尾、墨跡在框的最尾端 = det 把數量併進品名框（※変更ご飯増量(無料 1）
    votes: List[Tuple[float, float, str]] = [(cx, 3.0, f"det{q}") for cx, _, _, q, _ in ctx.det_qty]
    n_rows = 0
    for rid, boxes in item_rows:
        if not boxes:
            continue
        n_rows += 1
        dq = [ctx.to_d(b.poly) for b in boxes]
        q = np.concatenate(dq)
        ry0, ry1 = float(q[:, 1].min()), float(q[:, 1].max())
        spans = []
        for b, p in zip(boxes, dq):
            tail_digit = bool(re.search(r"\d\s*$", str(b.text or "")))
            spans.append((float(p[:, 0].min()), float(p[:, 0].max()), tail_digit))
        toks = []
        for t in _row_tokens(gray_d, ry0, ry1, 0.5 * nw, ctx.th):
            # 一半以上落在框裡才算「框裡的字」：框的左右常留白，只碰到邊不算（141337：框的留白碰到旁邊的數量 1）
            inside = [sp for sp in spans if min(t.x1, sp[1]) - max(t.x0, sp[0]) > 0.5 * (t.x1 - t.x0)]
            if inside and not all(sp[2] and t.x1 >= sp[1] - 0.6 * ctx.th for sp in inside):
                continue
            toks.append(t)
        ctx.tokens[rid] = toks
        for t in toks:
            votes.append((t.cx, 1.0, "ink"))
    if votes:
        tol = 0.8 * ctx.th
        best = None
        for x, _, _ in votes:
            near = [(vx, wt) for vx, wt, _ in votes if abs(vx - x) <= tol]
            sup = sum(wt for _, wt in near)
            key = (sup, x)                            # 同分取右邊的（金額雜訊在數量左邊）
            if best is None or key > best[0]:
                best = (key, near)
        (sup, _), near = best
        # 至少要 4 成的列支持（det 數量框一票算 3）才成立；列很少時至少 2
        if sup >= max(2.0, 0.4 * n_rows):
            ctx.col_x = float(sum(vx * wt for vx, wt in near) / sum(wt for _, wt in near))
            ctx.col_votes = f"{sup:.0f} 票"
    return ctx


class StubQtyReader:
    def __init__(self, pos_reader, max_qty: int = 20, margin: float = 3.0, stretch: float = 1.5):
        self.pos_reader = pos_reader                 # StubPosReader（同一個 rec 模型與 0~9 機率）
        self.max_qty = max(1, int(max_qty))
        self.margin = float(margin)
        self.stretch = float(stretch)
        self.cands = [str(i) for i in range(1, self.max_qty + 1)]

    def read(self, ctx: QtyContext, rid: int, body_boxes) -> QtyRead:
        if not body_boxes:
            return QtyRead(None, "missing", 0.0, True, "這一列沒有品名框")
        q = np.concatenate([ctx.to_d(b.poly) for b in body_boxes])
        ry0, ry1 = float(q[:, 1].min()), float(q[:, 1].max())
        rcy = 0.5 * (ry0 + ry1)
        tol = 0.8 * ctx.th

        # 1. det 有框到這一列的數量（高度在這一列裡，位置在數量欄上 / 沒有數量欄時在右半邊）
        det = [d for d in ctx.det_qty
               if d[1] - 0.3 * ctx.th <= rcy <= d[2] + 0.3 * ctx.th
               and (ctx.col_x is None or abs(d[0] - ctx.col_x) <= tol)]
        det_q = None
        if det:
            d = min(det, key=lambda d: abs(0.5 * (d[1] + d[2]) - rcy))
            if 1 <= d[3] <= 9:
                return QtyRead(d[3], "det", d[4], False, "")
            if d[3] <= self.max_qty:
                det_q = d[3]          # 兩位數幾乎不會出現（細長的 1 常被讀成 11）：用數量欄重讀再確認

        if ctx.col_x is None:
            if det_q is not None:
                return QtyRead(det_q, "det", 0.0, True, f"det 讀到 {det_q}（兩位數），數量欄投票不出來無法確認")
            return QtyRead(None, "missing", 0.0, True, "數量欄投票不出來（各列右邊沒有對齊的數字）")
        toks = [t for t in ctx.tokens.get(rid, []) if abs(t.cx - ctx.col_x) <= tol]
        if not toks:
            # 只在數量欄附近的小窗格重新二值化：門檻不被旁邊深色的品名拉高（淡的 1 才不會斷掉不見），
            # 再把垂直斷開的筆畫接起來
            win = _row_tokens(ctx.gray_d, ry0, ry1, ctx.col_x - 1.2 * ctx.th, ctx.th,
                              x_to=ctx.col_x + 1.2 * ctx.th, close=True)
            toks = [t for t in win if abs(t.cx - ctx.col_x) <= tol]
            if toks:
                ctx.tokens.setdefault(rid, []).extend(toks)
        if not toks:
            if det_q is not None:
                return QtyRead(det_q, "det", 0.0, True, f"det 讀到 {det_q}（兩位數），數量欄上找不到數字無法確認")
            return QtyRead(None, "missing", 0.0, True,
                           f"數量欄 x={ctx.col_x:.0f}（{ctx.col_votes}）這一列找不到數字")
        t = min(toks, key=lambda t: abs(t.cx - ctx.col_x))

        # 2. 切出來重讀：上下用這一列的高度，左右留真實紙面（不碰到旁邊的墨跡）
        H, W = ctx.gray_d.shape
        m = 0.45 * ctx.th
        others = [o for o in ctx.tokens.get(rid, []) if o is not t]
        left = max([o.x1 for o in others if o.x1 <= t.x0] + [t.x0 - m])
        right = min([o.x0 for o in others if o.x0 >= t.x1] + [t.x1 + m])
        x0, x1 = int(max(0, max(left, t.x0 - m))), int(min(W, min(right, t.x1 + m)))
        y0 = int(max(0, min(ry0, t.y0) - 0.15 * ctx.th))
        y1 = int(min(H, max(ry1, t.y1) + 0.15 * ctx.th))
        crop = ctx.img_d[y0:y1, x0:x1]
        rect = ctx.rect_back(x0, y0, x1, y1)
        if crop.size == 0:
            return QtyRead(None, "missing", 0.0, True, "數量切圖是空的", rect)
        lp, greedy = self.pos_reader.digit_lp(crop, self.stretch)
        sc = ctc_log_probs(lp, self.cands)
        order = np.argsort(-sc)
        best, second = self.cands[int(order[0])], self.cands[int(order[1])]
        margin = float(sc[order[0]] - sc[order[1]])
        note = (f"{'det 讀到 ' + str(det_q) + '（兩位數）、' if det_q is not None else ''}"
                f"數量欄 x={ctx.col_x:.0f}（{ctx.col_votes}）、重讀 {greedy or '-'}｜{best} 比 {second} 高 {margin:.1f}")
        if margin < self.margin:
            if det_q is not None:
                return QtyRead(det_q, "det", 0.0, True, note, rect)
            return QtyRead(None, "missing", 0.0, True, note, rect)
        return QtyRead(int(best), "cv_col", round(min(1.0, margin / 10.0), 2), False, note, rect)
