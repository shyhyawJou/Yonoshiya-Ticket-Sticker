"""
stub_ticket_no.py
=================
小傳票單號（右上角「伝票No」那一格）：det 漏框時用 CV 找回來，det 讀到時拿來交叉確認。

版面（轉正後）：表頭右邊上下兩行，上面是テーブルNo（桌號），下面是伝票No（單號）；再往下是
TO / TBL / DT / UberEats 這行置中的標題與橫線，然後才是品項。所以單號 = **表頭右側、最靠近品項區的那一行
數字的最右邊那一組**。桌號在它上面，標題在中間，不會被抓到。

2026-12-04 回歸（338 張對得到實體單的 crop）：舊做法對 262、錯 22、沒讀到 54。det 常整個沒框到單號
（999 那張幾乎每幀），退而求其次的「最下面一列靠右的數字」會抓到時間的分鐘（15:10 拆開後的 10）
或疊在後面那張紙的數字。

這裡沿用數量那邊的轉正座標（stub_qty_reader.QtyContext），用同一個 rec 只解 0~9：
兩種拉寬倍率各讀一次，讀數一致、每個字的機率夠高才算數（單號沒有合法清單可以比）。

加點單的單號帶副號「666-01」（2026-12-10）：連字號太扁、過不了字塊篩選，666 跟 01 會分成兩組，
以前只讀最右邊那組，讀成 01。現在最右邊那組左邊緊鄰另一組、中間是一條橫線時，兩組分開讀，
回傳「主號-副號」；副號讀不出來就只回傳主號（stub_parser 跟 det 比對時主號一致也算數）。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class TicketNoRead:
    number: str
    conf: float
    poly: List[List[float]]        # 讀的範圍（原本 crop 座標的四邊形，疊圖洋紅）
    note: str


def _components(gray: np.ndarray, th: float):
    if gray.size == 0 or float(gray.std()) < 6.0:
        return []
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    num, _, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    out = []
    for i in range(1, num):
        x, y, w, h, a = (int(v) for v in stats[i])
        if not (0.5 * th <= h <= 2.6 * th) or w > 1.8 * th or a < 6:
            continue
        if y <= 0 or y + h >= bw.shape[0]:           # 貼著上下緣：被切到的字、紙邊
            continue
        out.append([x, x + w, y, y + h])
    return out


def _lines(comps) -> List[List[List[int]]]:
    """依高度把字塊排成行（垂直重疊一半以上算同一行）。"""
    lines: List[List[List[int]]] = []
    for c in sorted(comps, key=lambda c: 0.5 * (c[2] + c[3])):
        for ln in lines:
            ly0, ly1 = min(x[2] for x in ln), max(x[3] for x in ln)
            ov = min(ly1, c[3]) - max(ly0, c[2])
            if ov > 0.5 * min(ly1 - ly0, c[3] - c[2]):
                ln.append(c)
                break
        else:
            lines.append([c])
    return lines


def _words(line, gap: float) -> List[List[float]]:
    ws: List[List[float]] = []
    for c in sorted(line):
        if ws and c[0] - ws[-1][1] <= gap:
            w = ws[-1]
            w[1] = max(w[1], c[1]); w[2] = min(w[2], c[2]); w[3] = max(w[3], c[3]); w[4] += 1
            w[5] = max(w[5], c[1] - c[0])
        else:
            ws.append([c[0], c[1], c[2], c[3], 1, c[1] - c[0]])
    return ws


def _split_by_dash(bw: np.ndarray, ln, lh: float, right) -> Optional[Tuple[Tuple[int, int], Tuple[int, int]]]:
    """這一行最右邊那組字（right）左邊是不是「主號-副號」的連字號。是的話回傳 (主號 x0, x1), (副號 x0, x1)
    （bw / region 座標，含頭含尾），否則 None。

    不靠字塊：表頭數字約 15 px 高，_components 的高度下限是 0.5 × 品項列字高（~14 px），細的 1、
    糊掉的 6 常被篩掉（2026-12-10：666-01 的「1」不見，副號只切到 0 讀成 03；另一幀第三個 6 不見，
    主號跟 01 中間空太大）。改看這一行每一欄的墨跡：
      高 = 墨跡上下跨過行高一半以上（數字）、橫 = 只有中段一小條（連字號）、
      雜 = 行的上下外側也有墨跡（紙邊、上一行的字、陰影），空 = 沒墨跡。
    連字號 = 兩邊都是空欄的一段「橫」，寬 0.25～1.2 字高，在最右邊那組字左邊 2.5 字高以內。
    主號從連字號往左、副號往右，各自遇到夠寬的空白（或「雜」欄）就停。"""
    y0, y1 = int(min(c[2] for c in ln)), int(max(c[3] for c in ln))
    h = y1 - y0
    if h <= 2:
        return None
    pad = max(2, int(round(0.3 * h)))
    core = bw[y0:y1] > 0
    outer = np.zeros(core.shape[1], bool)
    if y0 - pad >= 0:
        outer |= (bw[y0 - pad:y0] > 0).any(0)
    outer |= (bw[y1:y1 + pad] > 0).any(0)
    BLANK, TALL, DASH, OTHER = 0, 1, 2, 3
    cls = np.full(core.shape[1], BLANK, np.int8)
    for c in range(core.shape[1]):
        r = np.where(core[:, c])[0]
        if r.size == 0:
            continue
        if outer[c]:
            cls[c] = OTHER
        elif r[-1] - r[0] + 1 >= 0.5 * h:
            cls[c] = TALL
        elif r[0] >= 0.25 * h and r[-1] + 1 <= 0.8 * h and r[-1] - r[0] + 1 <= 0.35 * h:
            cls[c] = DASH
        else:
            cls[c] = TALL                           # 數字的橫筆（0 的上下緣、6 的腰）算數字的一部分
    lo, hi = max(1, int(right[0] - 2.5 * lh)), min(len(cls) - 1, int(right[1]))
    runs, c = [], lo
    while c < hi:
        if cls[c] == DASH:
            e = c
            while e + 1 < len(cls) and cls[e + 1] == DASH:
                e += 1
            if cls[c - 1] == BLANK and e + 1 < len(cls) and cls[e + 1] == BLANK and 0.25 * lh <= e - c + 1 <= 1.2 * lh:
                runs.append((c, e))
            c = e + 1
        else:
            c += 1
    if not runs:
        return None
    d0, d1 = runs[-1]
    stop = max(3, int(round(0.4 * lh)))

    def extend(start: int, step: int) -> Optional[Tuple[int, int]]:
        first = last = None
        blank = 0
        c = start
        while 0 <= c < len(cls):
            k = cls[c]
            # 「橫」欄在這裡算墨跡：0、6 這種圓字的左右緣也只有中段一小條。真正的連字號上面已經
            # 要求兩邊是空欄，這裡遇到空白（或「雜」欄）才停
            if k == OTHER:
                break
            if k == BLANK:
                blank += 1
                if first is not None and blank >= stop:
                    break
                if first is None and blank >= stop:
                    return None                      # 連字號旁邊隔太遠才有字：不是「666-01」
            else:
                blank = 0
                if first is None:
                    first = c
                last = c
            c += step
        if first is None:
            return None
        return (min(first, last), max(first, last))

    main = extend(d0 - 1, -1)
    suffix = extend(d1 + 1, 1)
    if main is None or suffix is None:
        return None
    mw, sw = main[1] - main[0] + 1, suffix[1] - suffix[0] + 1
    if not (0.4 * lh <= mw <= 5.0 * lh and 0.3 * lh <= sw <= 2.8 * lh):
        return None
    if suffix[1] < right[0]:                         # 副號要包含最右邊那組字，不然連字號在別的地方
        return None
    return main, suffix


def _read_digits(pos_reader, img: np.ndarray, min_conf: float, max_len: int) -> Tuple[Optional[Tuple[str, float]], str]:
    """兩種拉寬各讀一次，一致、長度對、信心夠才回傳 (數字, 信心)；第二個值是寫 log 用的讀數"""
    if img.size == 0:
        return None, "-"
    r1, c1 = _read(pos_reader, img, 1.0)
    r2, c2 = _read(pos_reader, img, 1.4)
    text = f"{r1 or '-'}（{c1:.2f}）/ 拉寬 {r2 or '-'}（{c2:.2f}）"
    if r1 and r1 == r2 and 1 <= len(r1) <= max_len and min(c1, c2) >= min_conf:
        return (r1, round(min(c1, c2), 2)), text
    return None, text


def _read(pos_reader, img: np.ndarray, stretch: float) -> Tuple[str, float]:
    lp, greedy = pos_reader.digit_lp(img, stretch)
    best = lp.argmax(axis=1)
    probs = [float(np.exp(lp[t, k])) for t, k in enumerate(best) if k != 0]
    return greedy, (float(np.mean(probs)) if probs else 0.0)


def read_ticket_no(ctx, pos_reader, item_rids=None, separator_y: Optional[float] = None,
                   min_conf: float = 0.85) -> Tuple[Optional[TicketNoRead], str]:
    """回傳 (讀到的單號或 None, 說明)。ctx：stub_qty_reader.QtyContext。
    表頭的下界：separator_y（表頭與品項之間的橫線，轉正後的 y）優先；沒有橫線才用 item_rids
    （真的解析出品項的列）的最上緣。只用品項列時，第一列沒被當成品項（POS 被切成 10）就會把那一列
    右邊的數量 1 當成單號。"""
    spans = [ctx.span_by_rid[r] for r in (item_rids or []) if r in ctx.span_by_rid] if ctx is not None else []
    if ctx is not None and not spans:
        spans = ctx.row_spans
    if ctx is None or not spans:
        return None, "沒有品項列，找不到表頭"
    H, W = ctx.gray_d.shape
    th = ctx.th
    top = min(y0 for y0, _ in spans) - 0.3 * th
    if separator_y is not None and 1.5 * th < separator_y < top + 3 * th:
        top = separator_y - 0.2 * th
    x_from = int(0.5 * W)
    if top < 1.5 * th:
        return None, "品項列上面沒有表頭"
    region = ctx.gray_d[0:int(top), x_from:W]
    comps = _components(region, th)
    if not comps:
        return None, "表頭右側找不到字"
    _, bw = cv2.threshold(region, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)   # 跟 _components 同一張
    cand = []
    for ln in _lines(comps):
        lh = float(np.median([c[3] - c[2] for c in ln]))
        ws = _words(ln, 0.45 * lh)
        right = max(ws, key=lambda w: w[1])
        # 靠右（置中的標題 TO / TBL 不算）、單一字塊不比字高寬太多（表頭數字是粗體寬字，9 約 1.1 倍字高；
        # 伝票NO 這種漢字黏在一起會更寬）、1~5 個字塊
        if x_from + right[1] < 0.72 * W or right[5] > 1.4 * lh or not (1 <= right[4] <= 5):
            continue
        # 副號：最右邊那組（01）左邊緊鄰主號（666）、中間是連字號
        cand.append((0.5 * (right[2] + right[3]), right, lh, _split_by_dash(bw, ln, lh, right)))
    if not cand:
        return None, "表頭右側沒有像單號的數字"
    if len(cand) < 2:
        # 只看到一行時分不出是テーブルNo（桌號，上面那行）還是伝票No（單號）：
        # 回歸裡只看到一行的幾乎都是桌號（651、701、TB1 的 1），不能拿來補單號，也不能拿來推翻 det
        return None, "表頭右側只找到一行數字，分不出桌號還是單號"
    cy, w, lh, main = max(cand, key=lambda c: c[0])   # 最靠近品項區的那一行（伝票No；テーブルNo 在它上面）
    m = 0.4 * lh

    def box(word, x_lo=None, x_hi=None):
        bx0 = x_from + word[0] - m if x_lo is None else x_lo
        bx1 = x_from + word[1] + m if x_hi is None else x_hi
        return (int(max(0, bx0)), int(max(0, word[2] - 0.25 * lh)),
                int(min(W, bx1)), int(min(H, word[3] + 0.25 * lh)))

    if main is not None:
        # 兩組分開切：外側留邊，靠連字號那側只留 1 px（純數字解碼會把連字號讀成 1）
        (m0, m1), (s0, s1) = main
        bm = box(w, x_lo=x_from + m0 - m, x_hi=x_from + m1 + 2)
        bs = box(w, x_lo=x_from + s0 - 1, x_hi=x_from + s1 + m)
        got_m, txt_m = _read_digits(pos_reader, ctx.img_d[bm[1]:bm[3], bm[0]:bm[2]], min_conf, 4)
        got_s, txt_s = _read_digits(pos_reader, ctx.img_d[bs[1]:bs[3], bs[0]:bs[2]], min_conf, 2)
        x0, y0, x1, y1 = bm[0], min(bm[1], bs[1]), bs[2], max(bm[3], bs[3])
        p = np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]).reshape(-1, 1, 2)
        poly = cv2.transform(p, ctx.Minv).reshape(-1, 2).tolist()
        note = f"表頭右側最下面一行（{len(cand)} 行候選）主號 {txt_m}，副號 {txt_s}"
        if got_m is None:
            return None, note + "：主號兩次讀數不一致或信心不夠"
        number = got_m[0].lstrip("0") or got_m[0]
        conf = got_m[1]
        if got_s is not None:
            number, conf = f"{number}-{got_s[0]}", min(conf, got_s[1])
        else:
            note += "（副號讀不出來，只回傳主號）"
        return TicketNoRead(number, conf, poly, note), note

    x0, y0, x1, y1 = box(w)
    crop = ctx.img_d[y0:y1, x0:x1]
    if crop.size == 0:
        return None, "單號切圖是空的"
    got, txt = _read_digits(pos_reader, crop, min_conf, 4)
    p = np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]).reshape(-1, 1, 2)
    poly = cv2.transform(p, ctx.Minv).reshape(-1, 2).tolist()
    note = f"表頭右側最下面一行（{len(cand)} 行候選）讀 {txt}"
    if got is not None:
        return TicketNoRead(got[0].lstrip("0") or got[0], got[1], poly, note), note
    return None, note + "：兩次讀數不一致或信心不夠"
