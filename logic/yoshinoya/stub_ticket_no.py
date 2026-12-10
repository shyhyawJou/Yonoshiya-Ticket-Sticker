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
    cand = []
    for ln in _lines(comps):
        lh = float(np.median([c[3] - c[2] for c in ln]))
        ws = _words(ln, 0.45 * lh)
        right = max(ws, key=lambda w: w[1])
        # 靠右（置中的標題 TO / TBL 不算）、單一字塊不比字高寬太多（表頭數字是粗體寬字，9 約 1.1 倍字高；
        # 伝票NO 這種漢字黏在一起會更寬）、1~5 個字塊
        if x_from + right[1] < 0.72 * W or right[5] > 1.4 * lh or not (1 <= right[4] <= 5):
            continue
        cand.append((0.5 * (right[2] + right[3]), right, lh))
    if not cand:
        return None, "表頭右側沒有像單號的數字"
    if len(cand) < 2:
        # 只看到一行時分不出是テーブルNo（桌號，上面那行）還是伝票No（單號）：
        # 回歸裡只看到一行的幾乎都是桌號（651、701、TB1 的 1），不能拿來補單號，也不能拿來推翻 det
        return None, "表頭右側只找到一行數字，分不出桌號還是單號"
    cy, w, lh = max(cand, key=lambda c: c[0])         # 最靠近品項區的那一行（伝票No；テーブルNo 在它上面）
    m = 0.4 * lh
    x0 = int(max(0, x_from + w[0] - m)); x1 = int(min(W, x_from + w[1] + m))
    y0 = int(max(0, w[2] - 0.25 * lh)); y1 = int(min(H, w[3] + 0.25 * lh))
    crop = ctx.img_d[y0:y1, x0:x1]
    if crop.size == 0:
        return None, "單號切圖是空的"
    r1, c1 = _read(pos_reader, crop, 1.0)
    r2, c2 = _read(pos_reader, crop, 1.4)
    p = np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]).reshape(-1, 1, 2)
    poly = cv2.transform(p, ctx.Minv).reshape(-1, 2).tolist()
    note = f"表頭右側最下面一行（{len(cand)} 行候選）讀 {r1 or '-'}（{c1:.2f}）/ 拉寬 {r2 or '-'}（{c2:.2f}）"
    if r1 and r1 == r2 and 1 <= len(r1) <= 4 and min(c1, c2) >= min_conf:
        return TicketNoRead(r1.lstrip("0") or r1, round(min(c1, c2), 2), poly, note), note
    return None, note + "：兩次讀數不一致或信心不夠"
