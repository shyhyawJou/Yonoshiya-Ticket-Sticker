"""
stub_pos_reader.py
==================
小傳票 POS 4 碼的第二意見：把 POS 那一段單獨切出來重讀，再用「限定候選的 CTC 機率」裁決。

為什麼需要（2026-12-04，機器上 605 張小傳票、約 25 張實體單人工標答案的離線回歸）：
- det 框的左緣常切到第一個數字，殘缺的 4 / 2 被讀成 1（4340 → 1340、4684 → 1684、
  2640 → 1640），讀出來仍是 4 碼、有時還是另一個合法 POS（1340 = そば･超特），會靜默開錯單。
- 小傳票的數字是窄字體（寬約字高 0.4），縮到 rec 的 48 px 高時每個數字不到 2 個時間步
  （rec 每步 8 px），兩個相同數字之間放不下 CTC 需要的空白步，4471 → 471。

做法：沿 det 框自己的方向切圖（每列各自校正歪斜，不假設 POS 欄是垂直的），往左多切一段、
從框左緣的墨跡往左延伸找回被切掉的數字，右邊停在 POS 與 TO 之間的空白；拉寬後送 rec，
只看 blank + 0~9 的機率。

重讀**不當主要讀法**（單獨用比 det 原文差：rec 讀整行比讀切出來的 4 碼準），也不自己決定答案
（「限定合法 POS」單獨用錯 315 / 1527 列）。它只在 POS 跟品名對不上、或 POS 是補出來的時候，
替「原文 / 重讀 / 品名提名」這幾個候選打像素分數，由 StubParser._check_pos 決定採用與否。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np


@dataclass
class PosPixels:
    """POS 那一段的重讀結果。lp：(T, 11) log 機率，第 0 欄 blank、1~10 是數字 0~9。"""
    lp: np.ndarray
    greedy: str                  # 只解 0~9 的逐步最大值
    seg: Tuple[int, int]         # POS 在切圖裡的 x 範圍（除錯用）
    left_of_box: bool            # True = det 框裡沒有數字（從 TO 開始），POS 是在框左邊找到的
    poly: np.ndarray = None      # 重讀那一塊在原圖（傳進來的 img）上的四邊形 (4, 2)：tl, tr, br, bl，給疊圖畫洋紅


def _box_crop(img: np.ndarray, pts, extend_left: float) -> Tuple[np.ndarray, int, np.ndarray]:
    """沿 det 框方向切圖，左邊多切 extend_left 個框高。回傳 (切圖, 原本框左緣在切圖裡的 x, 原圖→切圖的透視矩陣)。"""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2).copy()
    w = float(max(np.linalg.norm(pts[0] - pts[1]), np.linalg.norm(pts[2] - pts[3])))
    h = float(max(np.linalg.norm(pts[0] - pts[3]), np.linalg.norm(pts[1] - pts[2])))
    ext = int(round(extend_left * h))
    if ext > 0:
        u = (pts[1] - pts[0]) / max(float(np.linalg.norm(pts[1] - pts[0])), 1e-6)
        pts[0] -= u * ext
        pts[3] -= u * ext
    W, H = max(int(round(w)) + ext, 1), max(int(round(h)), 1)
    M = cv2.getPerspectiveTransform(pts, np.float32([[0, 0], [W, 0], [W, H], [0, H]]))
    crop = cv2.warpPerspective(img, M, (W, H), flags=cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
    return crop, ext, M


def _ink(crop: np.ndarray, start_x: int):
    """二值化（門檻只看原本的框，左邊延伸的區域不影響），回傳 (每欄有沒有墨跡, y0, y1, 字高)。"""
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    h, w = g.shape
    if h < 6 or w - start_x < 6:
        return None
    thr, _ = cv2.threshold(g[:, start_x:], 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    bw = (g < thr).astype(np.uint8)
    ys = np.where(bw[:, start_x:].sum(axis=1) > max(1, 0.02 * (w - start_x)))[0]
    if len(ys) == 0:
        return None
    y0, y1 = int(ys[0]), int(ys[-1]) + 1
    th = max(4, y1 - y0)
    cols = bw[y0:y1].sum(axis=0) >= max(1, int(0.08 * th))
    return cols, y0, y1, th


def _groups(cols: np.ndarray, lo: int, hi: int, gap: int) -> List[Tuple[int, int]]:
    """[lo, hi) 之間的墨跡段（間隔 <= gap 算同一段）。"""
    out: List[Tuple[int, int]] = []
    cur = None
    for x in range(max(0, lo), min(len(cols), hi)):
        if not cols[x]:
            continue
        if cur is not None and x - cur[1] <= gap:
            cur[1] = x
        else:
            if cur is not None:
                out.append((cur[0], cur[1] + 1))
            cur = [x, x]
    if cur is not None:
        out.append((cur[0], cur[1] + 1))
    return out


def find_pos_segment(crop: np.ndarray, start_x: int, left_of_box: bool) -> Optional[Tuple[int, int, int]]:
    """切圖裡 POS 那一段：(x0, x1, 下一段墨跡前的空白寬)。

    left_of_box=False：框裡第一段字就是 POS（可能被切掉開頭），從框左緣往左延伸找回。
    left_of_box=True ：框從 TO 開始（det 沒框到 POS），在框左邊找最靠近框的那一段。"""
    ink = _ink(crop, start_x)
    if ink is None:
        return None
    cols, _, _, th = ink
    gap = max(2, int(round(0.28 * th)))           # 數字之間 < gap；POS 與 TO 之間 > gap
    expect = 1.75 * th                             # 4 個窄數字約 1.6~1.9 字高
    segs = _groups(cols, 0, len(cols), gap)
    if left_of_box:
        # 從框左緣之前開始、沒接到切圖左緣（背景）、離框不超過 1.5 字高的最後一段。
        # 結尾可以伸進框裡一點：det 框常切在 POS 最後一個數字上（4340 的 0 被切一半，框讀成 TO から揚げ…）
        left = [s for s in segs if 0 < s[0] < start_x - 0.3 * th and s[1] <= start_x + gap
                and start_x - s[1] <= 1.5 * th]
        if not left:
            return None
        x0, x1 = left[-1]
    else:
        hit = [s for s in segs if s[1] > start_x]
        if not hit:
            return None
        x0, x1 = hit[0]
        if x0 == 0:                                 # 接到切圖左緣 = 接上背景 / 紙邊，退回框左緣
            x0 = max(start_x, x0)
    if x1 - x0 > 1.45 * expect:                     # 跟 TO 黏在一起：照預期寬度切
        x1 = int(x0 + expect)
    if not (0.5 * expect <= x1 - x0 <= 1.45 * expect):
        return None
    nxt = [s for s in segs if s[0] >= x1]
    room = (nxt[0][0] - x1 - 1) if nxt else len(cols) - x1
    return x0, x1, max(0, room)


def _rec_input(seg_img: np.ndarray, stretch: float, out_h: int = 48, out_w: int = 320) -> np.ndarray:
    """橫向拉寬、縮到 48 高、跟 rec 前處理一樣正規化，右邊補 0。
    邊界是呼叫端多切的真實紙面，不另外補白邊：純白邊對 rec 是沒看過的圖，第一碼特別容易掉。"""
    h, w = seg_img.shape[:2]
    rw = min(int(math.ceil(out_h * w / max(h, 1) * stretch)), out_w)
    r = cv2.resize(seg_img, (max(rw, 1), out_h), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    r = (r / 255.0 - 0.5) / 0.5
    out = np.zeros((out_h, out_w, 3), dtype=np.float32)
    out[:, :rw, :] = r
    return out[np.newaxis, :]


class CtcIndex:
    """一組等長數字串候選的 CTC 展開（blank,d1,blank,…,dL,blank）。POS 是 4 碼，數量是 1~2 碼。"""

    def __init__(self, codes: Sequence[str]):
        self.codes = list(codes)
        L = len(self.codes[0]) if self.codes else 1
        assert all(len(c) == L for c in self.codes), "CtcIndex 的候選要等長"
        arr = np.array([[int(ch) for ch in c] for c in self.codes], dtype=np.int64).reshape(-1, L)
        n, S = arr.shape[0], 2 * L + 1
        self.ext = np.zeros((n, S), dtype=np.int64)
        self.ext[:, 1::2] = arr + 1
        skip = np.zeros((n, S), dtype=bool)
        if L > 1:
            skip[:, 3::2] = arr[:, 1:] != arr[:, :-1]  # 相同數字之間一定要經過 blank
        self.no_skip = ~skip


def ctc_log_probs(lp: np.ndarray, codes) -> np.ndarray:
    """每個候選數字串在 lp 下的 CTC log 機率（標準 forward）。codes：字串清單（可不等長）或 CtcIndex。"""
    if not isinstance(codes, CtcIndex):
        codes = list(codes)
        lens = {len(c) for c in codes}
        if len(lens) > 1:                               # 不等長：各長度分開算，照原順序放回
            out = np.zeros(len(codes))
            for L in lens:
                pos = [i for i, c in enumerate(codes) if len(c) == L]
                out[pos] = ctc_log_probs(lp, CtcIndex([codes[i] for i in pos]))
            return out
    idx = codes if isinstance(codes, CtcIndex) else CtcIndex(codes)
    n, S = idx.ext.shape
    if n == 0:
        return np.zeros(0)
    # 機率空間 + 每步縮放（CTC 的標準作法，只用乘加；log 空間的 logaddexp 對整張 POS 表要 15 ms）
    emit = np.exp(lp)[:, idx.ext]                   # (T, N, S)
    alpha = np.zeros((n, S))
    alpha[:, 0] = emit[0, :, 0]
    alpha[:, 1] = emit[0, :, 1]
    keep = (~idx.no_skip).astype(np.float64)
    scale = np.zeros(n)
    nxt = np.zeros((n, S))
    for t in range(1, lp.shape[0]):
        c = alpha.sum(axis=1)
        c = np.where(c > 0, c, 1e-300)
        alpha /= c[:, None]
        scale += np.log(c)
        nxt[:] = alpha
        nxt[:, 1:] += alpha[:, :-1]
        nxt[:, 2:] += alpha[:, :-2] * keep[:, 2:]
        alpha = nxt * emit[t]
    tail = alpha[:, -1] + alpha[:, -2]
    return scale + np.log(np.clip(tail, 1e-300, None))


class StubPosReader:
    """用主流程同一個 rec 模型（StandaloneRecDLA）重讀 POS。每列約 10 ms，只對需要裁決的列呼叫。"""

    def __init__(self, rec_pred, stretch: float = 1.5, extend_left: float = 1.5, margin: float = 0.4):
        self.rec_model = rec_pred.rec_model
        chars = {c: i for i, c in enumerate(rec_pred.character_str)}
        self.cols = np.array([0] + [chars[str(d)] for d in range(10)])
        self.stretch = stretch
        self.extend_left = extend_left
        self.margin = margin
        self.calls = 0

    def read(self, img: np.ndarray, poly, left_of_box: bool = False) -> Optional[PosPixels]:
        ext = self.extend_left + (1.2 if left_of_box else 0.0)
        crop, start, M = _box_crop(img, poly, ext)
        seg = find_pos_segment(crop, start, left_of_box)
        if seg is None:
            return None
        x0, x1, room = seg
        m = int(round(self.margin * crop.shape[0] * 0.7))
        sx0, sx1 = max(0, x0 - m), min(crop.shape[1], x1 + min(m, room))
        seg_img = crop[:, sx0:sx1]
        H = crop.shape[0]
        corners = np.float32([[sx0, 0], [sx1, 0], [sx1, H], [sx0, H]]).reshape(-1, 1, 2)
        seg_poly = cv2.perspectiveTransform(corners, np.linalg.inv(M)).reshape(4, 2)
        lp, greedy = self.digit_lp(seg_img, self.stretch)
        return PosPixels(lp=lp, greedy=greedy, seg=(x0, x1), left_of_box=left_of_box, poly=seg_poly)

    def digit_lp(self, seg_img: np.ndarray, stretch: float) -> Tuple[np.ndarray, str]:
        """切好的數字圖 → rec → (T, 11) log 機率（blank + 0~9）與逐步最大值讀數。數量重讀也用這個。"""
        out = np.asarray(self.rec_model.run(_rec_input(seg_img, stretch))).reshape(1, 40, -1)[0]
        if not np.allclose(out.sum(axis=1), 1.0, atol=1e-2):       # logits -> softmax
            out = np.exp(out - out.max(axis=1, keepdims=True))
            out /= out.sum(axis=1, keepdims=True)
        sub = out[:, self.cols]
        sub = sub / np.clip(sub.sum(axis=1, keepdims=True), 1e-12, None)
        lp = np.log(np.clip(sub, 1e-12, None))
        greedy, prev = [], 0
        for k in lp.argmax(axis=1):
            if k != 0 and k != prev:
                greedy.append(str(k - 1))
            prev = k
        self.calls += 1
        return lp, "".join(greedy)
