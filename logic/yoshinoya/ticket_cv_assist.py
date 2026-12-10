"""吉野家大傳票的 CV 輔助解析（ticket_cv_assist: true 時由 order_parser.OrderParser 呼叫）。

分工：版面交給 CV，字交給 det。
  * CV（ticket_cv_layout.analyze）用表格框線與左邊的方框決定：哪幾列是品項、哪些是
    段落標題（■■追加■■ / ●テイクアウト● / ▲▲取消▲▲）、数欄在哪、單號在哪。
  * det 框依中心點分到 CV 的列與欄，字照樣用 det+rec 讀到的。
  * 只有 det 讀不好的格子才用 CV 框補讀，log 一律標 [CV補救]：
      品名  det 漏框 / 只框到一部分 / det 讀到的字跟菜單對得不完整（分數 < 100）
            —— 補讀後兩種讀法取比對分數高的，同分用 det
      數量  det 框 + predict_quantity（只解碼 1~9 的正方形 crop），一致就用、不一致取信心高的，
            都讀不到但数欄有墨跡就當 1（跟 legacy 的預設 1 一樣，只是這裡有方框 / 墨跡證明這列是品項）
      單號  CV 單號框附近的 det 框；沒有才用 CV 框讀。CV 找不到單號框時，改取表格上方偏右
            （_find_order_no 的搜尋範圍）字最高的 det 數字框；CV 找到的框附近沒有 det 數字、
            框裡也讀不出來時（框找錯了），也用這個 det 數字框

為什麼不直接全用 CV 框讀：rec 是拿 det 的切圖訓練的，CV 框給 rec 平均讀得比 det 框差
（2026-10 的 41 張測試：只用 CV 框 27 張全對、現行 det 32 張、這個分工 38/39）。

取消段落（▲▲取消▲▲ 標題以下、到下一個 ■■追加■■ 標題為止）的品項數量回傳負數，由 readers/cancellations.py
從這筆訂單（含合併的其他張紙）扣掉。標題是哪一種先看兩側符號的形狀（ticket_cv_layout.section_marker），
rec 沒學過標題的字（▲▲取消▲▲ 讀成「4煮豚角鳥4」），認不出符號才看字。
找不到表格（紙張被切到、疊在別張上）回傳 None，由呼叫端走原本的 legacy 解析。
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
from loguru import logger

from logic.readers.cancellations import to_cancel_qty
from logic.yoshinoya.ticket_cv_layout import TicketLayout, analyze, pad_quad, section_marker, take_over

# 段落標題的 rec 常讀歪（■■追加■■ -> 「豚皿追力皿皿」），只認關鍵的那個字
_CANCEL_RE = re.compile(r"取\s*消")
_SECTION_RE = re.compile(r"追|取\s*消")
# det 把数欄的數字跟菜名框成一個時的前綴（「1N豚丼・並盛」的 N 是数欄的欄線）
_LEAD_QTY_RE = re.compile(r"^\s*([1-9]\d?)\s*[N|]?\s*")
_DIGITS_RE = re.compile(r"[1-9]\d*")
# det 框寬不到 CV 看到的品名墨跡寬的這個比例 = 只框到一部分（「チーズ」只框到「ズ」）
_PARTIAL_COVER = 0.5
# 與 legacy parse() 相同的門檻
_MIN_DET_SCORE, _MIN_DET_SCORE_NEGI = 0.5, 0.3
_MIN_MATCH_SCORE = 40


@dataclass
class _DetBox:
    idx: int          # dt_boxes 的 index（除錯總覽畫框用）
    x0: float
    x1: float
    text: str
    conf: float
    cross_qty: bool   # 左緣跨進数欄（数量跟菜名被框成一個）


@dataclass
class CvParseResult:
    items: List[Tuple[str, int]]
    order_number: Optional[str]
    debug_rows: List[dict]
    menu_bottom_line: Optional[tuple]       # crop 座標的兩端點，給 overlay
    layout: TicketLayout
    rescued: List[str] = field(default_factory=list)   # 補救過的格子，log 摘要用
    # 給畫面 overlay 的 CV 版面（crop 座標，見 _overlay）：{"lines": [...], "boxes": [...], "rescued": [...]}
    overlay: Optional[dict] = None


class CvAssist:
    def __init__(self, folded, menus_ticket, fuzzy_matcher, rec_pred):
        self.folded = folded
        self.menus_ticket = menus_ticket
        self.fuzzy_matcher = fuzzy_matcher
        self.rec_pred = rec_pred

    # ------------------------------------------------------------------
    def parse(self, frame_crop: np.ndarray, dt_boxes: list, rec_res: list) -> Optional[CvParseResult]:
        t0 = time.perf_counter()
        # OCR 線程在 det 之前已經算過（用來決定方向）就直接沿用，見 ticket_cv_layout.hand_off
        layout = take_over(frame_crop)
        reused = layout is not None
        if layout is None:
            layout = analyze(frame_crop)
        t_layout = 1000 * (time.perf_counter() - t0)
        layout_txt = "沿用 OCR 線程的版面" if reused else f"版面 {t_layout:.0f} ms"
        if not layout.ok:
            logger.info(f"[CV輔助] 找不到表格（{layout.reason}，{layout_txt}），改用原本的解析")
            return None
        if layout.rotate % 360:
            # CV 認為這張轉正後的 crop 還要再轉才是正向 = CV 與 OCR 對方向的判斷不一致
            # （方向不可信時是 det 的翻轉投票決定轉法）。兩邊誰對都一樣：det 的字跟 CV 的列欄
            # 是用不同方向對起來的，分出來的格子沒有意義，交給 legacy
            logger.warning(f"[CV輔助] CV 版面方向與 OCR 轉正的方向不一致（CV 認為還要再轉 {layout.rotate} 度，"
                           f"{layout.orientation_note or '-'}，{layout_txt}），改用原本的解析")
            return None
        if layout.cut_side:
            logger.info(f"[CV輔助] 表格{'右' if layout.cut_side == 'right' else '左'}側外框在傳票框外"
                        f"（偵測框比傳票窄），外框位置由数欄 / 金額欄線推算")

        cells, det_order, loose_order = self._assign_det_boxes(layout, dt_boxes, rec_res)
        rows_dbg: List[dict] = []
        items: List[Tuple[str, int]] = []
        rescued: List[str] = []
        marks: List[np.ndarray] = []   # 補救時 CV 讀的框（版面影像座標），畫面上畫洋紅
        cancelled = False
        for n, r in enumerate(layout.rows, 1):
            boxes = sorted(cells.get((r.k, "name"), []), key=lambda b: b.x0)
            # 段落標題先看兩側符號的形狀（ticket_cv_layout.section_marker）：標題的字 rec 沒學過，
            # ▲▲取消▲▲ 會讀成「4煮豚角鳥4」。沒有方框的品項列也看：CV 偶爾把取消標題當成品項列
            # （有方框的不看，真的品項偶爾也會被認成 ▲ 開頭結尾）
            marker, marker_note = (None, "")
            if r.kind == "header" or not r.has_check:
                marker, marker_note = section_marker(layout, r)
            if r.kind == "header" or marker == "cancel":
                text = "".join(b.text for b in boxes)
                if marker is None and not text and r.name_quad is not None:   # 符號認不出才讀字
                    text, _ = self._read_cv(layout, r.name_quad)
                as_item = "（CV 當成品項列，沒有方框）" if r.kind != "header" else ""
                if marker is not None:
                    cancelled = marker == "cancel"
                    logger.info(f"[CV輔助] 第{n}列段落標題{as_item}：符號 {marker_note}（rec「{text}」）"
                                f"→ {'以下品項在取消段落' if cancelled else '■■追加■■，以下回到一般品項'}")
                elif _SECTION_RE.search(text):
                    cancelled = bool(_CANCEL_RE.search(text))
                    logger.info(f"[CV輔助] 第{n}列「{text}」（{marker_note}，改看字）："
                                f"{'以下品項在取消段落' if cancelled else '追加，以下回到一般品項'}")
                rows_dbg.append({"raw": text, "name": None, "score": 0.0, "qty": None, "qty_src": "",
                                 # 除錯總覽圖對不認得的 status 直接印出文字（「× 段落標題」）
                                 "status": "段落標題", "box_idx": [b.idx for b in boxes]})
                continue

            name, match, score, name_src, lead_qty = self._read_name(layout, r, boxes, n, rescued, marks)
            qty, qty_src = self._read_qty(layout, r, cells.get((r.k, "qty"), []), lead_qty, n, rescued, marks)
            status = "ok" if (match is not None and score > _MIN_MATCH_SCORE) else (
                "no_match" if match is None else "low_score")
            src_txt = qty_src if name_src == "det" else f"{qty_src}；品名{name_src}"
            rows_dbg.append({"raw": name, "name": match, "score": float(score), "qty": qty,
                             "qty_src": src_txt + ("；取消段落" if cancelled else ""),
                             "status": status, "box_idx": [b.idx for b in boxes]})
            if status != "ok":
                logger.info(f"[CV輔助] 第{n}列品項沒對到菜單：「{name}」（{match} {score:.0f}）")
                continue
            if cancelled:
                qty = to_cancel_qty(qty, f"[CV輔助] 第{n}列 {match}")
                logger.info(f"[CV輔助] 第{n}列 {match}×{-qty} 在取消段落 → 從訂單扣掉")
            logger.info(f"[訂單餐點確認]: OCR合併結果 -> '{name}' 對應 -> '{match}' (score={score:.1f}) ... "
                        f"數量: {qty} (來源={qty_src}{'' if name_src == 'det' else '，品名' + name_src})")
            items.append((match, qty))

        order_number = det_order
        cv_no_text = None   # CV 單號框讀到的字（讀到但不是單號時寫進 log）
        if order_number is None and layout.order_no_box is not None:
            x0, y0, x1, y1 = layout.order_no_box
            no_quad = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)
            # 單號用沒抹框線的 image 讀：抹框線（rec_image）把夠長的直筆都當成線塗掉，單號字大（約 30 px），
            # 1 / 4 / 7 的直筆都被塗掉，2026-12-09 的 147 因此讀成「14」或讀不出來。單號框在表格外，裡面沒有表格線
            text, conf = self._read_cv(layout, no_quad, raw=True)
            cv_no_text = text
            from logic.yoshinoya.order_parser import normalize_order_number
            order_number = normalize_order_number(text)
            if order_number:
                rescued.append("單號")
                marks.append(no_quad)
                logger.info(f"[CV補救] 單號：det 沒讀到，CV 框讀到「{text}」→ {order_number}")
        if order_number is None and loose_order is not None:
            # CV 找到的單號框不對（2026-11-16 實驗機：紙張右緣的深色背景在除背景後留下一條 7x40 px 的直條，
            # 比 397 的字還高，被當成單號框），det 在同一塊搜尋範圍裡讀到的數字不能因此丟掉
            order_number = loose_order
            logger.info(f"[CV輔助] 單號：CV 單號框 {tuple(round(v) for v in layout.order_no_box)} 附近沒有 det 數字、"
                        f"框裡也讀不出來，改用表格上方的 det 數字「{loose_order}」")
        if order_number is None:
            logger.warning("[CV輔助] 單號未確認（det 與 CV 框都沒讀到"
                           + (f"，CV 框讀到「{cv_no_text}」不是單號" if cv_no_text else "") + "）")

        n_items = sum(1 for r in layout.rows if r.kind == "item")
        # 方向由誰決定：OCR 線程拿 CV 的方向直接轉正（predict_oriented），或 CV 方向不可信、
        # 由 det 的翻轉投票決定（走到這裡代表兩邊方向一致，見上面的 rotate 檢查）
        if reused and layout.orientation_ok:
            orient = "方向由 CV 決定"
        else:
            orient = "方向由 det 決定、CV 版面同方向" + (
                "" if layout.orientation_ok else f"（CV 方向不可信：{layout.orientation_note}）")
        overlay = self._overlay(layout, marks)
        logger.info(
            f"[CV輔助] 表格 {len(layout.rows)} 列（品項 {n_items}、標題 {len(layout.rows) - n_items}），"
            f"CV 補救 {len(rescued)} 格{('：' + '、'.join(rescued)) if rescued else ''}；{orient}；"
            f"{layout_txt}、解析合計 {1000 * (time.perf_counter() - t0):.0f} ms"
            f"｜畫面：橘 = CV 版面（線 {len(overlay['lines'])} 條、框 {len(overlay['boxes'])} 個）、"
            f"洋紅 = CV 補救 {len(overlay['rescued'])} 格"
        )
        logger.info(f"[訂單解析結果]: {items}, 編號: {order_number}")
        return CvParseResult(items=items, order_number=order_number, debug_rows=rows_dbg,
                             menu_bottom_line=self._bottom_line(layout), layout=layout, rescued=rescued,
                             overlay=overlay)

    # ------------------------------------------------------------------
    def _assign_det_boxes(self, layout: TicketLayout, dt_boxes, rec_res):
        """det 框換到 CV 影像座標，依中心點分到 (列, 欄)；單號另外挑。

        回傳 (cells, 單號, 退路單號)：
          單號      CV 單號框附近的 det 數字；CV 沒找到單號框時是下面的退路單號
          退路單號  _find_order_no 搜尋的那一塊（表格上方偏右）裡字最高的 det 數字。CV 找到單號框時
                    只在「框附近沒有 det 數字、CV 讀框也讀不出來」時才用（見 parse），CV 框找錯的退路
        """
        M = np.asarray(layout.matrix, dtype=np.float64)
        ob, th = layout.order_no_box, layout.text_h
        cells: dict = {}
        orders = []
        # CV 沒找到單號框（光線不均、單號被壓到…）或找錯時，det 讀到的數字不能就這樣丟掉：
        # 改收 _find_order_no 搜尋的那一塊裡的數字框，挑字最高的（單號是表格上方最大的字）
        loose = []
        left, _, _, right = layout.cols
        tw, yt = right - left, layout.y_top
        region = (left + 0.40 * tw, right + 0.08 * tw, yt - 6.0 * th, yt - 0.4 * th)
        from logic.yoshinoya.order_parser import normalize_order_number
        for idx, (box, (text, conf)) in enumerate(zip(dt_boxes, rec_res)):
            if conf < (_MIN_DET_SCORE_NEGI if text.startswith("ねぎ") else _MIN_DET_SCORE):
                continue
            p = np.asarray(box, dtype=np.float64).reshape(-1, 2) @ M[:, :2].T + M[:, 2]
            cx, cy = p[:, 0].mean(), p[:, 1].mean()
            no = normalize_order_number(text.strip())
            if no and ob is not None and ob[0] - 2 * th < cx < ob[2] + 2 * th and ob[1] - th < cy < ob[3] + th:
                orders.append((float(conf), no))
                continue
            if no and region[0] < cx < region[1] and region[2] < cy < region[3]:
                loose.append((float(p[:, 1].max() - p[:, 1].min()), float(conf), no))
                continue
            cell = layout.cell_of(cx, cy)
            if cell is not None:
                # 跨進数欄：左緣在数欄右界（該高度的位置，欄線可能是斜的）左邊
                cells.setdefault(cell, []).append(_DetBox(idx, float(p[:, 0].min()), float(p[:, 0].max()),
                                                          text.strip(), float(conf),
                                                          p[:, 0].min() < float(layout.col_x(1, cy)) - 2))
        loose_no = max(loose)[2] if loose else None
        if ob is None and loose:
            _, conf, no = max(loose)
            logger.info(f"[CV輔助] 單號：CV 找不到單號框，改用表格上方的 det 數字「{no}」（conf={conf:.2f}）")
            return cells, no, None
        return cells, (max(orders)[1] if orders else None), loose_no

    def _resolve(self, text: str):
        if not text:
            return None, 0.0
        match, score = self.folded.resolve(text, self.menus_ticket, self.fuzzy_matcher)
        return match, float(score or 0.0)

    def _read_cv(self, layout: TicketLayout, quad, raw: bool = False) -> Tuple[str, float]:
        """CV 框給 rec 讀。raw=False 用抹掉框線的 rec_image（表格內的格子）；raw=True 用原本的 image
        （表格外、字大的單號：抹框線會把大字的直筆一起塗掉）"""
        img = layout.image if raw and layout.image is not None else layout.rec_image
        q = pad_quad(quad, layout.text_h, img.shape)
        return self.rec_pred.predict_text(img, q)

    def _read_name(self, layout, r, boxes: List[_DetBox], n: int, rescued: List[str], marks: list):
        """回傳 (文字, 菜名, 分數, 來源, 黏在品名前面的數量文字)。補救時 CV 讀的框加進 marks。"""
        lead_qty = None
        parts = []
        for b in boxes:
            t = b.text
            if b.cross_qty:  # 「1N豚丼・並盛」：前面的數字其實是数欄
                m = _LEAD_QTY_RE.match(t)
                if m:
                    lead_qty = (m.group(1), b.conf)
                    t = t[m.end():]
            parts.append(t)
        det_text = "".join(parts)
        det_match, det_score = self._resolve(det_text)

        reason = None
        if not boxes:
            reason = "det 漏框"
        elif r.name_box is not None:
            ink_w = r.name_box[2] - r.name_box[0]
            cover = (max(b.x1 for b in boxes) - min(b.x0 for b in boxes)) / max(1.0, ink_w)
            if cover < _PARTIAL_COVER:
                reason = f"det 只框到 {cover:.0%}"
        if reason is None and det_score < 100:
            reason = f"det 比對分數 {det_score:.0f}"
        if reason is None or r.name_quad is None:
            return det_text, det_match, det_score, "det", lead_qty

        cv_text, cv_conf = self._read_cv(layout, r.name_quad)
        cv_match, cv_score = self._resolve(cv_text)
        if cv_score > det_score:
            rescued.append(f"第{n}列品名")
            marks.append(r.name_quad)
            logger.info(f"[CV補救] 第{n}列品名：{reason}，CV 框讀到「{cv_text}」→ {cv_match} ({cv_score:.0f})"
                        f"{'' if not boxes else f'；det 為「{det_text}」→ {det_match} ({det_score:.0f})'}")
            return cv_text, cv_match, cv_score, "CV補救", lead_qty
        if reason != f"det 比對分數 {det_score:.0f}":
            logger.info(f"[CV輔助] 第{n}列品名：{reason}，CV 框讀到「{cv_text}」({cv_score:.0f}) 沒比較好，沿用 det")
        return det_text, det_match, det_score, "det", lead_qty

    def _read_qty(self, layout, r, boxes: List[_DetBox], lead_qty, n: int, rescued: List[str], marks: list):
        """回傳 (數量, 來源)。補救時数欄那一格的框加進 marks。"""
        def rescue():
            rescued.append(f"第{n}列數量")
            if r.qty_quad is not None:
                marks.append(r.qty_quad)

        cands = []  # (數量, 信心, 來源)
        if lead_qty:
            cands.append((int(lead_qty[0]), lead_qty[1], "det(黏在品名前)"))
        for b in boxes:
            m = _DIGITS_RE.search(b.text)
            if m:
                cands.append((int(m.group()), b.conf, "det"))
        det_vals = {v for v, _, _ in cands}
        if r.qty_box is not None:
            x0, y0, x1, y1 = r.qty_box
            side = 1.15 * max(layout.text_h, y1 - y0)
            # predict_quantity 內部會把 cx 往右挪 10 px（配合方法三從表頭「数」推算的位置），這裡先扣回來
            t, c = self.rec_pred.predict_quantity(layout.rec_image, cx=(x0 + x1) / 2 - 10, cy=(y0 + y1) / 2,
                                                  h=side, w=side, is_flip=False)
            m = _DIGITS_RE.search(t or "")
            if m:
                cands.append((int(m.group()), float(c), "CV"))

        if not cands:
            if r.has_qty:
                rescue()
                logger.info(f"[CV補救] 第{n}列數量：det 與 CV 框都讀不出數字，但数欄有字 → 1")
                return 1, "預設1(数欄有字)"
            return 1, "無，預設1"
        if len({v for v, _, _ in cands}) == 1:
            if not det_vals:
                rescue()
                logger.info(f"[CV補救] 第{n}列數量：det 沒讀到，CV 框讀到 {cands[0][0]}")
                return cands[0][0], "CV補救"
            return cands[0][0], cands[0][2]
        v, c, src = max(cands, key=lambda x: x[1])
        logger.warning(f"[CV輔助] 第{n}列數量讀法不一致 {[(x[0], round(x[1], 2), x[2]) for x in cands]}，"
                       f"取信心最高的 {v}（{src}）")
        if src == "CV":
            rescue()
            return v, "CV補救(分歧)"
        return v, f"{src}(分歧)"

    @staticmethod
    def _overlay(layout: TicketLayout, marks: List[np.ndarray]) -> dict:
        """CV 看到的版面換回 crop 座標，給畫面 overlay（跟 menu_bottom_line 一樣再用 M_inv_full 換到全幀）。

          lines    3 條橫框線（上框 / 表頭底線 / 表格底線，沿線取樣的折線，紙張彎曲時跟著走）
                   + 4 條欄線（左框 / 数欄右界 / 金額欄左界 / 右框，可能是斜的）  —— 橘色
          boxes    每列找到的方框、單號框                                      —— 橘色
          rescued  CV 補救時讀的框（品名 / 數量 / 單號）                          —— 洋紅
        每一項都是 Nx2 float32 的點列；lines 是開放折線，boxes / rescued 是封閉四邊形。
        """
        Minv = np.linalg.inv(np.vstack([layout.matrix, [0, 0, 1]]))[:2]

        def back(pts) -> np.ndarray:
            p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
            return (p @ Minv[:, :2].T + Minv[:, 2]).astype(np.float32)

        def rect(b) -> np.ndarray:
            x0, y0, x1, y1 = b
            return back([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])

        lines, boxes = [], []
        g = layout.grid
        if g is not None and layout.cols:
            xs = np.linspace(layout.cols[0], layout.cols[3], 9)
            lines += [back(np.stack([xs, f(xs)], axis=1)) for f in (g.top, g.header, g.bottom)]
            for i in range(4):
                lines.append(back([[layout.col_x(i, layout.y_top), layout.y_top],
                                   [layout.col_x(i, layout.y_bottom), layout.y_bottom]]))
        boxes += [rect(r.check_box) for r in layout.rows if r.check_box is not None]
        if layout.order_no_box is not None:
            boxes.append(rect(layout.order_no_box))
        return {"lines": lines, "boxes": boxes, "rescued": [back(q) for q in marks if q is not None]}

    @staticmethod
    def _bottom_line(layout: TicketLayout):
        """表格底線換回 crop 座標，給畫面 overlay（跟 legacy 的 pop_menu_bottom_line 同格式）。"""
        if layout.grid is None:
            return None
        left, right = layout.cols[0], layout.cols[3]
        Minv = np.linalg.inv(np.vstack([layout.matrix, [0, 0, 1]]))
        pts = []
        for x in (left, right):
            p = Minv @ np.array([x, layout.grid.bottom(x), 1.0])
            pts.append((float(p[0]), float(p[1])))
        return tuple(pts)
