"""旋轉框物件偵測（mmrotate RTMDet，.dla）在 DLA 上的驗證：Precision / Recall / F1 + mAP50 / 75 / 90。

只能在 AI box 上跑（要 DLA）。不動 app、不寫 config、不碰 dla_guard 的狀態檔（見 _load_detector）。
模型每次訓練完都只能在 DLA 上跑才準，這支讓「這版有沒有比較好」有數字可以比。

資料：--data-root 底下每個資料夾是一包獨立的驗證集，各自有
    images/   *.jpg / *.png（同資料夾的 X-AnyLabeling .json 不讀）
    labels/   跟圖片同檔名的 .txt，DOTA 格式：x1 y1 x2 y2 x3 y3 x4 y4 類別名稱 [difficult]
類別名稱查 --classes（classes.yaml），不認得的類別會列出來、不算分。
圖片沒有 label = 這張沒有物件（照樣算 FP）；label 沒有圖片只列警告。

算法（跟 mmrotate 的 DOTAMetric 同一套）：
  * 推論用低分數門檻 --score-thr（預設 0.05）拿到整條 PR 曲線，算 AP50 / AP75 / AP90：
    每個類別分數由高到低，跟同類別 IoU 最大的 GT 配對，>= 門檻且那個 GT 還沒被配過 = TP，
    其餘 = FP；difficult 的 GT 配到不算 TP 也不算 FP。mAP = 有 GT 的類別 AP 平均。
    AP 預設 11points（mmrotate DOTAMetric 預設，跟訓練 log 的 mAP 同一種算法），--ap-mode area 改面積。
  * Precision / Recall / F1 是「現場實際會用的結果」：只看分數 > --conf（預設取 config.yaml
    thresholds.ai_conf），IoU >= --match-iou（預設 0.5）。
    mmr_engine 的 NMS 只看分數更高的框，所以先用低門檻推論、事後再濾 --conf，結果跟直接用 --conf
    推論一模一樣，一次推論兩種數字都有。
  * 誤判表：分數 > --conf 的框跟 GT 不分類別、一對一配（IoU >= --match-iou），列出「GT 是 A、判成 B」
    與漏抓（判成背景）/ 多抓（GT 是背景），看哪兩類容易搞混。
  * IoU 是兩個四邊形的多邊形 IoU（GT 的 4 點不一定是正矩形）。
  * 「全部合併」是所有驗證集的圖混在一起重算（不是各包分數平均）。

輸出到 --out（預設 /mnt/reserved/record/mmr_val_results/<時間>/）：
    report.md     人看的報表（終端也會印一份）
    metrics.csv   每個 模型 × 驗證集 × 類別 一列（UTF-8-BOM，Excel 直接開）
    metrics.json  全部數字 + 這次跑的參數
    errors/       --save-errors 才有：有漏抓 / 多抓 / 判錯類別的圖，畫上 GT 與預測

    cd /home/root/ocr_mmr_dla
    python3 tools/eval_mmr.py                                        # config.yaml 的模型，全部驗證集
    python3 tools/eval_mmr.py --model tasks/ocr/mmr_11cls_v01_08_lightfix.dla --sets low_light_scense
    python3 tools/eval_mmr.py --model tasks/ocr/mmr_11cls_v01_07_640x640.dla tasks/ocr/mmr_11cls_v01_08_lightfix.dla
                                                                     # 多個模型 → 報表最前面多一張對照表
    python3 tools/eval_mmr.py --save-errors                          # 順便把出錯的圖畫出來

模型輸入尺寸預設自動從 .dla 的輸出長度推（正方形模型），不是正方形的請給 --input-size W H。
補邊方式（--pad）一定要跟訓練一樣，預設取 config.yaml runtime.model.object_det_pad。
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

DEFAULT_CONFIG = "tasks/ocr/yoshinoya/config.yaml"
DEFAULT_CLASSES = "tasks/ocr/yoshinoya/classes.yaml"
DEFAULT_DATA_ROOT = "/mnt/reserved/record/mmr_val_data"
DEFAULT_OUT_ROOT = "/mnt/reserved/record/mmr_val_results"
AP_IOUS = (0.5, 0.75, 0.9)
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")
BG = "背景"            # 誤判表裡「沒有 GT / 沒有預測」那一格
MAX_DET = 300          # mmr_engine._non_max_suppression 的 max_det，到頂代表有框被截掉


# ---------------------------------------------------------------------------
# 資料
# ---------------------------------------------------------------------------

@dataclass
class Box:
    poly: np.ndarray          # (4, 2) float32，全圖座標
    cls: int
    score: float = 1.0
    difficult: bool = False


@dataclass
class Sample:
    set_name: str
    stem: str
    image_path: str
    gts: List[Box]
    preds: List[Box] = field(default_factory=list)


def load_classes(path: str) -> List[str]:
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    items = data["classes"] if isinstance(data, dict) else data
    by_id = {int(c["id"]): str(c["name"]).strip() for c in items}
    ids = sorted(by_id)
    if ids != list(range(len(ids))):
        raise ValueError(f"{path} 的類別 id 要從 0 連號，現在是 {ids}")
    return [by_id[i] for i in ids]


def read_dota(path: str, name_to_id: Dict[str, int], unknown: Dict[str, int]) -> List[Box]:
    boxes = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            tok = line.split()
            if len(tok) < 9:            # 空行 / DOTA 檔頭（imagesource: / gsd:）
                continue
            try:
                pts = np.asarray([float(v) for v in tok[:8]], np.float32).reshape(4, 2)
            except ValueError:
                continue
            name = tok[8]
            if name not in name_to_id:
                unknown[name] += 1
                continue
            difficult = len(tok) > 9 and tok[9] not in ("0", "0.0")
            boxes.append(Box(pts, name_to_id[name], 1.0, difficult))
    return boxes


def collect_sets(data_root: str, wanted: Optional[Sequence[str]]) -> List[str]:
    if not os.path.isdir(data_root):
        sys.exit(f"找不到驗證資料夾 {data_root}")
    found = sorted(d for d in os.listdir(data_root)
                   if os.path.isdir(os.path.join(data_root, d, "images")))
    if not wanted:
        if not found:
            sys.exit(f"{data_root} 底下沒有含 images/ 的驗證集")
        skipped = sorted(d for d in os.listdir(data_root)
                         if os.path.isdir(os.path.join(data_root, d)) and d not in found)
        if skipped:
            print(f"[略過] 沒有 images/ 的資料夾：{', '.join(skipped)}")
        return found
    missing = [w for w in wanted if w not in found]
    if missing:
        sys.exit(f"找不到驗證集 {missing}（{data_root} 底下有：{found}）")
    return list(wanted)


def load_samples(data_root: str, set_name: str, name_to_id: Dict[str, int],
                 unknown: Dict[str, int]) -> List[Sample]:
    img_dir = os.path.join(data_root, set_name, "images")
    lbl_dir = os.path.join(data_root, set_name, "labels")
    images = {os.path.splitext(f)[0]: os.path.join(img_dir, f)
              for f in os.listdir(img_dir) if f.lower().endswith(IMAGE_EXTS)}
    labels = ({os.path.splitext(f)[0]: os.path.join(lbl_dir, f)
               for f in os.listdir(lbl_dir) if f.endswith(".txt")}
              if os.path.isdir(lbl_dir) else {})
    no_label = sorted(set(images) - set(labels))
    no_image = sorted(set(labels) - set(images))
    if no_label:
        print(f"[{set_name}] {len(no_label)} 張圖沒有 label，當作沒有物件：{no_label[:5]}{' ...' if len(no_label) > 5 else ''}")
    if no_image:
        print(f"[{set_name}] {len(no_image)} 個 label 沒有圖，略過：{no_image[:5]}{' ...' if len(no_image) > 5 else ''}")
    return [Sample(set_name, stem, images[stem],
                   read_dota(labels[stem], name_to_id, unknown) if stem in labels else [])
            for stem in sorted(images)]


# ---------------------------------------------------------------------------
# 模型
# ---------------------------------------------------------------------------

def _raw_model(path: str):
    from AI import RTMDET
    return RTMDET(path)


def probe_input_side(path: str, nc: int) -> int:
    """從輸出長度推正方形模型的邊長（同 Rotated_RTMDET._check_input_size 的算法）。
    餵一塊比任何模型都大的輸入：比模型小會 segfault，大的只會被讀前面那段。"""
    model = _raw_model(path)
    out_len = int(model.run(np.zeros((1, 2048, 2048, 3), np.float32)).size)
    del model
    per_anchor = nc + 5
    anchors = out_len / per_anchor
    side = math.sqrt(anchors * 1024 / 21) if anchors > 0 else 0
    if abs(side - round(side)) > 1e-6 or round(side) % 32:
        sys.exit(f"{path} 的輸出長度 {out_len} 推不出正方形輸入（以 {nc} 類算）。"
                 f"類別數對不上 --classes，或模型不是正方形，請給 --input-size W H")
    return int(round(side))


def _load_detector(path: str, classes: List[str], score_thr: float, nms_iou: float,
                   input_wh: Tuple[int, int], pad: str):
    import mmr_engine
    # 評估工具絕對不能讓 dla_guard 重開機，也不要把試驗中的模型寫進它的狀態檔
    #（app 下次啟動會拿狀態檔判斷「模型被換過」），所以直接用原生建構子
    mmr_engine.dla_guard = SimpleNamespace(load=lambda factory, p, label: factory(p))
    return mmr_engine.Rotated_RTMDET(path=path, classes=classes, conf_thresh=score_thr,
                                     iou_thresh=nms_iou, input_wh=input_wh, pad_mode=pad)


def run_model(det, samples: List[Sample]) -> Dict[str, float]:
    infer_ms, total_ms, capped = [], [], 0
    for i, s in enumerate(samples, 1):
        img = cv2.imread(s.image_path)
        if img is None:
            print(f"  讀不到圖 {s.image_path}，當作沒有預測")
            s.preds = []
            continue
        t = time.perf_counter()
        _, dets = det.detect(img, False, plot=False)
        total_ms.append(1000 * (time.perf_counter() - t))
        infer_ms.append(det.last_timing.get("mmr_infer", 0.0))
        capped += len(dets) >= MAX_DET
        s.preds = [Box(np.asarray(d.xyxy, np.float32).reshape(4, 2), int(d.cls_id), float(d.conf))
                   for d in dets]
        if i % 20 == 0 or i == len(samples):
            print(f"  {i}/{len(samples)}", end="\r", flush=True)
    print()
    if capped:
        print(f"  [注意] {capped} 張圖的預測框到 {MAX_DET} 個上限，低分框有被截掉，AP 可能偏低；可調高 --score-thr")
    return {"infer_ms": float(np.mean(infer_ms)) if infer_ms else 0.0,
            "detect_ms": float(np.mean(total_ms)) if total_ms else 0.0}


# ---------------------------------------------------------------------------
# 幾何
# ---------------------------------------------------------------------------

def _convex(poly: np.ndarray) -> np.ndarray:
    return cv2.convexHull(poly.astype(np.float32)).reshape(-1, 2)


def iou_matrix(a: List[Box], b: List[Box]) -> np.ndarray:
    out = np.zeros((len(a), len(b)), np.float32)
    if not a or not b:
        return out
    pa = [_convex(x.poly) for x in a]
    pb = [_convex(x.poly) for x in b]
    area_a = [cv2.contourArea(p) for p in pa]
    area_b = [cv2.contourArea(p) for p in pb]
    bb_a = np.array([[p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()] for p in pa])
    bb_b = np.array([[p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()] for p in pb])
    for i in range(len(a)):
        # 外接框不重疊的直接跳過
        hit = ((bb_b[:, 0] < bb_a[i, 2]) & (bb_b[:, 2] > bb_a[i, 0]) &
               (bb_b[:, 1] < bb_a[i, 3]) & (bb_b[:, 3] > bb_a[i, 1]))
        for j in np.nonzero(hit)[0]:
            inter, _ = cv2.intersectConvexConvex(pa[i], pb[j])
            if inter <= 0:
                continue
            union = area_a[i] + area_b[j] - inter
            if union > 0:
                out[i, j] = inter / union
    return out


# ---------------------------------------------------------------------------
# 指標
# ---------------------------------------------------------------------------

def match_class(preds: List[Box], gts: List[Box], thr: float):
    """mmdet tpfp_default：回傳 (scores, tp, fp)，依分數由高到低。"""
    order = sorted(range(len(preds)), key=lambda k: -preds[k].score)
    preds = [preds[k] for k in order]
    scores = np.array([p.score for p in preds], np.float32)
    tp = np.zeros(len(preds), np.float32)
    fp = np.zeros(len(preds), np.float32)
    if not gts:
        fp[:] = 1
        return scores, tp, fp
    ious = iou_matrix(preds, gts)
    covered = np.zeros(len(gts), bool)
    for k in range(len(preds)):
        j = int(ious[k].argmax())
        if ious[k, j] >= thr:
            if gts[j].difficult:
                continue
            if not covered[j]:
                covered[j] = True
                tp[k] = 1
            else:
                fp[k] = 1
        else:
            fp[k] = 1
    return scores, tp, fp


def average_precision(scores, tp, fp, npos: int, mode: str) -> float:
    if npos == 0:
        return float("nan")
    if len(scores) == 0:
        return 0.0
    order = np.argsort(-scores, kind="stable")
    tp, fp = np.cumsum(tp[order]), np.cumsum(fp[order])
    recall = tp / npos
    precision = tp / np.maximum(tp + fp, np.finfo(np.float32).eps)
    if mode == "11points":
        return float(np.mean([precision[recall >= t].max() if (recall >= t).any() else 0.0
                              for t in np.arange(0, 1.1, 0.1)]))
    mrec = np.concatenate([[0.0], recall, [1.0]])
    mpre = np.concatenate([[0.0], precision, [0.0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.nonzero(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def _prf(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else float("nan")
    r = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * p * r / (p + r) if tp else (0.0 if (tp + fp) and (tp + fn) else float("nan"))
    return p, r, f1


def confusion(samples: List[Sample], nc: int, conf: float, thr: float):
    """不分類別一對一配對（IoU 由大到小），回傳 (nc+1)x(nc+1) 矩陣，最後一格 = 背景。
    同時回傳出錯的圖（給 --save-errors）。"""
    cm = np.zeros((nc + 1, nc + 1), np.int64)
    bad = {}
    for s in samples:
        preds = [p for p in s.preds if p.score > conf]
        ious = iou_matrix(s.gts, preds)
        pairs = sorted(((ious[i, j], i, j) for i in range(len(s.gts)) for j in range(len(preds))
                        if ious[i, j] >= thr), reverse=True)
        used_g, match, wrong = set(), {}, False      # match：預測 j -> GT i
        for _, i, j in pairs:
            if i in used_g or j in match:
                continue
            used_g.add(i)
            match[j] = i
            if not s.gts[i].difficult:
                cm[s.gts[i].cls, preds[j].cls] += 1
                wrong |= s.gts[i].cls != preds[j].cls
        for i, g in enumerate(s.gts):
            if i not in used_g and not g.difficult:
                cm[g.cls, nc] += 1
                wrong = True
        for j, p in enumerate(preds):
            if j not in match:
                cm[nc, p.cls] += 1
                wrong = True
        if wrong:
            bad[(s.set_name, s.stem)] = (preds, used_g, match)
    return cm, bad


def evaluate(samples: List[Sample], nc: int, conf: float, match_iou: float, ap_mode: str) -> dict:
    """一群圖的各類別 + 整體指標。"""
    per_cls = []
    tot = defaultdict(int)
    for c in range(nc):
        npos = sum(1 for s in samples for g in s.gts if g.cls == c and not g.difficult)
        row = {"gt": npos}
        aps = {}
        for thr in AP_IOUS:
            sc, tp, fp = [], [], []
            for s in samples:
                a, b, d = match_class([p for p in s.preds if p.cls == c],
                                      [g for g in s.gts if g.cls == c], thr)
                sc.append(a)
                tp.append(b)
                fp.append(d)
            aps[thr] = average_precision(np.concatenate(sc), np.concatenate(tp), np.concatenate(fp),
                                         npos, ap_mode)
        # 現場門檻下的 P / R / F1
        n_tp = n_fp = n_pred = 0
        for s in samples:
            preds = [p for p in s.preds if p.cls == c and p.score > conf]
            _, tp, fp = match_class(preds, [g for g in s.gts if g.cls == c], match_iou)
            n_tp += int(tp.sum())
            n_fp += int(fp.sum())
            n_pred += len(preds)
        n_fn = npos - n_tp
        p, r, f1 = _prf(n_tp, n_fp, n_fn)
        row.update(pred=n_pred, tp=n_tp, fp=n_fp, fn=n_fn, precision=p, recall=r, f1=f1,
                   ap50=aps[0.5], ap75=aps[0.75], ap90=aps[0.9])
        per_cls.append(row)
        for k in ("gt", "pred", "tp", "fp", "fn"):
            tot[k] += row[k]
    p, r, f1 = _prf(tot["tp"], tot["fp"], tot["fn"])
    overall = dict(tot, precision=p, recall=r, f1=f1)
    for key in ("ap50", "ap75", "ap90"):
        vals = [x[key] for x in per_cls if x["gt"] > 0]
        overall[key] = float(np.mean(vals)) if vals else float("nan")
    cm, bad = confusion(samples, nc, conf, match_iou)
    return {"images": len(samples), "classes": per_cls, "overall": overall,
            "confusion": cm.tolist(), "_bad": bad}


# ---------------------------------------------------------------------------
# 輸出
# ---------------------------------------------------------------------------

def _f(v, pct=True) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "-"
    return f"{100 * v:.1f}" if pct else str(v)


HEAD = "| 類別 | GT | 預測 | TP | FP | FN | Precision | Recall | F1 | AP50 | AP75 | AP90 |"
SEP = "|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|"


def _row(name: str, r: dict) -> str:
    return (f"| {name} | {r['gt']} | {r['pred']} | {r['tp']} | {r['fp']} | {r['fn']} | "
            f"{_f(r['precision'])} | {_f(r['recall'])} | {_f(r['f1'])} | "
            f"{_f(r['ap50'])} | {_f(r['ap75'])} | {_f(r['ap90'])} |")


def table(res: dict, classes: List[str]) -> List[str]:
    lines = [HEAD, SEP, _row("**整體**", res["overall"])]
    for name, r in zip(classes, res["classes"]):
        if r["gt"] or r["pred"]:
            lines.append(_row(name, r))
    return lines


def confusion_lines(res: dict, classes: List[str], top: int = 12) -> List[str]:
    cm = np.asarray(res["confusion"])
    names = classes + [BG]
    nc = len(classes)
    errs = sorted(((int(cm[i, j]), i, j) for i in range(nc + 1) for j in range(nc + 1)
                   if i != j and cm[i, j] > 0), reverse=True)
    if not errs:
        return ["沒有誤判 / 漏抓 / 多抓。"]
    lines = ["| GT | 判成 | 次數 |", "|---|---|--:|"]
    for n, i, j in errs[:top]:
        g = names[i] + ("（多抓）" if i == nc else "")
        p = names[j] + ("（漏抓）" if j == nc else "")
        lines.append(f"| {g} | {p} | {n} |")
    if len(errs) > top:
        lines.append(f"| …另外 {len(errs) - top} 種 | | {sum(e[0] for e in errs[top:])} |")
    return lines


def write_csv(path: str, results: dict, classes: List[str]) -> None:
    keys = ["gt", "pred", "tp", "fp", "fn", "precision", "recall", "f1", "ap50", "ap75", "ap90"]
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "set", "images", "class"] + keys)
        for model, per_set in results.items():
            for set_name, res in per_set["sets"].items():
                rows = [("ALL", res["overall"])] + list(zip(classes, res["classes"]))
                for cls, r in rows:
                    if cls != "ALL" and not (r["gt"] or r["pred"]):
                        continue
                    w.writerow([model, set_name, res["images"], cls] +
                               ["" if isinstance(r[k], float) and math.isnan(r[k]) else
                                (round(r[k], 4) if isinstance(r[k], float) else r[k]) for k in keys])


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, list):
        return [_clean(v) for v in o]
    if isinstance(o, float) and math.isnan(o):
        return None
    return o


def save_errors(out_dir: str, samples: List[Sample], bad: dict, classes: List[str], width: int = 1600):
    """出錯的圖：GT 綠（漏抓的 GT 黃、粗），預測藍（多抓 / 判錯類別的紅、粗）。"""
    os.makedirs(out_dir, exist_ok=True)
    by_key = {(s.set_name, s.stem): s for s in samples}
    for key, (preds, used_g, match) in bad.items():
        s = by_key[key]
        img = cv2.imread(s.image_path)
        if img is None:
            continue
        k = width / img.shape[1]
        img = cv2.resize(img, (width, int(img.shape[0] * k)))
        for i, g in enumerate(s.gts):
            color, th = ((0, 200, 0), 2) if i in used_g else ((0, 220, 255), 5)
            pts = (g.poly * k).astype(np.int32)
            cv2.polylines(img, [pts], True, color, th)
            cv2.putText(img, f"GT {classes[g.cls]}", tuple(pts[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        for j, p in enumerate(preds):
            ok = j in match and s.gts[match[j]].cls == p.cls
            color, th = ((255, 120, 0), 2) if ok else ((0, 0, 255), 4)
            pts = (p.poly * k).astype(np.int32)
            cv2.polylines(img, [pts], True, color, th)
            org = (int(pts[:, 0].min()), int(pts[:, 1].max()) + 18)
            cv2.putText(img, f"{classes[p.cls]} {p.score:.2f}", org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        cv2.imwrite(os.path.join(out_dir, f"{s.stem}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 85])


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    with open(DEFAULT_CONFIG, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    model_cfg = (cfg.get("runtime") or {}).get("model") or {}
    thr_cfg = cfg.get("thresholds") or {}
    cfg_dir = os.path.dirname(DEFAULT_CONFIG)
    default_model = (os.path.normpath(os.path.join(cfg_dir, model_cfg["object_det"]))
                     if model_cfg.get("object_det") else None)

    ap = argparse.ArgumentParser(description="mmrotate .dla 偵測模型驗證（P / R / F1 / mAP）",
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--model", nargs="+", default=[default_model] if default_model else None,
                    help="要驗證的 .dla，可給多個（預設 config.yaml runtime.model.object_det）")
    ap.add_argument("--classes", default=DEFAULT_CLASSES, help="classes.yaml（類別順序 = 模型輸出順序）")
    ap.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    ap.add_argument("--sets", nargs="+", help="只跑這幾包（資料夾名稱），不給 = 全部")
    ap.add_argument("--out", help=f"輸出資料夾（預設 {DEFAULT_OUT_ROOT}/<時間>）")
    ap.add_argument("--input-size", nargs="+", type=int,
                    help="模型輸入 W [H]；不給 = 從 .dla 自動推（只限正方形）")
    ap.add_argument("--pad", choices=("top_left", "center"),
                    default=model_cfg.get("object_det_pad", "center"),
                    help="縮圖補邊方式，要跟訓練一樣（預設 config.yaml object_det_pad）")
    ap.add_argument("--conf", type=float, default=float(thr_cfg.get("ai_conf", 0.5)),
                    help="P / R / F1 用的分數門檻（預設 config.yaml thresholds.ai_conf）")
    ap.add_argument("--nms-iou", type=float, default=float(thr_cfg.get("ai_iou", 0.4)),
                    help="NMS IoU（預設 config.yaml thresholds.ai_iou）")
    ap.add_argument("--score-thr", type=float, default=0.05, help="算 mAP 時推論用的低分數門檻")
    ap.add_argument("--match-iou", type=float, default=0.5, help="P / R / F1 與誤判表的 IoU 門檻")
    ap.add_argument("--ap-mode", choices=("11points", "area"), default="11points",
                    help="AP 算法：11points = mmrotate DOTAMetric 預設；area = PR 曲線面積")
    ap.add_argument("--save-errors", action="store_true", help="把有漏抓 / 多抓 / 判錯的圖畫出來")
    args = ap.parse_args()

    if not args.model:
        sys.exit("沒有 --model，config.yaml 也沒有 runtime.model.object_det")
    for m in args.model:
        if not os.path.isfile(m):
            sys.exit(f"找不到模型 {m}")
    if args.score_thr > args.conf:
        sys.exit(f"--score-thr {args.score_thr} 不能比 --conf {args.conf} 高")

    classes = load_classes(args.classes)
    name_to_id = {n: i for i, n in enumerate(classes)}
    nc = len(classes)
    set_names = collect_sets(args.data_root, args.sets)
    unknown: Dict[str, int] = defaultdict(int)
    samples = {n: load_samples(args.data_root, n, name_to_id, unknown) for n in set_names}
    if unknown:
        print(f"[注意] label 裡有 {args.classes} 沒有的類別，不算分：{dict(unknown)}")
    for n in set_names:
        cnt = defaultdict(int)
        for s in samples[n]:
            for g in s.gts:
                cnt[classes[g.cls]] += 1
        print(f"[{n}] {len(samples[n])} 張圖，GT：{dict(cnt)}")

    out = args.out or os.path.join(DEFAULT_OUT_ROOT, datetime.now().strftime("%Y%m%d_%H%M%S"))
    os.makedirs(out, exist_ok=True)

    results = {}
    run_info = []
    for model_path in args.model:
        tag = os.path.splitext(os.path.basename(model_path))[0]
        if args.input_size:
            wh = (args.input_size[0], args.input_size[-1])
        else:
            side = probe_input_side(model_path, nc)
            wh = (side, side)
        print(f"\n=== {tag}  輸入 {wh[0]}x{wh[1]}  pad={args.pad}")
        det = _load_detector(model_path, classes, args.score_thr, args.nms_iou, wh, args.pad)
        all_samples = []
        per_set = {}
        timing = {}
        for n in set_names:
            print(f"[{n}] 推論中")
            for s in samples[n]:
                s.preds = []
            timing[n] = run_model(det, samples[n])
            per_set[n] = evaluate(samples[n], nc, args.conf, args.match_iou, args.ap_mode)
            all_samples += samples[n]
            if args.save_errors:
                save_errors(os.path.join(out, "errors", tag, n), samples[n], per_set[n]["_bad"], classes)
        if len(set_names) > 1:
            per_set["全部合併"] = evaluate(all_samples, nc, args.conf, args.match_iou, args.ap_mode)
        del det
        infer = float(np.mean([t["infer_ms"] for t in timing.values()]))
        detect = float(np.mean([t["detect_ms"] for t in timing.values()]))
        results[tag] = {"path": model_path, "input_wh": list(wh), "infer_ms": infer, "detect_ms": detect,
                        "sets": per_set}
        run_info.append((tag, model_path, wh, infer, detect))

    # ---- 報表 ----
    lines = [f"# mmrotate 偵測模型驗證 {datetime.now():%Y-%m-%d %H:%M}", "",
             f"- 驗證集：{args.data_root} → {', '.join(set_names)}",
             f"- 類別：{args.classes}（{nc} 類）",
             f"- P / R / F1：分數 > {args.conf}、IoU ≥ {args.match_iou}；"
             f"mAP：推論分數門檻 {args.score_thr}、AP 算法 {args.ap_mode}；NMS IoU {args.nms_iou}；補邊 {args.pad}",
             "- 數字都是百分比；整體的 P / R / F1 是所有類別的框合起來算，mAP 是有 GT 的類別 AP 平均", ""]
    lines += ["| 模型 | 輸入 | 推論 ms | 偵測全程 ms | 路徑 |", "|---|---|--:|--:|---|"]
    lines += [f"| {t} | {wh[0]}x{wh[1]} | {i:.1f} | {d:.1f} | {p} |" for t, p, wh, i, d in run_info]
    lines.append("")
    if len(results) > 1:
        lines += ["## 模型對照（整體）", "",
                  "| 驗證集 | 模型 | Precision | Recall | F1 | mAP50 | mAP75 | mAP90 |",
                  "|---|---|--:|--:|--:|--:|--:|--:|"]
        for n in list(next(iter(results.values()))["sets"]):
            for tag, r in results.items():
                o = r["sets"][n]["overall"]
                lines.append(f"| {n} | {tag} | {_f(o['precision'])} | {_f(o['recall'])} | {_f(o['f1'])} | "
                             f"{_f(o['ap50'])} | {_f(o['ap75'])} | {_f(o['ap90'])} |")
        lines.append("")
    for tag, r in results.items():
        lines += [f"## {tag}", ""]
        for n, res in r["sets"].items():
            lines += [f"### {n}（{res['images']} 張）", ""] + table(res, classes) + [""]
            lines += ["誤判（分數 > 門檻的框）：", ""] + confusion_lines(res, classes) + [""]
    report = "\n".join(lines)
    print("\n" + report)

    with open(os.path.join(out, "report.md"), "w", encoding="utf-8") as f:
        f.write(report + "\n")
    write_csv(os.path.join(out, "metrics.csv"), results, classes)
    with open(os.path.join(out, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(_clean({"args": vars(args), "classes": classes, "results": results}),
                  f, ensure_ascii=False, indent=2)
    print(f"\n輸出：{out}")


if __name__ == "__main__":
    main()
