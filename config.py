from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Any, Dict
from loguru import logger
import os
import re
import yaml
from pathlib import Path
from logic.ocr_routing import validate_routes
from logic.menu_alias import MenuIndex, build_menu_index, load_alias_knowledge
from logic.ticket_modifiers import ModifierKnowledge, load_modifier_knowledge

# ---------- Data Classes ----------

@dataclass
class MqttCfg:
    """MQTT Broker Configuration"""
    host: str
    port: int
    base_topic: str
    session: str
    # 留 None（config.yaml 不寫這個 key）= 每個 process 自動產生唯一 id
    # （`ai-<主機後4碼>-<pid>`，見 utils/mqtt_bus.py::default_client_id）。
    # 寫死固定值只有在 App 端真的需要認 id 時才做 —— 固定值會讓「重啟時新舊
    # 行程重疊」變成 broker 層的互踢。
    client_id: Optional[str] = None

@dataclass
class ModelCfg:
    """AI Model and Text Configuration"""
    object_det: str
    ocr_det: str
    ocr_cls: str
    ocr_rec: str
    text: str
    # 物件偵測模型的輸入尺寸 (寬, 高)，要跟 .dla 轉檔時的尺寸一樣。
    # 廠商的 AI.RTMDET 只有 run()、查不到模型的輸入形狀，所以寫在 config.yaml
    # （runtime.model.object_det_input_size）；不寫 = 448，跟以前寫死的一樣
    object_det_input_wh: Tuple[int, int] = (448, 448)
    # 縮圖後的補邊方式（runtime.model.object_det_pad）：center = 置中、兩側平均補，
    # top_left = 貼左上、往右下補。要跟訓練時一樣；不寫 = center，跟以前寫死的一樣
    object_det_pad: str = "center"

@dataclass
class CameraCfg:
    """Camera Source Configuration"""
    source: Any
    width: int
    height: int
    device: str  # 'aravis' or 'hik'


@dataclass
class DepthCamCfg:
    """
    Detph Camera Source Configuration

    現場不一定會接深度相機(目前只是先驗證硬體可行),而且驗證完要能關掉,
    不能叫客人去拔插頭 —— 所以開關放在設定檔的 depth_camera.enable。
    舊設定檔沒有這個欄位時維持原本行為(照樣嘗試啟動,沒插相機就自己
    退回 enable=False)。
    """
    cfg: dict

    @property
    def enable(self) -> bool:
        return bool(self.cfg.get("enable", True))


@dataclass
class StreamCfg:
    """Output Stream Configuration"""
    port: int
    stream_size: list

@dataclass
class RuntimeCfg:
    """Runtime configurations including model, camera, and stream"""
    model: ModelCfg
    camera: CameraCfg
    depth_cam: DepthCamCfg
    stream: StreamCfg

@dataclass
class ThresholdsCfg:
    """Thresholds for AI inference and object assignment"""
    ai_conf: float
    ai_iou: float

@dataclass
class PlacementCfg:
    """Geometric validation rules"""
    roi_strink: float
    iou_assign: float
    iou_candidate: float
    drift_iou_thresh: float

@dataclass
class StabilityCfg:
    """Configuration for temporal stability checks"""
    n_settle_frame: int    
    k_container_fail: int
    k_container_new: int
    tray_missing_frame: int
    sticker_missing_frame: int
    ticket_leave_frame: int
    # 靜止判定：相鄰兩幀中心位移超過框短邊的這個比例，就算還在動、穩定幀數歸零。
    # 0 = 關閉（只要偵測對得上就累積，舊行為）。不寫也可以。
    still_shift_ratio: float = 0.0
    # 貼紙（含醬料包）的穩定幀門檻，跟傳票的 n_settle_frame 分開：現場傳票通常早就解析完，
    # 貼紙卻常常出現不到一秒就被打包，貼紙要搶時間、傳票寧可多等幾幀拍清楚。
    # 0 = 跟 n_settle_frame 一樣（舊行為）。不寫也可以。
    sticker_settle_frame: int = 0
    # 錯誤品項確認：同一張貼紙連續這麼多次 OCR 都沒比對成功（讀到不在訂單內的品名，
    # 或讀不出菜名）才成立、才通知前端。用來擋畫面模糊/遮擋時一時看錯字造成的 NGtoOK。
    # 0 = 關閉（第一次判錯就成立、讀不出字不通知，舊行為）。不寫也可以。
    wrong_item_confirm: int = 0
    # 強證據一次成立：讀到不在訂單內的品名，且比對分數 >= strong_score、rec 信心 >= strong_conf，
    # 不必等滿 wrong_item_confirm 次。0 = 關閉。
    wrong_item_strong_score: float = 0.0
    wrong_item_strong_conf: float = 0.9

@dataclass
class ClassInfo:
    """Holds the ID and name for a single class from classes.yaml"""
    id: int
    name: str  

@dataclass
class MappingCasesCfg:
    """大傳票（order_ticket）組合品項拆分規則：當 OCR 辨識到此品項名稱時，展開為子品項清單"""
    name: str
    sub_items: List[str]


@dataclass
class SmallOrderTicketCfg:
    """小傳票（small_order_ticket）POS 代碼與品名、貼紙對應規則"""
    pos_code: str
    name: str
    sub_items: List[str]


def format_pos_code_str(raw_pos: Any) -> Optional[str]:
    """將原始 POS 代碼正規化為固定 4 碼字串（如 '00001007' -> '1007'、'00000107' -> '0107'）。"""
    if raw_pos is None:
        return None
    import unicodedata
    s = unicodedata.normalize("NFKC", str(raw_pos)).strip()
    if not s:
        return None
    digits = "".join(ch for ch in s if ch.isdigit())
    if not digits:
        return None
    stripped = digits.lstrip("0")
    if len(digits) >= 4:
        return digits[-4:]
    return stripped.zfill(4)[-4:] if stripped else None


# menus_mapping.yaml 的頂層區塊名稱就是偵測器的類別名稱（classes.yaml 的 name），
# 跟程式其他地方一樣用名稱對應，不用類別 id：id 是模型的輸出順序，各品牌的 classes.yaml 不一樣
# （suzumo 的 id 1 是 ginger），寫死 id 換模型或換品牌時會悄悄對到別的類別。
ORDER_TICKET_MENU_KEY = "order_ticket"
SMALL_ORDER_TICKET_MENU_KEY = "small_order_ticket"


def load_order_ticket_menu(raw_yaml: Optional[dict]) -> List[MappingCasesCfg]:
    """讀 menus_mapping.yaml 的 order_ticket 區塊（大傳票菜名 → 貼紙）。缺這個區塊就報錯。"""
    rows = raw_yaml.get(ORDER_TICKET_MENU_KEY) if isinstance(raw_yaml, dict) else None
    if not isinstance(rows, list):
        raise ValueError(f"menus_mapping.yaml '{ORDER_TICKET_MENU_KEY}' must be a list")
    return [
        MappingCasesCfg(
            name=str(mc["name"]),
            sub_items=[str(s) for s in (mc.get("sub_items") or [])],
        )
        for mc in rows
        if isinstance(mc, dict) and "name" in mc
    ]


def load_small_order_ticket_menu(raw_yaml: Optional[dict]) -> List[SmallOrderTicketCfg]:
    """讀 menus_mapping.yaml 的 small_order_ticket 區塊（小傳票 POS 對照）。沒有這個區塊 = 空清單。"""
    rows = (raw_yaml.get(SMALL_ORDER_TICKET_MENU_KEY) if isinstance(raw_yaml, dict) else None) or []
    if not isinstance(rows, list):
        return []
    out: List[SmallOrderTicketCfg] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        pos_code = format_pos_code_str(row.get("pos_code"))
        name = str(row.get("name") or "").strip()
        if not pos_code or not name:
            continue
        sub_items = [str(s).strip() for s in (row.get("sub_items") or []) if str(s).strip()]
        out.append(SmallOrderTicketCfg(pos_code=pos_code, name=name, sub_items=sub_items))
    return out

@dataclass
class AutoRoiCfg:
    """
    單一 ROI 的自動校正參數 (該 ROI 的 source == "auto" 時才會用到)。

    做法:開機後在主迴圈裡盯 class_name 這個類別的偵測框,同一個物件連續
    confirm_frames 幀都穩定(幀間 IoU >= stable_iou)就定案,取它旋轉框的
    「外接正矩形」再向外擴 padding_ratio,寫進這個 ROI 的 points。

    class_name 刻意做成設定項而不是寫死 ticket_mat:判斷訂單結束用的實體
    標記以後可能會換(換成別的墊子、托盤、或另一個新類別),換的時候只要改
    設定檔,不用改程式。只要是偵測器認得的類別(classes.yaml 裡有的)都能用。

    刻意用正矩形而不是旋轉框:現場慣例是把 ROI 拉得比物件大一點、方向水平,
    留一點操作彈性,而不是貼著物件的斜邊。

    只在啟動時跑一次(定案或 timeout_frames 逾時就停),不會一直改 ROI;
    要重跑就發 MQTT cmd/preset_roi {"action": "auto", "name": "<roi 名稱>"}。
    """
    class_name: str = "ticket_mat"  # 拿哪個偵測類別的框當 ROI 基準
    padding_ratio: float = 0.12     # 以該物件 bbox 寬高為基準向外擴張的比例
    confirm_frames: int = 15        # 連續幾幀穩定才定案
    stable_iou: float = 0.9         # 幀間 IoU 門檻,判斷是不是同一個物件
    timeout_frames: int = 600       # 這麼多幀還沒定案就放棄,沿用設定檔原本的 points (<=0 代表不逾時)
    persist: bool = True            # 定案後是否寫回 config.yaml (讓 App 下次載入就看到現值)


@dataclass
class RoiCfg:
    """
    單一 ROI 區域的定義:四個角點的多邊形(可以是旋轉矩形),
    座標格式跟專案既有的 PolygonXYXY 一致(4 點攤平成 8 個數字),
    這樣可以直接餵給 geometry.py 裡的 iou_poly_poly / is_center_in_polygon 等工具,
    不需要為 ROI 另外寫一套幾何運算。
    """
    name: str
    # [[x1,y1],[x2,y2],[x3,y3],[x4,y4]] = 左上/右上/右下/左下,
    # 座標系 = runtime.camera.width/height 的取像解析度 (跟 App 溝通好的約定)
    points: List[List[float]]
    # 顯示顏色,跟 App 約定為 RGB [r,g,b] 0~255 (App 直接唯讀載入這個區塊)。
    # cv2 畫圖要的是 BGR,所以繪圖端請用 to_bgr(),不要直接拿 color 去畫。
    color: Optional[List[int]] = None
    # "manual" = 直接用上面的 points (人工填的,或 App 用 cmd/preset_roi 設定的)
    # "auto"   = 開機時依 auto.class_name 這個類別的偵測框自動算出 points
    # 放在每個 ROI 底下而不是 preset_roi 那一層,是因為每個 ROI 的來源本來就
    # 可以各自不同(ticket_roi 自動、packing_roi 人工),而且 App 只會送
    # name/points/color,它沒送到的 key 留在原地不受影響(見 save_preset_roi)。
    source: str = "manual"
    auto: AutoRoiCfg = field(default_factory=AutoRoiCfg)

    def to_polygon_xyxy(self) -> Tuple[float, ...]:
        """攤平成 (x1,y1,x2,y2,x3,y3,x4,y4) 供 geometry 工具直接使用"""
        flat: List[float] = []
        for pt in self.points:
            flat.extend([float(pt[0]), float(pt[1])])
        return tuple(flat)

    def to_bgr(self, default: Tuple[int, int, int] = (0, 255, 255)) -> Tuple[int, int, int]:
        """把設定檔裡的 RGB 轉成 cv2 要的 BGR;沒設定就用呼叫端給的預設色"""
        if not self.color or len(self.color) != 3:
            return default
        r, g, b = (int(c) for c in self.color)
        return (b, g, r)


@dataclass
class PresetRoiCfg:
    """
    preset_roi 模式專用的 ROI 集合。

    目前只有 ticket_roi 會影響訂單生命週期判斷(訂單是否進入/離開這個
    區域,決定要不要開始處理、要不要視為完成/結束)。其餘 ROI(辨識物件
    區域、餐品打包區域...)先預留欄位,之後要串接對應行為時,直接在
    PresetRoiTracker / TrayStateMachine 裡讀取對應欄位即可,不需要再
    回頭改這裡的結構或 load_config 的解析邏輯。
    """
    ticket_roi: RoiCfg
    object_roi: Optional[RoiCfg] = None    # 預留:辨識物件的偵測/篩選區域
    packing_roi: Optional[RoiCfg] = None   # 預留:餐品打包完成區域

    # 可被 App (cmd/preset_roi) 或自動校正改寫的 ROI 欄位名稱。
    # 新增 ROI 欄位時，把名字加到這裡就會自動被指令與存檔流程支援。
    ROI_FIELDS = ("ticket_roi", "object_roi", "packing_roi")

@dataclass
class CameraXmlCfg:
    """
    cmd/camera_xml（除錯用）匯出相機參數快照的資料夾。
    檔名固定 camera_features_<YYYYMMDD>.xml，同一天後存的蓋掉前面的，不同日期的舊檔不清。
    整段可以不寫，不寫 = 用預設值 —— 機器上的 config.yaml（執行期會被改寫，算狀態）因此不需要為這個功能改動。
    刻意放在 csv_log.root_dir（/mnt/reserved/record/stream）之外：那底下的日期資料夾每天會被 rclone move 搬走。
    """
    root_dir: str = "/mnt/reserved/camera_params"


@dataclass
class CsvLogCfg:
    """
    訂單 CSV log 的落地位置與切檔規則。

    root_dir 刻意跟 app.py 的 self.save_dir (錄影基準路徑) 指同一個地方,
    這樣 CSV 會跟當天的影片放在同一個日期資料夾底下:
        <root_dir>/<YYYYMMDD>/<folder>/<YYYYMMDD>_<機器ID後4碼>.csv

    max_video_size: 單一份 CSV 所對應的所有影片大小上限,支援 "1GB" / "900MB"
                    這類字串或純位元組數字。留 null 代表不限制 (維持單一檔)。
    """
    root_dir: str = "/mnt/reserved/record/stream"
    folder: str = "csv_logs"
    video_category: str = "event"
    max_video_size: Optional[Any] = None


@dataclass
class DlaGuardCfg:
    """DLA 模型載入失敗時的處置（見 utils/dla_guard.py 的完整說明）。

    現場遇過開機時 APU 沒起來、DLA 模型載不進去，而且不重開機不會恢復；
    但「路徑設錯 / 檔案不存在 / 模型檔壞掉」重開一百次也沒用，所以守衛會
    先體檢檔案，只有「檔案正常卻載入失敗」才重開機。

    這一段在 config.yaml 裡可以完全不寫 —— 全部欄位都有預設值，機器上的
    config.yaml（執行期會被相機參數覆寫，算狀態）因此不需要為這個功能改動。

    enabled:          false 可完全停用自動重開，只留 log。
    max_reboots:      連續重開上限，超過就不再重開、留給人工處理。
                      任何一次全部模型載入成功就會歸零。
    delay_sec:        決定重開後、真正下指令前等幾秒（留給人 SSH 進來攔）。
    reset_after_sec:  上次重開距今超過這麼久就把計數視為過期、歸零。
    """
    enabled: bool = True
    max_reboots: int = 2
    delay_sec: int = 10
    reset_after_sec: int = 6 * 3600


@dataclass
class OrderGuardCfg:
    """訂單層級的防護機制。

    跟 dla_guard 一樣整段可以不寫，全部欄位都有預設值 —— 機器上的
    config.yaml（執行期會被改寫，算狀態）因此不需要為這個功能改動。

    timeout_sec:   一筆訂單從傳票確認（TICKET_READY）起最多進行幾秒，超過就
                   照一般收尾寫 CSV、重置、停錄影。preset_roi 模式唯一的正常出口
                   是護貝板重新露出，作業員一直沒露出時訂單永遠不會結束，之後
                   放進來的傳票全部會被當成同一筆而遺失。0 = 關閉。
    max_item_qty:  傳票上任一品項數量超過這個值就視為 OCR 讀錯，整張傳票作廢、
                   重新偵測。0 = 關閉。
    ticket_max_attempts: 一張大傳票連續讀幾次都沒讀出有效內容（沒品項 / 內容異常 / 候選票單號
                   對不上）就先放下、換 ROI 內別張（logic/readers/paper_retry.py）。最小 1。
                   小傳票是 stub_ticket.yaml 的 max_attempts，刻意分開設。
    retry_moved_ratio: 放下的傳票（大小都算）被挪動、中心離開放下時的位置超過框短邊的
                   這個比例，就再讀一次。
    """
    timeout_sec: float = 600.0
    max_item_qty: int = 20
    ticket_max_attempts: int = 2
    retry_moved_ratio: float = 0.2


@dataclass
class OrderPhotoCfg:
    """每筆訂單的照片組（manager/order_photo.py）：客戶不用看影片就能看到每一單。

    整段可以不寫，不寫 = 關閉 —— 機器上的 config.yaml（執行期會被改寫，算狀態）
    不需要為這個功能改動。

    enabled:        存兩張原始高清全幀到 full_screen/（凌晨跟其他高清圖一起上傳）：
                    傳票確認（TICKET_READY）當下 <時間>_No<單號>-start.jpg、
                    最終狀態那一刻 <時間>_No<單號>-final-<OK|NG|NGtoOK>.jpg
                    （OK / NGtoOK = 完成後 completed_delay_ms；NG = 收尾當下）。
    ui_screenshot:  拍最終照時同時請 App 截一張 UI 畫面（ocr/v1/app/cmd/screenshot，帶
                    {"order_number", "start_time"}（= CSV 的 start_time），單號空的送 {}；App 自己存檔，
                    並上傳到 Dashboard 該筆訂單的相簿）。App 版本不支援時這個指令沒人收，不影響辨識。
    completed_delay_ms: 訂單完成（TRAY_COMPLETED）後等幾毫秒才拍。App 收到狀態要一點時間重畫，
                    馬上截會截到切換中的畫面（2026-11-09 實測 0 ms 截到「OK」但底色還是紅的）。
    hold_events_ms: NG 收尾時送出截圖指令後，重置事件（TRAY_RESET / WAITING_TICKET /
                    TRAY_REMOVED）延後幾毫秒才發，讓 App 先截到最終狀態、再清畫面。
                    App 收到指令約 40 ms 就截圖（2026-11-09 實驗機實測）。0 = 不延後。
    wrong_item_screenshot: 錯誤品項的最高張數（Tray.wrong_counts，CSV 的 wrong_item）往上加時，
                    也請 App 截一次 UI（App 這時跳錯誤 pop-up）。只截 UI、不另存高清（錯誤貼紙送 OCR
                    那一幀已經存成 _sticker.jpg）。同一張貼紙遮住再出現、移動不會加，所以不會重複截；
                    Unknown 不算。要 ui_screenshot 也開才有作用。
    wrong_item_delay_ms: 錯誤品項成立後等幾毫秒才截（App 收到 WRONG_ITEM_DETECTED 要時間跳出 pop-up）。
                    期間同一筆訂單又有錯誤品項增加，併成同一張。
    hd_to_album:    開始 / 最終兩張高清圖存好後送 ocr/v1/app/cmd/order_image（檔案路徑 + 單號 + start_time），
                    請 App 傳進 Dashboard 該筆訂單的相簿（上傳 API v1.4.0 §8）。不受 ui_screenshot 影響。
                    單號是空的不送。凌晨 aibox_uploader 照樣上傳 full_screen/，App 只讀不刪。舊版 App 會忽略這個指令。
    max_ui_screenshots: 一筆訂單最多請 App 截幾張 UI（錯誤品項 + 最終加起來）。最後 1 張保留給最終判斷，
                    所以錯誤品項最多截 max_ui_screenshots - 1 張（預設 11 = 錯 10 次 + 最終 1 張）。
                    0 = 不限。高清圖（開始 / 最終）不受這個限制。
    """
    enabled: bool = False
    ui_screenshot: bool = True
    completed_delay_ms: int = 500
    hold_events_ms: int = 300
    wrong_item_screenshot: bool = True
    wrong_item_delay_ms: int = 500
    max_ui_screenshots: int = 11
    hd_to_album: bool = True


@dataclass
class FrameGateCfg:
    """一個偵測類別送 OCR 的影像門檻（logic/frame_quality.py）。0 = 不擋。

    min_sharpness:   清晰度（縮放後灰階的 Laplacian 變異數）低於這個值算模糊
    max_overexposed: 過曝像素（灰階 >= overexposed_level）佔裁切圖的比例超過這個值就淘汰（0.05 = 5%）
    """
    min_sharpness: float = 0.0
    max_overexposed: float = 0.0


@dataclass
class FrameQualityCfg:
    """送 OCR 前挑最清楚的一幀（logic/frame_quality.py）。整段不寫 = 關閉（照舊送第 N 幀）。

    物件穩定累積期間每幀都打分（先看過曝、再看清晰度），到穩定幀數時送整段穩定期間
    分數最高的那幀；那幀沒過門檻就不送、繼續等，之後第一張過門檻的就送；等超過
    timeout_sec 還是沒有，照樣送最好的那幀並寫 WARNING —— 對焦跑掉、固定反光這種
    「一直都糊」的狀況不能讓訂單默默卡住。

    timeout_sec:       到穩定幀數後最多等多久（秒）就保底送出
    score_scale:       打分前先把框的區域縮小到這個比例（省時間）。只影響打分，送 OCR 的照舊全尺寸
    overexposed_level: 灰階 >= 這個值算過曝像素
    classes:           各偵測類別（用類別名稱）的門檻；沒列的類別只挑最好的那幀、不擋
    """
    enabled: bool = False
    timeout_sec: float = 2.0
    score_scale: float = 0.5
    overexposed_level: int = 250
    classes: Dict[str, FrameGateCfg] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, raw: Optional[dict]) -> "FrameQualityCfg":
        raw = raw or {}
        classes = {}
        for name, g in (raw.get("classes") or {}).items():
            g = g or {}
            classes[str(name)] = FrameGateCfg(
                min_sharpness=max(0.0, float(g.get("min_sharpness", 0) or 0)),
                max_overexposed=max(0.0, float(g.get("max_overexposed", 0) or 0)),
            )
        return cls(
            enabled=bool(raw.get("enabled", cls.enabled)),
            timeout_sec=max(0.0, float(raw.get("timeout_sec", cls.timeout_sec))),
            score_scale=min(1.0, max(0.1, float(raw.get("score_scale", cls.score_scale)))),
            overexposed_level=min(255, max(1, int(raw.get("overexposed_level", cls.overexposed_level)))),
            classes=classes,
        )

    def gate(self, cls_name: str) -> FrameGateCfg:
        return self.classes.get(cls_name) or FrameGateCfg()


@dataclass
class CloudUploadCfg:
    """每日上傳到雲端（Dashboard + S3），接口是同仁的 aibox_uploader/。

    跟 dla_guard 一樣整段可以不寫，不寫就是關閉 —— 機器上的 config.yaml
    （執行期會被改寫，算狀態）因此不需要為這個功能改動。

    金鑰與伺服器憑證**不在這裡**，也不在版控裡：由人工放到
    /etc/yoshinoya_ai/cloud_upload.env，由 manager/cloud_uploader.py 自己讀取
    （見 docs/cloud_upload.md）。

    enabled:     false = 完全不碰上傳模組。
    at:          每天幾點上傳「昨天」的資料（本機時間，HH:MM）。
    window_min:  上傳時段長度。到 at + window_min 一律中止，因為之後
                 crontab 的 rclone 會把同一批資料夾搬去 OneDrive。
    store_code:  店代號；留空 = hostname 後 4 碼，跟 CsvWriter 的檔名一致。
    folders:     要上傳的媒體子資料夾（<root_dir>/<YYYYMMDD>/<folder>/）。
    module_dir:  上傳模組的位置，相對於專案根目錄。
    retry_sec:   開機時伺服器連不上，隔多久重試一次。
    """
    enabled: bool = False
    at: str = "01:00"
    window_min: int = 120
    store_code: str = ""
    folders: List[str] = field(default_factory=lambda: ["event"])
    module_dir: str = "aibox_uploader"
    retry_sec: int = 300


@dataclass
class RealtimeOrderCfg:
    """即時訂單上傳：收單時把寫進 CSV 的同一列發到 MQTT events/order_closed，
    由 App 即時送上 Dashboard。晚上的 CSV 上傳照舊，同一筆的 start_time 一樣，
    Dashboard 用 店代號 + 單號 + start_time 認成同一筆訂單。

    跟 cloud_upload 一樣整段可以不寫，不寫 = 關閉（只寫 CSV）。

    enabled: false = 不發 order_closed。
    """
    enabled: bool = False


@dataclass
class DebugSheetCfg:
    """訂單除錯總覽圖（utils/debug_sheet.py）。

    一筆訂單收尾時，把這筆訂單看過的傳票 / 貼紙 / 醬料包的裁切圖、OCR det 框、
    rec 文字、模糊比對結果、menus_mapping 對應名稱與 OK/NG 判定，全部排進
    一張 canvas_w x canvas_h 的圖，存在 <root_dir>/<YYYYMMDD>/<folder>/。
    跟 dla_guard 一樣整段可以不寫，全部欄位都有預設值。

    enabled:        false = 完全不收集、不渲染。
    mode:           "all" = 每筆訂單都出圖；"ng_only" = 只有最後不是 OK 的訂單
                    （NG / NGtoOK）或有錯誤品項、缺品項才出圖，省磁碟。
    root_dir:       留空 = 沿用 csv_log.root_dir，圖片會跟當天的影片放在同一個日期資料夾。
    folder:         日期資料夾底下的子資料夾名稱。
    canvas_w/h:     輸出圖尺寸，預設 4024 x 3036。版面先照 4024 寬排好再縮放到這個尺寸（改小只讓字與檔案變小，
                    不會讓渲染變快），建議長寬比維持 4:3。
    jpeg_quality:   JPEG 品質。
    save_json:      同名 .json 一併存（結構化的判定資料，方便 grep / 重新繪圖）。
    font_path:      日文字型，留空 = 專案內的 tasks/ocr/NotoSansJP-Bold.otf。
    max_entries:    單筆訂單最多保留幾筆 OCR 紀錄的裁切圖（超過就丟最舊的貼紙裁切圖，文字紀錄保留）。
    crop_max_side:  背景出圖前先把裁切圖縮到最長邊不超過這個值（主迴圈只複製、不縮圖，縮圖不佔辨識時間）。
    tiles_per_page: 每張圖最多放幾格貼紙 / 醬料包（一格 = 一個追蹤物件；NG 後被 OK 蓋住會拆成兩格）。
                    放不下的往下一張圖放，不丟掉；有問題的（NG / 疑似 / Unknown）排在最前面。
    max_pages:      一筆訂單最多輸出幾張圖，防止極端訂單吃光磁碟與 CPU。超過的格子只留在 .json。
                    範圍 1~99（頁碼固定 2 碼 _p01~_p99），設超過 99 會在載入設定時直接報錯。
    slow_record_ms: 主迴圈裡單次「記錄」超過幾毫秒就記 WARNING（這部分會直接拖慢辨識）。
    slow_render_s:  背景一張圖（渲染 + 編碼 + 寫檔）超過幾秒就記 WARNING。
    每張圖輸出時都會有一行 [debug_sheet][timing]，分開列出主迴圈與背景各花多久。
    """
    enabled: bool = True
    mode: str = "all"
    root_dir: str = ""
    folder: str = "debug_sheet"
    canvas_w: int = 4024
    canvas_h: int = 3036
    jpeg_quality: int = 85
    save_json: bool = True
    font_path: str = ""
    max_entries: int = 80
    crop_max_side: int = 1600
    tiles_per_page: int = 24
    max_pages: int = 4
    slow_record_ms: float = 50.0
    slow_render_s: float = 5.0


@dataclass
class OcrRecSaveCfg:
    """每筆訂單另存「rec 實際讀的每個框小圖」，最終辨識結果畫在小圖上（utils/ocr_rec_writer.py）。

    存到 <save_dir>/<日期>/ocr_rec/<訂單>/。跟 debug_sheet 一樣，整段可以不寫，全部欄位都有預設值。

    enabled:        false = 不存（OCR 引擎也不會把小圖帶回主迴圈）。
    max_per_order:  每筆訂單最多存幾張，超過就不再存並警告一次（貼紙被反覆重讀時量會很大）。
    max_queue:      背景佇列上限（單位：一次 OCR）；滿了整筆丟棄並警告，不拖慢辨識。
    font_path:      日文字型，留空 = 專案內的 tasks/ocr/NotoSansJP-Bold.otf（跟 debug_sheet 同一個）。

    預設關閉（2026-11-16）：這是除錯用的，一筆訂單可能存幾百張。現場的 config.yaml 是狀態、部署不會覆蓋，
    預設開的話沒寫這一段的機台一更新程式就開始存。要用時在 config.yaml 寫 enabled: true。
    """
    enabled: bool = False
    max_per_order: int = 3000
    max_queue: int = 400
    font_path: str = ""


@dataclass
class FrameLabelCfg:
    """全幀的 mmrotate 偵測標籤檔（utils/frame_labeler.py）。

    每存一張 full_screen 全幀，在同一個資料夾輸出同檔名的 .json（X-AnyLabeling 格式），內容是這一幀
    mmrotate 偵測到的每個物件（rotation 框、類別名、信心）。不含 OCR 結果。
    跟 debug_sheet 一樣，整段可以不寫，全部欄位都有預設值。

    enabled:         false = 不輸出。
    image_wait_sec:  標籤要等全幀寫成檔才寫（沒有圖的 JSON 沒用）。全幀由另一條執行緒寫，最多等這麼久；
                     等不到（寫檔佇列丟棄 / 寫檔失敗）就不寫這份標籤。
    max_queue:       背景佇列上限；滿了丟棄並警告，不拖慢辨識。
    """
    enabled: bool = True
    image_wait_sec: float = 10.0
    max_queue: int = 200


def _parse_hhmm(value, default: str) -> str:
    """YAML 1.1 會把沒加引號的 1:00 / 10:30 當成 60 進位整數（= 60 / 630），這裡轉回 HH:MM。
    （有前導零的 01:00 不會被轉，本來就是字串。）"""
    if value is None:
        return default
    if isinstance(value, int):
        hhmm = f"{value // 60:02d}:{value % 60:02d}"
        # 舊版 loader 一讀一寫留下的值（10:23 -> 623）。換算結果正確，但檔案沒人看得懂
        logger.warning(f"[config] 時間設定是數字 {value}，視為 {hhmm}；請在 config.yaml 改寫成 '{hhmm}'")
        return hhmm
    return str(value).strip()


@dataclass
class CameraParmCfg:
    """Camera parameters"""
    GainAuto: str
    Gain: float
    ExposureAuto: str
    ExposureTime: float
    BalanceWhiteAuto: str

@dataclass
class Config:
    """Main configuration object aggregating all settings"""
    mqtt: MqttCfg
    runtime: RuntimeCfg
    thresholds: ThresholdsCfg
    placement: PlacementCfg
    stability: StabilityCfg
    camera_params: CameraParmCfg
    bright_ctrl: dict
    classes: List[ClassInfo]
    menus_ticket: List[str]
    menus_sticker: List[str]
    menus_mapping: List[MappingCasesCfg]
    small_order_ticket: List[SmallOrderTicketCfg] = field(default_factory=list)
    csv_log: CsvLogCfg = field(default_factory=CsvLogCfg)
    camera_xml: CameraXmlCfg = field(default_factory=CameraXmlCfg)
    dla_guard: DlaGuardCfg = field(default_factory=DlaGuardCfg)
    order_guard: OrderGuardCfg = field(default_factory=OrderGuardCfg)
    cloud_upload: CloudUploadCfg = field(default_factory=CloudUploadCfg)
    realtime_order: RealtimeOrderCfg = field(default_factory=RealtimeOrderCfg)
    debug_sheet: DebugSheetCfg = field(default_factory=DebugSheetCfg)
    frame_label: FrameLabelCfg = field(default_factory=FrameLabelCfg)
    ocr_rec_save: OcrRecSaveCfg = field(default_factory=OcrRecSaveCfg)
    order_photo: OrderPhotoCfg = field(default_factory=OrderPhotoCfg)
    frame_quality: FrameQualityCfg = field(default_factory=FrameQualityCfg)
    # 該部署「真正會出現」的詞彙。與 menus_ticket/menus_sticker 分開，
    # 因為後者來自 menus_mapping.yaml（吉野家 1235 筆），拿來當小場景的
    # 模糊比對候選會大量錯配。留空則退回舊行為。
    vocab_ticket: List[str] = field(default_factory=list)
    vocab_sticker: List[str] = field(default_factory=list)
    # "tray": 原本綁 tray 盤的狀態機; "single": 單一訂單、不需要 tray 盤的狀態機
    mode: str = "tray"
    preset_roi: Optional[PresetRoiCfg] = None   # 新增:僅 mode == "preset_roi" 時才會有值
    ocr_routes: Dict[str, str] = field(default_factory=dict)
    ticket_parser: str = "table"
    # 吉野家大傳票（ticket_parser: legacy）的 CV 輔助：用表格框線 / 方框決定版面，det 漏框時用 CV 框補讀。
    # 實驗中，預設關閉；找不到表格時自動退回原本的解析。見 logic/yoshinoya/ticket_cv_assist.py
    ticket_cv_assist: bool = False
    object_class_items: Dict[str, str] = field(default_factory=dict)
    # 傳票名稱 -> 多個貼紙組合變體（同名多列的來源，見 load_config 的說明）。
    # 值一定是 List[List[str]]：即使只有一個變體也包一層，呼叫端不需要分岔。
    menu_variants: Dict[str, List[List[str]]] = field(default_factory=dict)
    # 菜名等價層。menus_ticket / menus_sticker 已經是這兩個索引產出的代表菜名，
    # 但比對時還需要索引本身（把 OCR 讀到的任意寫法折到代表菜名）。
    ticket_index: Optional["MenuIndex"] = None
    sticker_index: Optional["MenuIndex"] = None
    # menu_aliases.yaml 的 distinct 台帳：人工判定「這兩個寫法不是同一道菜」。
    # 除了阻止等價層合併，也用來否決狀態機「同名多變體 -> 自動視為異寫」的
    # 推論（見 OrderRequirements.expand_parsed_items）。
    menu_distinct: List[List[str]] = field(default_factory=list)
    # 傳票修飾列台帳（menu_modifiers.yaml + 共用的 ja_ticket_grammar.yaml）。
    # 認出「変更しじみ汁」這種「改上一列」的列，並把被換掉的槽位從套餐的
    # 需求裡扣掉。沒有 menu_modifiers.yaml 的品牌會拿到一份空知識，
    # 狀態機所有相關流程都是 no-op。
    modifier_knowledge: Optional["ModifierKnowledge"] = None

# ---------- Configuration Loader ----------

def _resolve(base: Path, p: str | None) -> str | None:
    """Resolves a path relative to the base directory if it's not absolute."""
    return str((base / p).resolve())

def _parse_input_wh(raw, default: Tuple[int, int] = (448, 448)) -> Tuple[int, int]:
    """object_det_input_size：一個數字 = 正方形，或 [寬, 高]。不寫 = default。
    要是 32（最大 stride）的倍數，否則 anchor 格點對不上模型輸出。"""
    if raw is None:
        return default
    if isinstance(raw, (int, float)):
        wh = (int(raw), int(raw))
    elif isinstance(raw, (list, tuple)) and len(raw) == 2:
        wh = (int(raw[0]), int(raw[1]))
    else:
        raise ValueError(f"runtime.model.object_det_input_size 要寫一個數字或 [寬, 高]，現在是 {raw!r}")
    if any(v <= 0 or v % 32 for v in wh):
        raise ValueError(f"runtime.model.object_det_input_size={list(wh)} 要是 32 的正整數倍")
    return wh

def _parse_pad_mode(raw, default: str = "center") -> str:
    """object_det_pad：center / top_left，不寫 = default。打錯字直接報錯，不默默用預設"""
    # 跟 mmr_engine.PAD_MODES 同一組值；不 import 它，因為 mmr_engine 會載只有 aarch64 才有的 AI 原生模組，
    # 而 config 在 Windows 上的工具也會讀
    pad_modes = ("center", "top_left")
    if raw is None:
        return default
    mode = str(raw).strip()
    if mode not in pad_modes:
        raise ValueError(f"runtime.model.object_det_pad 只能是 {list(pad_modes)}，現在是 {raw!r}")
    return mode

def _load_vocab_file(base_dir: str, rel_path) -> List[str]:
    """讀取部署詞彙檔（一行一詞）。找不到檔案時回傳空 list 並警告。"""
    if not rel_path:
        return []
    path = rel_path if os.path.isabs(rel_path) else os.path.join(base_dir, rel_path)
    if not os.path.exists(path):
        logger.warning(f"[config] 詞彙檔不存在，忽略: {path}")
        return []
    words: List[str] = []
    with open(path, "r", encoding="utf-8-sig") as fh:
        for line in fh:
            w = line.strip()
            if w and not w.startswith("#"):
                words.append(w)
    return words


class ConfigYamlLoader(yaml.SafeLoader):
    """SafeLoader，但不做 YAML 1.1 的「六十進位」數字轉換。

    PyYAML 照 YAML 1.1 把沒加引號的 10:23 讀成整數 623（10×60+23）。
    config.yaml 在執行期會被「讀進來 → 整份寫回」（hikcam 存相機參數、
    preset_roi 自動校正），一讀一寫之後 cloud_upload.at 就從 10:23 變成 623，
    行為雖然沒錯（載入時會換算回來），但檔案裡的值沒人看得懂。
    拿掉這條規則後 10:23 維持字串，寫回時 safe_dump 會自動加上引號。
    其他數字（含 0x / 0o / 小數 / inf）照舊。
    """


_INT_TAG = "tag:yaml.org,2002:int"
_FLOAT_TAG = "tag:yaml.org,2002:float"
ConfigYamlLoader.yaml_implicit_resolvers = {
    first: [(tag, rx) for tag, rx in resolvers if tag not in (_INT_TAG, _FLOAT_TAG)]
    for first, resolvers in yaml.SafeLoader.yaml_implicit_resolvers.items()
}
# 與 PyYAML 內建的 int / float 規則相同，只少了 `(?::[0-5]?[0-9])+` 那一支
ConfigYamlLoader.add_implicit_resolver(
    _INT_TAG,
    re.compile(r"""^(?:[-+]?0b[0-1_]+
                |[-+]?0[0-7_]+
                |[-+]?(?:0|[1-9][0-9_]*)
                |[-+]?0x[0-9a-fA-F_]+)$""", re.X),
    list("-+0123456789"),
)
ConfigYamlLoader.add_implicit_resolver(
    _FLOAT_TAG,
    re.compile(r"""^(?:[-+]?(?:[0-9][0-9_]*)\.[0-9_]*(?:[eE][-+][0-9]+)?
                |\.[0-9][0-9_]*(?:[eE][-+][0-9]+)?
                |[-+]?\.(?:inf|Inf|INF)
                |\.(?:nan|NaN|NAN))$""", re.X),
    list("-+0123456789."),
)


def _load_yaml(path: str) -> dict:
    """Loads a YAML file and returns its content.（不做六十進位轉換，見 ConfigYamlLoader）"""
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.load(f, Loader=ConfigYamlLoader)
    return data

def load_config(config_path: str, overrides=None) -> Config:
    """
    Loads and parses all YAML configuration files into a structured Config object.
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")

    base_dir = Path(config_path).resolve().parent
    from profile_config import merge_settings
    base = merge_settings(_load_yaml(config_path), overrides or {})
    parser = base.get("ticket_parser", "table")
    if parser not in {"table", "legacy"}:
        raise ValueError(f"Unknown ticket_parser: {parser}")

    try:
        # Load Classes
        inc = base["includes"]
        classes: List[ClassInfo] = []
        if inc["classes"]:
            classes_path = os.path.join(base_dir, inc["classes"])
            classes_yaml = _load_yaml(classes_path)
            classes_data = classes_yaml["classes"]
            for c in classes_data:
                classes.append(ClassInfo(
                    id=int(c["id"]),
                    name=str(c["name"])
                ))

        # Load Mapping Case Menus（order_ticket 大傳票、small_order_ticket 小傳票 POS 對照）
        mapping_cases: List[MappingCasesCfg] = []
        small_order_ticket_cases: List[SmallOrderTicketCfg] = []
        from logic.known_class_items import CLASS_TO_ITEM_NAME
        object_class_items = dict(CLASS_TO_ITEM_NAME)
        if inc["menus_mapping"]:
            mc_path = os.path.join(base_dir, inc["menus_mapping"])
            mc_yaml = _load_yaml(mc_path) or {}
            object_class_items = mc_yaml.get("object_class_items", object_class_items)
            mapping_cases = load_order_ticket_menu(mc_yaml)
            small_order_ticket_cases = load_small_order_ticket_menu(mc_yaml)
            if small_order_ticket_cases:
                logger.info(
                    f"[config] small_order_ticket "
                    f"載入 {len(small_order_ticket_cases)} 筆 POS 對照 ({mc_path})"
                )

        # menu_modifiers.yaml 對菜單的覆寫：不印貼紙的套餐（label_less_sets，客戶確認、以它為準）
        # 與客戶菜單還沒收錄的套餐（set_size_rows.extra_sets）。menus_mapping.yaml 是 xlsx 的
        # 忠實投影、不可手改，所以寫在那邊。要在建菜名索引之前套用，解析器才認得這些名字。
        from logic.text_utils import normalize_text as _norm_name
        from logic.ticket_modifiers import apply_set_overrides
        rows, extra_set_names = apply_set_overrides(
            [(mc.name, mc.sub_items) for mc in mapping_cases],
            _resolve(base_dir, inc.get("menu_modifiers") or "menu_modifiers.yaml"),
            normalize=lambda s: _norm_name(s, ignore_space=True),
        )
        mapping_cases = [MappingCasesCfg(name=n, sub_items=s) for n, s in rows]

        # ------------------------------------------------------------------
        # 菜名等價層（同菜異寫）
        # ------------------------------------------------------------------
        # 日文同一道菜可能寫成漢字或假名（唐揚げ / から揚げ），而
        # menus_mapping.yaml 只會收錄客戶 xlsx 裡的那一種寫法。這裡把整個
        # 菜名池折疊成「代表菜名」，比對與核對都改用代表菜名，貼紙印哪一種
        # 寫法都能命中。詳見 logic/menu_alias.py 的說明。
        #
        # 兩份知識檔都是選填，路徑可用 includes 覆寫；沒有檔案時退回
        # 「NFKC + 去符號 + 片假名折疊」，仍優於改動前。
        readings_path = _resolve(base_dir, inc.get("readings") or "../ja_readings.yaml")
        aliases_path = _resolve(base_dir, inc.get("menu_aliases") or "menu_aliases.yaml")
        alias_know = load_alias_knowledge(readings_path, aliases_path)

        # 池子刻意保留重複次數：代表菜名的挑選會用到出現頻率
        ticket_pool = [mc.name for mc in mapping_cases]
        sticker_pool = [sub for mc in mapping_cases for sub in mc.sub_items]

        ticket_index = build_menu_index(alias_know, "ticket", ticket_pool)
        # 貼紙側的顯示寫法優先跟傳票一致：作業員手上拿的是傳票
        sticker_index = build_menu_index(
            alias_know, "sticker", sticker_pool, prefer=ticket_pool
        )

        # 比對候選改用代表菜名（原本是 1106 / 381 筆各種寫法混在一起）
        menus_ticket: List[str] = list(ticket_index.canonical_names)
        menus_sticker: List[str] = list(sticker_index.canonical_names)

        # ------------------------------------------------------------------
        # 傳票名稱 -> 多個「貼紙組合」變體
        # ------------------------------------------------------------------
        # menus_mapping.yaml 允許同一個 name 出現多列（同一張傳票在不同 POS
        # 代碼下對到不同的貼紙組合，例如 4切牛ﾀﾝ 有 唐辛子 / たれ / 都沒有
        # 三個版本）。傳票上讀不到 POS 代碼，所以「到底是哪一版」是不可知的，
        # 只能把每一版都當成活著的假設，任一版被滿足就算完成。
        #
        # 舊版把這裡建成 Dict[str, List[str]]，同名後者覆蓋前者，28 組變體
        # 只有最後一列活下來 —— 這就是「傳票寫 から揚げ３個、店家貼紙印
        # 假名卻被判 WRONG_ITEM」的直接原因。
        menu_variants: Dict[str, List[List[str]]] = {}
        for mc in mapping_cases:
            key = ticket_index.canonical_or_self(mc.name)
            combo = [sticker_index.canonical_or_self(sub) for sub in mc.sub_items]
            combos = menu_variants.setdefault(key, [])
            # 同內容的重複列不必留兩份。空組合只收 menu_modifiers.yaml 補的套餐（本身不印貼紙）：其他品項
            # 沒寫 sub_items 時維持舊行為（退回「貼紙就是它自己」）
            if (combo or mc.name in extra_set_names) and combo not in combos:
                combos.append(combo)

        multi = {k: v for k, v in menu_variants.items() if len(v) > 1}
        if multi:
            logger.info(
                f"[config] 傳票名稱有多個貼紙組合變體: {len(multi)} 筆"
                f"（任一變體被滿足即算完成）"
            )

        # ------------------------------------------------------------------
        # 傳票修飾列（換湯 / 換飯…）
        # ------------------------------------------------------------------
        # 文法跨品牌共用（跟 ja_readings.yaml 同一層），軸台帳各品牌一份。
        # 兩份都是選填，缺檔就拿到空知識、整個功能停用。
        #
        # 台帳的 slots 照 xlsx 的寫法寫，這裡過 sticker_index 折成代表菜名，
        # 才跟 menu_variants 裡的 sub_items 對得起來。
        from logic.text_utils import normalize_text as _norm_text
        grammar_path = _resolve(base_dir, inc.get("ticket_grammar") or "../ja_ticket_grammar.yaml")
        modifiers_path = _resolve(base_dir, inc.get("menu_modifiers") or "menu_modifiers.yaml")
        modifier_knowledge = load_modifier_knowledge(
            grammar_path, modifiers_path,
            normalize=lambda s: _norm_text(s, ignore_space=True),
            canonical_sticker=sticker_index.canonical_or_self,
        )
        # 再從菜單自動補上「文法命中 + 貼紙帶変更標記」的修飾列。
        # 現場會為了新的傳票寫法（しじみ汁に変更…）往 menus_mapping.yaml 加列，
        # 要求每一筆都先人工登記等於保證遲早漏掉，而漏掉是靜默的。
        # 推導條件很嚴，詳見 ModifierKnowledge.derive_from_menu。
        if modifier_knowledge.axes:
            modifier_knowledge.derive_from_menu(menu_variants)
        # 持帰り列（玉子(持帰り) …）：外帶時跟套餐附的是同一張貼紙，扣掉套餐那一份。
        # 必須在 derive_from_menu 之後（見 ModifierKnowledge.derive_takeout_rows）。
        modifier_knowledge.derive_takeout_rows(menu_variants)

        # Load deployment vocabularies (optional).
        # 純文字檔，一行一個詞；支援 UTF-8 / UTF-8-BOM 與 CRLF。
        vocab_ticket = _load_vocab_file(base_dir, inc.get("vocab_ticket"))
        vocab_sticker = _load_vocab_file(base_dir, inc.get("vocab_sticker"))
        if vocab_ticket:
            logger.info(f"[config] vocab_ticket 載入 {len(vocab_ticket)} 筆: {vocab_ticket}")
        if vocab_sticker:
            logger.info(f"[config] vocab_sticker 載入 {len(vocab_sticker)} 筆: {vocab_sticker}")

        # Parse MQTT settings
        m = base["mqtt"]
        mqtt = MqttCfg(
            host=m["host"],
            port=int(m["port"]),
            base_topic=m["base_topic"],
            session=m["session"],
            client_id=m.get("client_id") or None,
        )

        # Parse Runtime settings
        rt = base["runtime"]
        model = rt["model"]
        camera = rt["camera"]
        stream = rt["stream"]

        object_det_path = model["object_det"]
        ocr_det_path = model["ocr_det"]
        ocr_cls_path = model["ocr_cls"]
        ocr_rec_path = model["ocr_rec"]
        text_path = model["text"]

        # depth camera setting
        depth_cam = base["depth_camera"]

        runtime = RuntimeCfg(
            model=ModelCfg(
                object_det=_resolve(base_dir, object_det_path),
                ocr_det=_resolve(base_dir, ocr_det_path),
                ocr_cls=_resolve(base_dir, ocr_cls_path),
                ocr_rec=_resolve(base_dir, ocr_rec_path),
                text=_resolve(base_dir, text_path),
                object_det_input_wh=_parse_input_wh(model.get("object_det_input_size")),
                object_det_pad=_parse_pad_mode(model.get("object_det_pad")),
            ),
            camera=CameraCfg(
                source=camera["source"],
                width=camera["width"],
                height=camera["height"],
                device=camera["device"]
            ),
            depth_cam=DepthCamCfg(depth_cam),
            stream=StreamCfg(port=int(stream["port"]), stream_size=stream["stream_size"])
        )

        # Thresholds
        thr = base["thresholds"]
        thresholds = ThresholdsCfg(
            ai_conf=float(thr["ai_conf"]),
            ai_iou=float(thr["ai_iou"])
        )

        # Placement
        pl = base["placement"]
        placement = PlacementCfg(
            roi_strink=float(pl["roi_strink"]),
            iou_assign=float(pl["iou_assign"]),
            iou_candidate = float(pl["iou_candidate"]),
            drift_iou_thresh=float(pl["drift_iou_thresh"]),
        )

        # Stability
        st = base["stability"]
        stability = StabilityCfg(
            n_settle_frame=int(st["n_settle_frame"]),
            k_container_fail=int(st["k_container_fail"]),
            k_container_new=int(st["k_container_new"]),
            tray_missing_frame=int(st["tray_missing_frame"]),
            sticker_missing_frame=int(st["sticker_missing_frame"]),
            ticket_leave_frame=int(st["ticket_leave_frame"]),
            still_shift_ratio=float(st.get("still_shift_ratio") or 0.0),
            sticker_settle_frame=int(st.get("sticker_settle_frame") or 0),
            wrong_item_confirm=int(st.get("wrong_item_confirm") or 0),
            wrong_item_strong_score=float(st.get("wrong_item_strong_score") or 0.0),
            wrong_item_strong_conf=float(st.get("wrong_item_strong_conf", 0.9) or 0.0),
        )

        # Mode: 決定要啟用哪一種狀態機 ("tray" | "single" | "preset_roi")
        # 舊的 config.yaml 沒有這個欄位也沒關係，預設當作 "tray"，行為完全不變。
        mode = str(base.get("mode", "tray")).strip().lower()
        if mode not in ("tray", "single", "preset_roi"):
            logger.warning(f"設定檔 mode 值不合法: '{mode}'，退回預設值 'tray'")
            mode = "tray"

        # Preset ROI(僅 preset_roi 模式需要;其餘模式底下若 yaml 有寫,仍會解析但不會被使用)
        preset_roi_cfg: Optional[PresetRoiCfg] = None
        if "preset_roi" in base:
            pr = base["preset_roi"]

            class_names = {c.name for c in classes}

            def _parse_auto(roi_name: str, auto_data: dict, source: str) -> Tuple[AutoRoiCfg, str]:
                """
                解析單一 ROI 的 auto 區塊,並回傳(可能被修正過的) source。

                class_name 打錯的話,自動校正會永遠等不到那個類別、白等到逾時,
                現場只會看到 ROI 沒動卻不知道為什麼 —— 所以這裡直接拿
                classes.yaml 對一次,對不到就退回 manual 並大聲記一筆。
                """
                auto_cfg = AutoRoiCfg(
                    class_name=str(auto_data.get("class_name", AutoRoiCfg.class_name)),
                    padding_ratio=float(auto_data.get("padding_ratio", AutoRoiCfg.padding_ratio)),
                    confirm_frames=int(auto_data.get("confirm_frames", AutoRoiCfg.confirm_frames)),
                    stable_iou=float(auto_data.get("stable_iou", AutoRoiCfg.stable_iou)),
                    timeout_frames=int(auto_data.get("timeout_frames", AutoRoiCfg.timeout_frames)),
                    persist=bool(auto_data.get("persist", AutoRoiCfg.persist)),
                )
                if class_names and auto_cfg.class_name not in class_names:
                    logger.error(
                        f"preset_roi.{roi_name}.auto.class_name = '{auto_cfg.class_name}' "
                        f"不在 classes.yaml 裡 (可用的有 {sorted(class_names)})，"
                        f"{roi_name} 退回 manual"
                    )
                    source = "manual"
                return auto_cfg, source

            def _parse_roi(name: str, roi_data: dict) -> RoiCfg:
                source = str(roi_data.get("source", "manual")).strip().lower()
                if source not in ("manual", "auto"):
                    logger.warning(
                        f"preset_roi.{name}.source 值不合法: '{source}'，退回 'manual'"
                    )
                    source = "manual"

                auto_cfg, source = _parse_auto(name, roi_data.get("auto") or {}, source)

                return RoiCfg(
                    name=name,
                    points=[[float(x), float(y)] for x, y in roi_data["points"]],
                    color=roi_data.get("color"),
                    source=source,
                    auto=auto_cfg,
                )

            if "ticket_roi" not in pr:
                raise ValueError("preset_roi 設定缺少必要欄位 'ticket_roi'")

            # 舊版(2026/09)的 source 設定曾經放在 preset_roi 這一層，後來下移到
            # 每個 ROI 底下。留著提醒就好，免得舊設定檔搬過來時默默失效。
            for legacy_key in ("ticket_roi_source", "auto_roi"):
                if legacy_key in pr:
                    logger.warning(
                        f"preset_roi.{legacy_key} 已不再支援，請改寫成 "
                        f"preset_roi.<roi>.source / preset_roi.<roi>.auto"
                    )

            preset_roi_cfg = PresetRoiCfg(
                ticket_roi=_parse_roi("ticket_roi", pr["ticket_roi"]),
                object_roi=_parse_roi("object_roi", pr["object_roi"]) if "object_roi" in pr else None,
                packing_roi=_parse_roi("packing_roi", pr["packing_roi"]) if "packing_roi" in pr else None,
            )

        if mode == "preset_roi" and preset_roi_cfg is None:
            raise ValueError("mode 設為 'preset_roi' 時，設定檔必須提供 'preset_roi.ticket_roi'")

        # CSV log：舊 config 沒這一段也能載入，整段用 dataclass 的預設值
        cl = base.get("csv_log") or {}
        csv_log = CsvLogCfg(
            root_dir=str(cl.get("root_dir", CsvLogCfg.root_dir)),
            folder=str(cl.get("folder", CsvLogCfg.folder)),
            video_category=str(cl.get("video_category", CsvLogCfg.video_category)),
            max_video_size=cl.get("max_video_size", CsvLogCfg.max_video_size),
        )

        # 相機參數 xml 匯出位置（cmd/camera_xml，除錯用）：舊 config 沒這一段也能載入，用預設值；寫空字串也視為預設
        cx = base.get("camera_xml") or {}
        camera_xml_cfg = CameraXmlCfg(
            root_dir=str(cx.get("root_dir") or CameraXmlCfg.root_dir).strip() or CameraXmlCfg.root_dir,
        )

        # DLA 載入守衛：舊 config 沒這一段也能載入，整段用 dataclass 的預設值
        dg = base.get("dla_guard") or {}
        dla_guard_cfg = DlaGuardCfg(
            enabled=bool(dg.get("enabled", DlaGuardCfg.enabled)),
            max_reboots=int(dg.get("max_reboots", DlaGuardCfg.max_reboots)),
            delay_sec=int(dg.get("delay_sec", DlaGuardCfg.delay_sec)),
            reset_after_sec=int(dg.get("reset_after_sec", DlaGuardCfg.reset_after_sec)),
        )

        # 訂單防護：舊 config 沒這一段也能載入，整段用 dataclass 的預設值
        og = base.get("order_guard") or {}
        order_guard_cfg = OrderGuardCfg(
            timeout_sec=float(og.get("timeout_sec", OrderGuardCfg.timeout_sec)),
            max_item_qty=int(og.get("max_item_qty", OrderGuardCfg.max_item_qty)),
            ticket_max_attempts=max(1, int(og.get("ticket_max_attempts", OrderGuardCfg.ticket_max_attempts))),
            retry_moved_ratio=max(0.0, float(og.get("retry_moved_ratio", OrderGuardCfg.retry_moved_ratio))),
        )

        # 雲端上傳：舊 config 沒這一段也能載入，不寫 = 關閉
        cu = base.get("cloud_upload") or {}
        folders = cu.get("folders", None)
        if isinstance(folders, str):
            folders = [f.strip() for f in folders.split(",") if f.strip()]
        cloud_upload_cfg = CloudUploadCfg(
            enabled=bool(cu.get("enabled", CloudUploadCfg.enabled)),
            at=_parse_hhmm(cu.get("at"), CloudUploadCfg.at),
            window_min=int(cu.get("window_min", CloudUploadCfg.window_min)),
            store_code=str(cu.get("store_code") or ""),
            folders=[str(f) for f in folders] if folders else ["event"],
            module_dir=str(cu.get("module_dir", CloudUploadCfg.module_dir)),
            retry_sec=int(cu.get("retry_sec", CloudUploadCfg.retry_sec)),
        )

        # 即時訂單上傳：舊 config 沒這一段也能載入，不寫 = 關閉
        ro = base.get("realtime_order") or {}
        realtime_order_cfg = RealtimeOrderCfg(
            enabled=bool(ro.get("enabled", RealtimeOrderCfg.enabled)),
        )

        # 除錯總覽圖：舊 config 沒這一段也能載入，整段用 dataclass 的預設值
        ds = base.get("debug_sheet") or {}
        _mode = str(ds.get("mode", DebugSheetCfg.mode)).strip().lower()
        if _mode not in ("all", "ng_only"):
            logger.warning(f"[config] debug_sheet.mode={_mode!r} 不認得（只有 all / ng_only），改用 all")
            _mode = "all"
        # 頁碼固定 2 碼（_p01~_p99），所以 max_pages 不能超過 99：直接報錯，不悄悄改值。
        _max_pages = max(1, int(ds.get("max_pages", DebugSheetCfg.max_pages)))
        if _max_pages > 99:
            raise ValueError(f"debug_sheet.max_pages={_max_pages} 超過上限 99（頁碼固定 2 碼 _p01~_p99），請改成 99 以下")
        debug_sheet_cfg = DebugSheetCfg(
            enabled=bool(ds.get("enabled", DebugSheetCfg.enabled)),
            mode=_mode,
            root_dir=str(ds.get("root_dir") or ""),
            folder=str(ds.get("folder", DebugSheetCfg.folder)),
            canvas_w=int(ds.get("canvas_w", DebugSheetCfg.canvas_w)),
            canvas_h=int(ds.get("canvas_h", DebugSheetCfg.canvas_h)),
            jpeg_quality=int(ds.get("jpeg_quality", DebugSheetCfg.jpeg_quality)),
            save_json=bool(ds.get("save_json", DebugSheetCfg.save_json)),
            font_path=str(ds.get("font_path") or ""),
            max_entries=int(ds.get("max_entries", DebugSheetCfg.max_entries)),
            crop_max_side=int(ds.get("crop_max_side", DebugSheetCfg.crop_max_side)),
            tiles_per_page=max(1, int(ds.get("tiles_per_page", DebugSheetCfg.tiles_per_page))),
            max_pages=_max_pages,
            slow_record_ms=float(ds.get("slow_record_ms", DebugSheetCfg.slow_record_ms)),
            slow_render_s=float(ds.get("slow_render_s", DebugSheetCfg.slow_render_s)),
        )

        # 全幀的 mmrotate 標籤檔：舊 config 沒這一段也能載入，整段用 dataclass 的預設值
        # 每筆訂單的 rec 小圖：舊 config 沒這一段也能載入，整段用 dataclass 的預設值
        orc = base.get("ocr_rec_save") or {}
        ocr_rec_save_cfg = OcrRecSaveCfg(
            enabled=bool(orc.get("enabled", OcrRecSaveCfg.enabled)),
            max_per_order=max(1, int(orc.get("max_per_order", OcrRecSaveCfg.max_per_order))),
            max_queue=max(1, int(orc.get("max_queue", OcrRecSaveCfg.max_queue))),
            font_path=str(orc.get("font_path") or ""),
        )

        fl = base.get("frame_label") or {}
        frame_label_cfg = FrameLabelCfg(
            enabled=bool(fl.get("enabled", FrameLabelCfg.enabled)),
            image_wait_sec=float(fl.get("image_wait_sec", FrameLabelCfg.image_wait_sec)),
            max_queue=max(1, int(fl.get("max_queue", FrameLabelCfg.max_queue))),
        )

        # 每筆訂單的照片組：舊 config 沒這一段也能載入，不寫 = 關閉
        op = base.get("order_photo") or {}
        order_photo_cfg = OrderPhotoCfg(
            enabled=bool(op.get("enabled", OrderPhotoCfg.enabled)),
            ui_screenshot=bool(op.get("ui_screenshot", OrderPhotoCfg.ui_screenshot)),
            completed_delay_ms=max(0, int(op.get("completed_delay_ms", OrderPhotoCfg.completed_delay_ms))),
            hold_events_ms=max(0, int(op.get("hold_events_ms", OrderPhotoCfg.hold_events_ms))),
            wrong_item_screenshot=bool(op.get("wrong_item_screenshot", OrderPhotoCfg.wrong_item_screenshot)),
            wrong_item_delay_ms=max(0, int(op.get("wrong_item_delay_ms", OrderPhotoCfg.wrong_item_delay_ms))),
            max_ui_screenshots=max(0, int(op.get("max_ui_screenshots", OrderPhotoCfg.max_ui_screenshots))),
            hd_to_album=bool(op.get("hd_to_album", OrderPhotoCfg.hd_to_album)),
        )

        # 送 OCR 前挑最清楚的一幀：不寫 = 關閉
        frame_quality_cfg = FrameQualityCfg.from_dict(base.get("frame_quality"))

        # Camera
        ca = base["camera_params"]
        bright_ctrl = base["birghtness_controller"]
        #camera_params = CameraParmCfg(
        #    GainAuto = str(ca["GainAuto"]),
        #    Gain = float(ca["Gain"]),
        #    ExposureAuto = str(ca["ExposureAuto"]),
        #    ExposureTime = float(ca["ExposureTime"]),
        #    BalanceWhiteAuto = str(ca["BalanceWhiteAuto"])
        #)

        unknown = set(object_class_items) - {c.name for c in classes}
        if base.get("ticket_parser") and unknown:
            raise ValueError(f"Unknown object_class_items: {sorted(unknown)}")
        return Config(
            ticket_parser=parser,
            ticket_cv_assist=bool(base.get("ticket_cv_assist", False)),
            object_class_items=object_class_items,
            ocr_routes=validate_routes(base.get('ocr_routes', {})),
            mqtt=mqtt,
            runtime=runtime,
            thresholds=thresholds,
            placement=placement,
            stability=stability,
            camera_params=ca,
            classes=classes,
            menus_ticket=menus_ticket,
            menus_sticker=menus_sticker,
            menus_mapping=mapping_cases,
            small_order_ticket=small_order_ticket_cases,
            menu_variants=menu_variants,
            ticket_index=ticket_index,
            sticker_index=sticker_index,
            menu_distinct=alias_know.distinct,
            modifier_knowledge=modifier_knowledge,
            csv_log=csv_log,
            camera_xml=camera_xml_cfg,
            dla_guard=dla_guard_cfg,
            order_guard=order_guard_cfg,
            cloud_upload=cloud_upload_cfg,
            realtime_order=realtime_order_cfg,
            debug_sheet=debug_sheet_cfg,
            frame_label=frame_label_cfg,
            ocr_rec_save=ocr_rec_save_cfg,
            order_photo=order_photo_cfg,
            frame_quality=frame_quality_cfg,
            vocab_ticket=vocab_ticket,
            vocab_sticker=vocab_sticker,
            mode=mode,
            bright_ctrl=bright_ctrl,
            preset_roi=preset_roi_cfg,
        )

    except KeyError as e:
        error_msg = f"設定檔缺失必要參數: {e}"
        logger.error(error_msg)
        raise ValueError(error_msg) from e
    except Exception as e:
        logger.error(f"解析設定檔時發生非預期錯誤: {e}")
        raise


# ---------- Configuration Writer ----------

def save_preset_roi(cfg: Config, roi: RoiCfg) -> None:
    """
    把單一個 preset_roi 區塊寫回這個 profile 的 config.yaml。

    App 只負責送 cmd/preset_roi,不寫檔;現值一律由 AI 這邊落地,App 下次
    啟動時再從 config.yaml 唯讀載入,兩邊才不會各有一份不同的 ROI。

    寫法跟 hikcam 存相機參數一致:先寫 tmp 再 os.replace,避免寫一半斷電
    就毀掉整個設定檔。
    """
    cfg_path = Path(cfg.source_config_path)
    data = _load_yaml(str(cfg_path))

    block = {"points": [[int(round(pt[0])), int(round(pt[1]))] for pt in roi.points]}
    if roi.color:
        block["color"] = [int(c) for c in roi.color]

    preset_block = data.setdefault("preset_roi", {})
    # 保留同一個 ROI 底下其他將來可能新增的欄位,只覆蓋 points / color
    existing = preset_block.get(roi.name)
    if isinstance(existing, dict):
        existing.update(block)
    else:
        preset_block[roi.name] = block

    # 暫存檔名刻意跟 hikcam 存相機參數用的 tmp_<stem> 不同：兩邊寫的是同一個
    # config.yaml，各自用不同的 tmp 檔，才不會在同時存檔時互相蓋掉半個檔案。
    tmp_path = cfg_path.with_name(f"tmp_preset_roi_{cfg_path.name}")
    with open(tmp_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, indent=4, allow_unicode=True, sort_keys=False)
    os.replace(tmp_path, cfg_path)
    logger.success(f"[FILE UPDATE] preset_roi.{roi.name} 已寫回 {cfg_path}")


def load_continuous_record_enabled(cfg: Config) -> bool:
    """連續錄影開關（config.yaml 的 continuous_record.enabled）。沒寫 = 關閉。

    只在啟動時讀一次；執行中要切換用 MQTT cmd/continuous_record（會寫回這裡）。
    """
    block = _load_yaml(str(cfg.source_config_path)).get("continuous_record") or {}
    return bool(block.get("enabled", False))


CONTINUOUS_FULL_DAY = [(0, 24)]


def load_continuous_record_periods(cfg: Config) -> List[Tuple[int, int]]:
    """連續錄影時段（config.yaml 的 continuous_record.periods），展開成每小時一段 [(h, h+1), ...]。

    格式是 [開始, 結束] 的清單，整點、含開始不含結束：
        periods:
          - [11, 14]     # 11:00~14:00（11、12、13 點各一支檔案）
          - [17, 20]     # 17:00~20:00
    開始 > 結束 = 跨午夜（[22, 2] = 22:00~隔天 02:00）。
    沒寫 periods = 整天。寫錯的那筆跳過並警告；全部寫錯也當整天（開了錄影卻一段都不錄，
    比多錄更難發現）。只在啟動時讀，改了要重啟。
    """
    block = _load_yaml(str(cfg.source_config_path)).get("continuous_record") or {}
    raw = block.get("periods")
    if raw is None:
        raw = CONTINUOUS_FULL_DAY

    def is_hour(x) -> bool:
        return isinstance(x, int) and not isinstance(x, bool)

    hours = set()
    for entry in (raw if isinstance(raw, list) else [raw]):
        if not (isinstance(entry, (list, tuple)) and len(entry) == 2 and all(is_hour(x) for x in entry)):
            logger.warning(f"[continuous_recorder] periods 這筆格式不對，跳過（要寫成 [開始, 結束] 的整點）: {entry!r}")
            continue
        s, e = entry
        if not (0 <= s <= 23 and 0 <= e <= 24) or s == e:
            logger.warning(f"[continuous_recorder] periods 這筆時間不對，跳過（開始 0~23、結束 0~24、不能相同）: {entry!r}")
            continue
        hours.update(range(s, e) if s < e else list(range(s, 24)) + list(range(0, e)))
    if not hours:
        logger.warning(f"[continuous_recorder] periods 沒有可用的時段，改為整天錄影: {raw!r}")
        hours = set(range(24))
    return [(h, h + 1) for h in sorted(hours)]


def describe_hour_periods(periods: List[Tuple[int, int]]) -> str:
    """[(11, 12), (12, 13), (17, 18)] -> '11:00-13:00、17:00-18:00'（log 用）"""
    hours = sorted({h for s, e in periods for h in range(s, e)})
    if len(hours) == 24:
        return "整天"
    spans, start = [], None
    for i, h in enumerate(hours):
        if start is None:
            start = h
        if i + 1 == len(hours) or hours[i + 1] != h + 1:
            spans.append(f"{start:02d}:00-{h + 1:02d}:00")
            start = None
    return "、".join(spans) or "無"


def save_continuous_record_enabled(cfg: Config, enabled: bool) -> None:
    """MQTT 切換連續錄影時寫回 config.yaml，重啟後維持同一個狀態。

    寫法同 save_preset_roi：重新讀檔、只改 continuous_record.enabled、先寫 tmp 再 os.replace。
    tmp 檔名跟 hikcam / preset_roi 的分開，同時存檔才不會互相蓋掉半個檔案。
    """
    cfg_path = Path(cfg.source_config_path)
    data = _load_yaml(str(cfg_path))
    block = data.get("continuous_record")
    if not isinstance(block, dict):
        block = {}
        data["continuous_record"] = block
    block["enabled"] = bool(enabled)
    tmp_path = cfg_path.with_name(f"tmp_continuous_{cfg_path.name}")
    with open(tmp_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, indent=4, allow_unicode=True, sort_keys=False)
    os.replace(tmp_path, cfg_path)
    logger.success(f"[FILE UPDATE] continuous_record.enabled={bool(enabled)} 已寫回 {cfg_path}")
