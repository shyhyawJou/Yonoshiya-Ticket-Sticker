# tools/ — OCR 流程的評估與除錯工具

全部在**開發機**可跑。執行環境：Python 3.12 + `annotation_deps/`（cp312 編譯）。
所有指令都從 `DLA_on_720/` 目錄執行。

```bash
cd DLA_on_720
export PYTHONPATH="../annotation_deps;.;./unit_test"     # bash
# PowerShell: $env:PYTHONPATH="../annotation_deps;.;./unit_test"
```

## 單元測試（純邏輯，無模型）

```bash
py -3.12 unit_test/test_ticket_layout.py                  # 19 項：行列配對 / 拒絕邏輯
py -3.12 unit_test/test_order_parser_and_sticker_matcher.py   # 既有 5 項迴歸
```

## 評估

```bash
# 1) 後處理品質（理想 OCR 輸入 = 標註框位+標註文字）
py -3.12 tools/eval_parser_ideal.py --split dev
py -3.12 tools/eval_parser_ideal.py --split test

# 2) 端到端（開發機用 ONNX 替身，非 edge DLA 權重）
py -3.12 tools/eval_ticket_parsing.py --split test
py -3.12 tools/eval_sticker.py

# 3) 上游方向判定的判準比較
py -3.12 tools/eval_orientation.py

# 重跑 OCR 推論（清掉快取）
py -3.12 tools/eval_ticket_parsing.py --split all --refresh
```

## 手動查看單張結果

```bash
py -3.12 tools/ocr_probe.py --type ticket  ../images/order_ticket/xxx.jpg
py -3.12 tools/ocr_probe.py --type sticker ../images/order_sticker/xxx.jpg
py -3.12 tools/ocr_probe.py --type ticket ../images/order_ticket --limit 5 --verbose
py -3.12 tools/ocr_probe.py --type ticket xxx.jpg --json
py -3.12 tools/ocr_probe.py --type ticket xxx.jpg --backend dla    # 在 edge 上
```

## 物件偵測模型驗證（只能在 AI box 上跑）

`tools/eval_mmr.py`：用 DLA 跑 mmrotate `.dla`，算每包驗證集、每個類別的 Precision / Recall / F1 與
AP50 / AP75 / AP90，多包時再加一份「全部合併」（所有圖混在一起重算）。不動 app、不寫 config、
不經過 `dla_guard`（不會重開機，也不寫它的狀態檔）。

```bash
cd /home/root/ocr_mmr_dla
python3 tools/eval_mmr.py                                    # config.yaml 的模型，全部驗證集
python3 tools/eval_mmr.py --model tasks/ocr/A.dla tasks/ocr/B.dla --sets low_light_scense on_site
python3 tools/eval_mmr.py --save-errors                      # 出錯的圖畫到 <out>/errors/
python3 tools/eval_mmr.py -h                                 # 全部參數
```

要固定比好幾個模型 / 好幾包時，改 `tools/scripts/eval_mmr.sh` 最上面的 `MODELS` / `SETS`（`SETS` 空的 = 全部），
再 `bash tools/scripts/eval_mmr.sh`。後面接的參數原樣交給 `eval_mmr.py`，命令列給的 `--model` / `--sets`
蓋過腳本裡的設定；DLA 載模型時的 `[apusys]` 訊息會濾掉，終端輸出另存一份 `run.log` 在輸出資料夾。

* 驗證集：`/mnt/reserved/record/mmr_val_data/<包名>/{images,labels}`，label 是 DOTA 格式
  （`x1 y1 … x4 y4 類別名稱 difficult`），類別名稱查 `--classes`（預設 yoshinoya `classes.yaml`）。
* P / R / F1 用現場門檻（`--conf`，預設 config.yaml `thresholds.ai_conf`），IoU ≥ 0.5；
  mAP 用低門檻 0.05 推論、11points（mmrotate DOTAMetric 預設），`--ap-mode area` 改面積。
* 輸入尺寸自動從 `.dla` 推（正方形），補邊 `--pad` 預設取 config.yaml，要跟訓練一樣。
* 輸出 `/mnt/reserved/record/mmr_val_results/<時間>/`：`report.md`、`metrics.csv`（UTF-8-BOM）、`metrics.json`。
* 驗證集的 label 若是某個模型預標、沒逐框修過，那個模型的分數會偏高（`low_light_scense` 就是
  v01_07 預標的，見 `docs/dla_internals.md` §2-1）。

## 重要限制

`AI.cpython-312-aarch64-linux-gnu.so` 是 ARM aarch64，**開發機無法載入**，
所以本機一律走 `ONNX_on_nuc` 的 ONNX 權重當替身。ONNX 與 DLA 是不同權重檔
（字典相同，md5 `be1b3350...`），因此：

* 本機可驗證：後處理（分列、欄位閘門、詞彙比對、拒絕邏輯、座標轉換）
* 必須在 edge 驗證：DLA det/cls/rec 的辨識率、NPU 延遲與記憶體

快取檔在 `tools/_eval_cache/`（可安全刪除，會自動重建）。
