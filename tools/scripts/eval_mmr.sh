#!/usr/bin/env bash
# 啟動 tools/eval_mmr.py：mmrotate .dla 偵測模型在 DLA 上的驗證（P / R / F1 / mAP50 / 75 / 90）。
# 只能在 AI box 上跑。要比哪些模型、跑哪幾包，改下面的 MODELS / SETS 就好。
#
#   bash tools/scripts/eval_mmr.sh                        # 照下面的設定跑
#   bash tools/scripts/eval_mmr.sh --save-errors          # 後面的參數原樣交給 eval_mmr.py（python3 tools/eval_mmr.py -h）
#   bash tools/scripts/eval_mmr.sh --sets on_site         # 臨時換驗證集：命令列的 --sets / --model 蓋過下面的設定
#
# 輸出：$OUT_ROOT/<時間>/ 底下 report.md、metrics.csv、metrics.json，加上這次終端輸出的 run.log
set -euo pipefail

# ---- 設定 ------------------------------------------------------------------
# 要驗證的模型（相對 /home/root/ocr_mmr_dla 或絕對路徑），可以放多個，報表會多一張對照表
MODELS=(
    tasks/ocr/mmr_11cls_v01_07_640x640.dla
    tasks/ocr/mmr_11cls_v01_07_PMD.dla
    tasks/ocr/mmr_11cls_v01_08_lightfix.dla
)
# 要跑的驗證集（$DATA_ROOT 底下的資料夾名稱）；空的 = 全部
SETS=(
)
CLASSES=tasks/ocr/yoshinoya/classes.yaml
DATA_ROOT=/mnt/reserved/record/mmr_val_data
OUT_ROOT=/mnt/reserved/record/mmr_val_results
# 其他固定要帶的參數，例如 (--save-errors --ap-mode area)；不寫的照 eval_mmr.py 預設（門檻 / 補邊取 config.yaml）
EXTRA_ARGS=(
)
# ---------------------------------------------------------------------------

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

# 命令列有給 --model / --sets 就不用上面的
has_arg() { local k=$1; shift; for a in "$@"; do [[ $a == "$k" ]] && return 0; done; return 1; }
ARGS=(--classes "$CLASSES" --data-root "$DATA_ROOT")
if ! has_arg --model "$@"; then
    for m in "${MODELS[@]}"; do
        [[ -f $m ]] || { echo "找不到模型 $m（改 $0 的 MODELS）" >&2; exit 1; }
    done
    ARGS+=(--model "${MODELS[@]}")
fi
if ! has_arg --sets "$@" && (( ${#SETS[@]} )); then
    ARGS+=(--sets "${SETS[@]}")
fi
if ! has_arg --out "$@"; then
    OUT="$OUT_ROOT/$(date +%Y%m%d_%H%M%S)"
    ARGS+=(--out "$OUT")
else
    OUT=""
fi
ARGS+=("${EXTRA_ARGS[@]}" "$@")

if systemctl is-active --quiet yoshinoya_ai.service; then
    echo "[注意] yoshinoya_ai.service 正在跑，跟 app 搶 DLA 會讓推論時間不準（分數不受影響）"
fi

echo "python3 tools/eval_mmr.py ${ARGS[*]}"
# 終端輸出先寫暫存檔，eval_mmr.py 真的產出報表（建了 $OUT）才搬進去，參數錯就不留空資料夾
LOG="$(mktemp /tmp/eval_mmr.XXXXXX.log)"
set +e
# DLA 原生模組每載一次模型都會印 [apusys] / Input size 之類的訊息，濾掉
python3 -u tools/eval_mmr.py "${ARGS[@]}" 2>&1 \
    | grep --line-buffered -v -E '^\[apusys\]|^Input size:|^Output size:|^release the ' \
    | tee "$LOG"
status=${PIPESTATUS[0]}
set -e
if [[ -n $OUT && -d $OUT ]]; then
    mv "$LOG" "$OUT/run.log"
else
    rm -f "$LOG"
fi
exit "$status"
