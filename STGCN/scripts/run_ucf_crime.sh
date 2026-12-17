#!/usr/bin/env bash
# UCF-Crime（+ RWF-2000）攻擊類型分類完整流程：
#   YOLO26-pose 骨架抽取（3 程序平行）→ preprocess_clips（RWF + UCF 合併，逐段標註／弱標籤處理）
#   → 雙人互動模型 5 個種子 → 集成 + 手工特徵融合評估
# 用法（在 STGCN/ 目錄，Git Bash）：
#   bash scripts/run_ucf_crime.sh
#   EXTRACT=skip bash scripts/run_ucf_crime.sh    # 已抽取過，只重做前處理以後
#   EXTRACT=skip PREPROCESS=skip bash scripts/run_ucf_crime.sh   # 只接續訓練（已存在的種子略過）與評估
set -uo pipefail
cd "$(dirname "$0")/.."
PY=../backend/.venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8
export PYTHONUNBUFFERED=1
SHARDS=${SHARDS:-3}
EXTRACT=${EXTRACT:-resume}
RAW=data/raw/ucf_crime
SESS_UCF=data/interim/sessions_ucf_yolopose
SESS_RWF=data/interim/sessions_yolopose
DATA=data/processed_clips_rwf_ucf
ts() { date +%H:%M:%S; }

if [ "$EXTRACT" != "skip" ]; then
  echo "[$(ts)] 骨架抽取（UCF-Crime，$SHARDS 個程序平行）→ $SESS_UCF"
  pids=()
  for ((i = 0; i < SHARDS; i++)); do
    $PY scripts/extract_skeletons.py --input "$RAW" --dataset ucfcrime --every 2 --pose yolo \
      --output "$SESS_UCF" --shard "$i/$SHARDS" > "logs/extract_ucf_shard$i.log" 2>&1 &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p"; done
  fail=0
  for ((i = 0; i < SHARDS; i++)); do grep -a "^完成" "logs/extract_ucf_shard$i.log" || fail=1; done
  if [ "$fail" -ne 0 ]; then echo "[$(ts)] ❌ 骨架抽取有程序失敗，見 logs/extract_ucf_shard*.log"; exit 1; fi
fi

if [ "${PREPROCESS:-run}" != "skip" ]; then
echo "[$(ts)] 前處理（RWF-2000 + UCF-Crime）→ $DATA"
$PY scripts/preprocess_clips.py --sessions "$SESS_RWF" "$SESS_UCF" --output "$DATA" --clean \
  --annotations "$RAW/Temporal_Anomaly_Annotation_for_Testing_Videos.txt" --weak-policy motion --weak-topk 3 \
  > logs/preprocess_rwf_ucf.log 2>&1 || { echo "❌ 前處理失敗，見 logs/preprocess_rwf_ucf.log"; exit 1; }
tail -30 logs/preprocess_rwf_ucf.log
fi

for s in 1 2 3 4 5; do
  out=checkpoints/pair_rwfucf_s$s.pt
  if [ -f "$out" ]; then echo "[$(ts)] 種子 $s 已存在，略過"; continue; fi
  echo "[$(ts)] 訓練 種子 $s"
  $PY scripts/train.py --task classify --arch pair --data "$DATA" --epochs 80 --batch-size 32 --lr 1e-3 \
    --weight-decay 5e-4 --dropout 0.3 --label-smoothing 0.1 --patience 20 --seed $s --out "$out" \
    > logs/train_pair_rwfucf_s$s.log 2>&1
  grep -a "Training finished" logs/train_pair_rwfucf_s$s.log || echo "⚠️ 種子 $s 沒有正常結束"
done

echo "[$(ts)] 集成 + 融合評估"
$PY scripts/fusion_eval.py --data "$DATA" --models "checkpoints/pair_rwfucf_s*.pt" --out logs/fusion_eval_rwf_ucf.json
echo "[$(ts)] 全部完成"
