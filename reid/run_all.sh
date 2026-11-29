#!/usr/bin/env bash
set -u
PY=/root/miniconda3/envs/pytorch_2_2_2_py310/bin/python
CODE=/home/waas/Reid_algorithm/backbone7_unified/code
BASE=/home/waas/Reid_algorithm/backbone7_unified
RUNS=$BASE/runs
LOGS=$BASE/logs
BACKBONES="mobilenet_v2 densenet121 efficientnet_b0 resnet50 convnext_tiny vgg16 swin_t"
mkdir -p "$RUNS" "$LOGS"

run_case () {
  ds="$1"; dir="$2"; mode="$3"; seed="$4"
  manifest="$BASE/manifests/${ds}_${mode}_7-1-2_seed${seed}.json"
  rd="$RUNS/${ds}/${mode}"
  echo "########## CASE ds=$ds mode=$mode seed=$seed ##########"
  mkdir -p "$rd"
  for bb in $BACKBONES; do
    if [ -f "$rd/$bb/.complete" ]; then
      echo "[skip] $ds/$mode/$bb already complete"
      continue
    fi
    t0=$(date +%s)
    echo "---------- train $ds $mode $bb $(date -Is) ----------"
    "$PY" "$CODE/train_reid.py" \
        --backbone "$bb" \
        --data-dir "$dir" \
        --output-dir "$rd/$bb" \
        --manifest "$manifest" \
        --split-mode "$mode" --val-ratio 0.1 --test-ratio 0.2 \
        --epochs 50 --patience 50 --batch-size 64 --workers 4 --seed "$seed" \
        --lr 3e-4 --weight-decay 5e-4 --label-smoothing 0.1 \
        --feature-dim 512 --dropout 0.2 2>&1 | grep -vE "Downloading" | tail -80
    if [ ! -f "$rd/$bb/best.pth" ]; then
      echo "[ERROR] $bb produced no checkpoint; stop."
      return 1
    fi
    "$PY" "$CODE/evaluate_reid.py" \
        --checkpoint "$rd/$bb/best.pth" \
        --manifest "$rd/$bb/split_manifest.json" \
        --split test --batch-size 64 --workers 4 --seed "$seed" 2>&1 | tail -25
    echo "elapsed_seconds=$(( $(date +%s) - t0 ))" > "$rd/$bb/train_seconds.txt"
    echo "done" > "$rd/$bb/.complete"
  done
}

run_case fish_dataset     /home/waas/Reid_algorithm/fish_dataset   random 42
run_case nine_fish203_150 /home/waas/luyu_fish/nine_fish203-150     random 42
run_case nine_fish203_150 /home/waas/luyu_fish/nine_fish203-150     group  42

echo "########## ALL_CASES_DONE ##########"
