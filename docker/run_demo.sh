#!/usr/bin/env bash
# Evaluate the released SCA3D checkpoint on the Text2Shape test split and
# compare the retrieval metrics with Table I of the paper.
set -euo pipefail
DATA_DIR="${DATA_DIR:-/data}"
CKPT="${CKPT:-$DATA_DIR/checkpoint_78.pth}"
OUT_DIR="${OUT_DIR:-$(mktemp -d)}"
BATCH_SIZE="${BATCH_SIZE:-128}"
WORKERS="${WORKERS:-8}"
cd "$(dirname "$0")/.."

if [ ! -f "$DATA_DIR/shapenet/shapenetv2_level_1.pkl" ] || [ ! -f "$CKPT" ]; then
    echo "[demo] missing data or checkpoint under $DATA_DIR (run docker/fetch_data.sh)"
    echo "[demo] RESULT: FAIL"
    exit 1
fi

# val.py loads <save_dir>/runs/runX/checkpoint/model_best.pth.tar
SAVE_DIR="$OUT_DIR/eval"
mkdir -p "$SAVE_DIR/runs/runX/checkpoint"
ln -sf "$CKPT" "$SAVE_DIR/runs/runX/checkpoint/model_best.pth.tar"
# val.py only scores retrieval when the checkpoint epoch >= stage_1_epoch,
# so a reduced-schedule checkpoint needs its own STAGE1_EPOCHS here.
EXTRA=()
if [ -n "${STAGE1_EPOCHS:-}" ]; then EXTRA=(--stage1-epochs "$STAGE1_EPOCHS"); fi
python docker/make_config.py --data "$DATA_DIR" --save-dir "$SAVE_DIR" \
    --batch-size "$BATCH_SIZE" --workers "$WORKERS" "${EXTRA[@]}" --out "$OUT_DIR/eval.yaml"

python docker/run_patched.py val.py --config "$OUT_DIR/eval.yaml" 2>&1 | tee "$OUT_DIR/val_stdout.txt"
python docker/check_metrics.py "$SAVE_DIR/validate_val.log"
