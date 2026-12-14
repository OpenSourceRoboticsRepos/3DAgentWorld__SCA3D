#!/usr/bin/env bash
# Train SCA3D with train.py (optionally on a reduced schedule), then evaluate
# the last checkpoint with val.py. Resumes from the newest checkpoint if any.
set -euo pipefail
DATA_DIR="${DATA_DIR:-/data}"
SAVE_DIR="${SAVE_DIR:-$DATA_DIR/runs/train}"
NUM_EPOCHS="${NUM_EPOCHS:-90}"
STAGE1_EPOCHS="${STAGE1_EPOCHS:-50}"
BATCH_SIZE="${BATCH_SIZE:-128}"
WORKERS="${WORKERS:-8}"
EVAL_WHEN_TRAINING="${EVAL_WHEN_TRAINING:-False}"
cd "$(dirname "$0")/.."

mkdir -p "$SAVE_DIR/runs/runX/checkpoint"
RESUME="$(find "$SAVE_DIR/runs/runX/checkpoint" -name 'checkpoint_*.pth.tar' | sort -V | tail -n 1)"
python docker/make_config.py --data "$DATA_DIR" --save-dir "$SAVE_DIR" \
    --batch-size "$BATCH_SIZE" --workers "$WORKERS" \
    --num-epochs "$NUM_EPOCHS" --stage1-epochs "$STAGE1_EPOCHS" \
    --eval-when-training "$EVAL_WHEN_TRAINING" --resume "${RESUME:-none}" \
    --out "$SAVE_DIR/train.yaml"

# ShufflePrecompDataset (the paper's shape/caption augmentation) opens
# shapenet_part_captions.json from the working directory. That file is not
# released; without it set SCA3D_NO_AUG=1 (default when the file is missing).
WORK="$SAVE_DIR/work"
mkdir -p "$WORK"
REPO="$(pwd)"
if [ -f "$DATA_DIR/shapenet_part_captions.json" ]; then
    ln -sf "$DATA_DIR/shapenet_part_captions.json" "$WORK/shapenet_part_captions.json"
else
    echo "[train] shapenet_part_captions.json not found: training without DataAug"
    export SCA3D_NO_AUG=1
fi
(cd "$WORK" && python "$REPO/docker/run_patched.py" train.py --config "$SAVE_DIR/train.yaml")

# evaluate the last epoch's checkpoint
LAST="$(find "$SAVE_DIR/runs/runX/checkpoint" -name 'checkpoint_*.pth.tar' | sort -V | tail -n 1)"
echo "[train] evaluating $LAST"
CKPT="$LAST" STAGE1_EPOCHS="$STAGE1_EPOCHS" OUT_DIR="$SAVE_DIR/final_eval" DATA_DIR="$DATA_DIR" docker/run_demo.sh
