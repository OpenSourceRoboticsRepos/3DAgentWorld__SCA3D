# CLAUDE.md

## What this is

SCA3D (ICRA 2025): cross-modal 3D shape <-> text retrieval on Text2Shape
(ShapeNet chairs and tables). A PointNet segmentation network turns a coloured
point cloud into part embeddings, a bi-GRU encodes caption words, and the
part/word sets are matched with Earth Mover's Distance (OpenCV `cv2.EMD`)
under a hard-negative InfoNCE loss. The paper's contribution is a data
augmentation that composes new shapes from parts of different shapes and
builds their captions from MLLM-generated part captions
(`ShufflePrecompDataset` in `SCA3D/dataloaders/data.py`). Built on Parts2Words.

## Layout

- `train.py` / `val.py`: entry points, `--config config/SCA3D.yaml`.
- `utils/config.py`: reads the YAML at import time (GENERAL + MATCHING keys);
  joins `home` with `shapenet_path` / `save_dir`.
- `SCA3D/dataloaders/data.py`: `PrecompDataset` (pickle of 10k-point xyzrgb
  clouds + PartNet labels, captions from `vocab/shapenet.json`) and
  `ShufflePrecompDataset` (augmentation; needs `shapenet_part_captions.json`
  in the working directory, which is NOT released).
- `SCA3D/models/model.py`: PointNet seg net, part/text encoders, EMD loss.
  Two stages: epochs < `stage_1_epoch` train segmentation only, later ones add
  the matching loss (`alpha` weight).
- `SCA3D/evals/eval.py`: segmentation accuracy + S2T/T2S RR@1/5/10, NDCG@5.
  `val.py` logs "Image to text: r1, r5, r10, medr, meanr, ndcg" to
  `<save_dir>/validate_val.log`.

## Data

Google Drive (README): Parts2Words data (3.2 GB zip -> `shapenetv2_level_1.pkl`
8 GB, `split_shape_captioner/`, `vocab/shapenet.json`) and the released
checkpoint `checkpoint_78.pth` (64 MB). `docker/fetch_data.sh <data>` gets both.

## Docker

- `Dockerfile` (root): `pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime` +
  numpy<2, protobuf<4, tensorboard_logger, qpth, opencv-headless, rich, nltk;
  an empty `torchtext` placeholder (imported, unused).
- `docker/run_demo.sh` (default CMD): writes a config with absolute paths
  (`docker/make_config.py`), evaluates the released checkpoint with `val.py`
  and compares with Table I (`docker/check_metrics.py`, prints
  `[demo] RESULT: PASS|FAIL`). Needs `--gpus all`; ~80 min, mostly CPU-bound
  per-pair `cv2.EMD` calls (1,434 shapes x 7,4k captions).
- `docker/run_train.sh`: `train.py` with `NUM_EPOCHS`, `STAGE1_EPOCHS`,
  `BATCH_SIZE`, `SAVE_DIR` env vars, resumes from the newest checkpoint, then
  evaluates it.
- `docker/run_patched.py`: runs train.py/val.py with a memoized pickle load
  (one 8 GB copy instead of 2-3) and `SCA3D_NO_AUG=1` (no part-caption file:
  the augmentation loader is replaced by a plain training loader).

```
docker build -t osrr/3dagentworld__sca3d:demo .
docker run --rm --gpus all --shm-size=8g -v <data>:/data osrr/3dagentworld__sca3d:demo
```
