"""Write an SCA3D config with absolute paths for the Docker layout."""
import argparse
import os

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--save-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--num-epochs", type=int)
    ap.add_argument("--stage1-epochs", type=int)
    ap.add_argument("--eval-when-training")
    ap.add_argument("--resume", default="none")
    args = ap.parse_args()

    with open(os.path.join(HERE, "..", "config", "SCA3D.yaml"), encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    split_dir = os.path.join(args.data, "shapenet", "split_shape_captioner")
    gen, match = cfg["GENERAL"], cfg["MATCHING"]
    # utils/config.py joins home with shapenet_path/save_dir; absolute paths win.
    gen["home"] = "/"
    gen["shapenet_path"] = os.path.join(args.data, "shapenet")
    gen["save_dir"] = args.save_dir
    gen["resume"] = args.resume
    if args.eval_when_training is not None:
        gen["eval_when_training"] = args.eval_when_training.lower() == "true"
    match["batch_size"] = args.batch_size
    match["workers"] = args.workers
    if args.num_epochs is not None:
        match["num_epochs"] = args.num_epochs
    if args.stage1_epochs is not None:
        match["stage_1_epoch"] = args.stage1_epochs
    match["data_split"] = {
        "train_data": [os.path.join(split_dir, f"train_{c}.txt") for c in ("03001627", "04379243")],
        "test_data": [os.path.join(split_dir, f"test_{c}.txt") for c in ("03001627", "04379243")],
    }
    with open(args.out, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f)


if __name__ == "__main__":
    main()
