"""Exercise both production training entry points with disposable synthetic data."""
import csv
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def run():
    rng = np.random.default_rng(32)
    with tempfile.TemporaryDirectory() as temp:
        base = Path(temp)
        with (base / "images.csv").open("w", newline="") as f:
            table = csv.writer(f)
            table.writerow(["rel_path", "label", "domain", "split"])
            for domain in ["human", "general"]:
                for split in ["train", "val", "test"]:
                    for label in range(2):
                        path = base / f"{domain}_{split}_{label}.jpg"
                        arr = rng.integers(0, 256, (300, 250, 3), dtype=np.uint8)
                        Image.fromarray(arr).save(path)
                        table.writerow([path.name, label, domain, split])
        with (base / "videos.csv").open("w", newline="") as f:
            table = csv.writer(f)
            table.writerow(["rel_path", "label", "split", "group_id"])
            for split in ["train", "val", "test"]:
                for label in range(2):
                    path = base / f"{split}_{label}.avi"
                    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (240, 240))
                    assert writer.isOpened()
                    for _ in range(2 + label):
                        writer.write(rng.integers(0, 256, (240, 240, 3), dtype=np.uint8))
                    writer.release()
                    table.writerow([path.name, label, split, path.stem])
        image = base / "image.pt"
        video = base / "video.pt"

        def launch(*args):
            subprocess.run([sys.executable, *map(str, args)], check=True, cwd=ROOT,
                           env={**os.environ, "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"})

        common = ["--grad-accum", 3, "--verify-files", "--checkpointing", "--max-fpr", 0.10]
        launch("training/finetune_human.py", "--human-root", base, "--genimage-root", base,
               "--manifest", base / "images.csv", "--run-dir", base / "image", "--out-ckpt", image,
               "--epochs-head", 1, "--epochs-finetune", 1, "--batch-size", 2, *common)
        launch("training/train_video.py", "--manifest-csv", base / "videos.csv", "--init-ckpt", image,
               "--run-dir", base / "video", "--out-ckpt", video, "--metrics-out", base / "video.json",
               "--num-frames", 3, "--batch-size", 1, "--epochs-stage1", 1, "--epochs-stage2", 1, *common)
        import torch
        from models.video_model import MediaTraceVideoModel
        net = MediaTraceVideoModel(pretrained=False)
        net.load_state_dict(torch.load(video, map_location="cpu", weights_only=True)["model_state_dict"])
        print("Both synthetic training runs and strict reload passed. No production weights changed.")


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    run()
