# MediaTrace server training

Use one NVIDIA GPU per run. The two entry points adapt the existing Option C model, then train the temporal video head. The examples assume Linux, Python 3.12 and a CUDA driver compatible with the repository's locked cu126 wheels. Batch sizes are starting values. Reduce the micro-batch and increase gradient accumulation if memory is tight. Add `--checkpointing` to trade compute for activation memory.

## Prepare the server

Copy the training archive from `experiments/runs/mediatrace_server.zip` and extract it into an empty directory. The archive includes the Option C seed-42 stage-2 checkpoint and manifests. It excludes media, the environment, the API, the UI and previous training logs. When copying directly from Git, transfer the starting checkpoint separately because Git ignores it.

From the extracted root, with uv available, run

```bash
uv sync --frozen --python 3.12
source .venv/bin/activate
python -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())"
python -m pytest -q tests/test_adaptation.py
python scripts/smoke_adaptation.py
```

The smoke test runs both stages of each trainer on disposable noise inputs, checks that the video weights reload and deletes its temporary directory. The scores have no accuracy interpretation.

## Input files

Copy `datasets/processed/genimage_clean/` from this project to `/data/genimage_clean/`. Supply your labeled human images under `/data/humans/` and clips under `/data/videos/`. The examples below use separate CSV files in `/data`. Relative paths are relative to the corresponding media root. Labels are 0 for camera media and 1 for AI-generated media. Keep all versions of a source file in one split. Keep the same person and any related source clips in one split across both training jobs. Validate cross-modal group separation before training because the two commands check their own manifests independently.

Both files can use the following columns. The first three are required. Paths and IDs below illustrate the format.

```csv
rel_path,label,split,group_id,identity_id,generator_family
train/camera01.jpg,0,train,src01,person01,camera
train/generated02.jpg,1,train,src02,person02,gen_a
val/camera03.jpg,0,val,src03,person03,camera
val/generated04.jpg,1,val,src04,person04,gen_a
test/camera05.jpg,0,test,src05,person05,camera
test/generated06.jpg,1,test,src06,person06,gen_b
```

Use real video filenames in the video CSV. Use many independent examples of both classes in each split. Include full-body, off-center, low-light and compressed examples from both classes. Separate unseen generators into a named split such as `test_unseen` with matched real controls. Do not reuse images or clips from training as tests. If the only available data is face-swapped video, its metrics cannot establish performance on fully synthesized people.

The trainer checks paths, supplied SHA-256 values, and cross-split group, source and identity IDs when present. `--verify-files` also hashes all input files to catch exact copies under other names. Use globally consistent group IDs. The code cannot detect an unreported shared identity or all re-encodings. If providing one combined image CSV, replace `--human-manifest` with `--manifest`, include `domain` set to `human` or `general`, and provide the corresponding roots. Both domains need train and validation samples of both classes.

## 1. Adapt the image model

```bash
IMAGE_ARGS=(--human-manifest /data/humans.csv --human-root /data/humans
  --genimage-root /data/genimage_clean --workers 4 --batch-size 8 --grad-accum 4
  --epochs-head 2 --epochs-finetune 4 --require-cuda --precision auto
  --verify-files --max-fpr 0.10)
python training/finetune_human.py "${IMAGE_ARGS[@]}" --check-only
python training/finetune_human.py "${IMAGE_ARGS[@]}"
```

The check verifies paths and metadata, then runs one batch from each dataset. All training rows are used once per epoch with inverse group-size weights for domain and class. Spatial crops and native FFT patches share a center where the image bounds allow it. The trainer randomly drops one whole branch on 15% of image training samples. Use `--branch-dropout 0` for an ablation. Evaluation always uses all branches.

The image output is `checkpoints/option_c_human_adapted.pt`. Review `experiments/runs/option_c_human_adapted/metrics.json` before proceeding.

## 2. Train on videos

```bash
VIDEO_ARGS=(--manifest-csv /data/videos.csv --data-root /data/videos
  --init-ckpt checkpoints/option_c_human_adapted.pt --num-frames 16
  --workers 2 --batch-size 1 --grad-accum 8 --checkpointing
  --require-cuda --precision auto --verify-files --max-fpr 0.10)
python training/train_video.py "${VIDEO_ARGS[@]}" --check-only
python training/train_video.py "${VIDEO_ARGS[@]}"
```

Training samples one frame per time bin with random offsets. Evaluation uses deterministic uniform sampling. Short clips carry a validity mask through attention and frame differences. Clip-level augmentation keeps geometric and compression settings consistent. The video checkpoint is `checkpoints/mediatrace_video.pt`. Its metrics are in `reports/video_metrics.json`.

## Recovery and evaluation

- Training uses BF16 when supported, FP16 with loss scaling on other CUDA devices, or FP32 on CPU. `--require-cuda` prevents accidental CPU training. Try `--precision fp32` for numerical diagnosis in a fresh run.
- For an interrupted job, repeat the same command with `--resume`. The trainer atomically saves `last.pt` in the run directory each epoch. The image and video commands have separate default run directories. Keep the directory on persistent storage. Changing the manifest or training settings requires a new run. Use new `--run-dir` and `--out-ckpt` paths for another experiment, plus `--metrics-out` for video.
- Model selection averages validation ROC-AUC across clean and degraded views, with equal weight per domain. The stress view downsizes to 75%, restores the original resolution and applies JPEG quality 70. This measures one degradation scenario. Actual codec and generator holdouts are still necessary.
- The threshold and temperature are fitted on clean validation only. The example chooses an optional 10% empirical false-positive ceiling in each clean validation domain. Omit `--max-fpr` for unconstrained Youden selection. The ceiling can reduce recall and does not guarantee a test or production rate.
- Compare held-out human recall, false-positive rate, ROC-AUC and calibrated ECE for clean and stressed inputs. Keep the original baseline checkpoint until independent testing supports switching.

## Load the outputs in the full project

Copy the two final checkpoints back into the project's `checkpoints` folder. In PowerShell, from the full project root, run

```powershell
$env:MEDIATRACE_CKPT = "checkpoints/option_c_human_adapted.pt"
$env:MEDIATRACE_VIDEO_CKPT = "checkpoints/mediatrace_video.pt"
.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8001
```

Use Option C and Auto with the training frame count. The legacy human specialist uses a separate CNN + FFT checkpoint. Selecting it bypasses the newly trained primary models.
