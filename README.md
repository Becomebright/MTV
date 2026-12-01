# MTV: Revisiting Multi-Task Visual Representation Learning

[*Shangzhe Di*](https://dszdsz.cn/), [*Zhonghua Zhai*](), [*Weidi Xie*](https://weidixie.github.io/)

[![arXiv](https://img.shields.io/badge/arXiv-2601.13886-b31b1b.svg)](https://arxiv.org/abs/2601.13886)
[![Hugging Face Models](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-yellow)](https://huggingface.co/collections/Becomebright/mtv)

Official implementation of **MTV**, a multi-task visual pretraining framework designed to bridge the gap between global semantic understanding and fine-grained spatial reasoning.

## 💡 Overview

MTV jointly optimizes a shared encoder across vision-language contrastive, self-supervised, and dense spatial objectives by leveraging expert models to synthesize structured pseudo-labels at scale.

<p align="center">
  <img src="assets/radar_large.png" width="50%" alt="MTV-Large benchmark overview">
</p>

## ✨ Highlights

- **Scalable multi-task pretraining**: Multi-GPU and multi-node training over streaming Parquet datasets, jointly optimizing distributed SigLIP, DINOv2 / iBOT / KoLeo, dense depth estimation, and region-level visual grounding.
- **Comprehensive evaluation suite**: Benchmarks spanning global semantics (zero-shot classification and retrieval), dense spatial perception (segmentation, depth probing, and zero-shot correspondence), and multimodal reasoning (VQA).
- **Drop-in Hugging Face checkpoints**: Pretrained MTV-Base and MTV-Large weights in standard SigLIP format for seamless loading with `transformers`.

## 🤗 Model Zoo

| Model | IN-1K (ZS) | COCO T→I / I→T (ZS) | VQA | ADE20K (Lin.) | NAVI (ZS) | SPair-71k (ZS) | NYUv2 RMSE ↓ (Lin.) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| [MTV-base-patch16-224](https://huggingface.co/Becomebright/MTV-base-patch16-224) | 69.5 | 41.2 / 57.1 | 45.6 | 44.6 | 43.8 | 28.4 | 0.469 |
| [MTV-large-patch16-256](https://huggingface.co/Becomebright/MTV-large-patch16-256) | 75.2 | 43.0 / 58.1 | 47.6 | 48.2 | 45.0 | 30.1 | 0.414 |

All models are pretrained on 100M samples. **ZS**: zero-shot (ImageNet-1K Top-1 accuracy, COCO Recall@1, NAVI / SPair-71k correspondence average recall); **Lin.**: linear probing on frozen features (ADE20K mIoU, NYUv2 RMSE ↓); **VQA**: average score across MMVP, CV-Bench, and RealWorldQA.

## 🚀 Quick Start

MTV models are built on the SigLIP architecture and are directly compatible with the Hugging Face `transformers` library:

```python
import requests
import torch
from PIL import Image
from transformers import SiglipModel, SiglipProcessor


model = SiglipModel.from_pretrained("Becomebright/MTV-base-patch16-224")
processor = SiglipProcessor.from_pretrained("Becomebright/MTV-base-patch16-224")

url = "http://images.cocodataset.org/val2017/000000039769.jpg"
image = Image.open(requests.get(url, stream=True).raw)

texts = ["a photo of 2 cats", "a photo of 2 dogs"]
inputs = processor(text=texts, images=image, padding="max_length", return_tensors="pt")

with torch.no_grad():
    outputs = model(**inputs)

logits_per_image = outputs.logits_per_image
probs = torch.softmax(logits_per_image, dim=1)
print(f"{probs[0][0]:.1%} that image 0 is '{texts[0]}'")
```

## 🛠️ Installation

```bash
conda create -n mtv python=3.11 -y
conda activate mtv

# Install PyTorch matching your CUDA version (e.g., CUDA 12.4)
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124

# Install remaining training dependencies
pip install -r requirements.txt
```

> [!IMPORTANT]
> **PyTorch ≥ 2.6 is required to resume from checkpoints**: Recent `transformers` releases refuse to load the optimizer state (`optimizer.pt`) under older PyTorch versions.

**Optional dependency (`xformers`)**: `xformers` is **not required**. When installed, `networks/dinov2/ibot_patch_loss.py` automatically uses `xformers.ops.cross_entropy` to reduce memory usage; otherwise, it falls back to standard PyTorch.

## 📦 Data Preparation

Training reads sharded Parquet files in streaming mode via Hugging Face `datasets`. Each sample follows the schema below:

| Field | Type | Required When | Description |
| :--- | :--- | :--- | :--- |
| `image` | `bytes` | Always | Encoded image bytes (JPEG/PNG). |
| `caption` | `string` | `--train_vl True` | Image caption text. |
| `depth` | `bytes` | `--train_depth True` | Pseudo-depth map saved via `numpy.save` (`float16`/`float32`, shape `(H, W)`). Specify `--depth_size 518` (default for Depth Anything V2) or `--depth_size 0` if saved at the original image resolution. |
| `grounding` | `list[dict]` | `--train_cloc True` | List of region annotations `{"bbox": [x1, y1, x2, y2], "class_name": str}` in pixel coordinates. |

> [!IMPORTANT]
> **Parquet sharding requirement**: Files are distributed first across GPUs and then across dataloader workers. Ensure the dataset contains at least `number of GPUs × --dataloader_num_workers` files in total (the training scripts use 8 workers per GPU) so that each GPU receives at least as many files as dataloader workers. With fewer files, only as many workers as available files are spawned, and `--max_samples` yields fewer samples than requested.

### Data Construction

> [!NOTE]
> **TODO**: Details on the data construction pipeline (including pseudo-label generation for depth and region grounding) will be added soon.

### Quick Smoke Test with Synthetic Data

To verify the environment and the full multi-task training loop (VL + DINOv2 / iBOT / KoLeo + Depth + CLOC) on a single GPU without downloading DataComp, run:

```bash
python scripts/create_dummy_data.py --output_dir data/dummy_mtv --num_samples 32

GPUS=1 \
DATA_PATH=data/dummy_mtv \
PER_DEVICE_BATCH_SIZE=4 \
MAX_SAMPLES=32 \
MAX_STEPS=5 \
OUTPUT_DIR=outputs/smoke_test \
bash scripts/train_base.sh
```

## 🏋️ Training

### Training Objectives

MTV jointly optimizes the following objectives:

| Objective | Flag(s) | Description |
| :--- | :--- | :--- |
| Vision-Language Contrastive | `--train_vl` | Global SigLIP loss computed across ranks. |
| Self-Supervised | `--train_dinov2`, `--train_ibot`, `--train_koleo` | Local-to-global DINOv2 distillation, iBOT masked patch modeling, and KoLeo regularization with an EMA teacher. |
| Dense Depth Estimation | `--train_depth` | Multi-scale DPT head trained with a scale-and-shift-invariant loss. |
| Region-Level Concept Localization | `--train_cloc` | Attention-pooled region-text alignment with positional prompt tokens. |

> [!IMPORTANT]
> **Objective dependencies**: `--train_cloc` requires `--train_vl` (CLOC shares the text encoder and logit scale/bias with the vision-language objective), and `--train_ibot` / `--train_koleo` require `--train_dinov2`. Training exits with an error at startup if these dependencies are not met.

### Multi-Node Pretraining

In the launch scripts, `WORLD_SIZE` specifies the number of nodes (`--nnodes`, default `1`), `RANK` specifies the node rank (`--node_rank`, default `0`), and `GPUS` specifies the number of GPUs per node (`--nproc_per_node`, default `8`).

#### MTV-Base (`patch16-224`, 100M samples × 32 epochs, global batch size 8192)

```bash
# Example for 4 nodes × 8 GPUs (4 * 8 * 256 = 8192)
MASTER_ADDR=<master_ip> MASTER_PORT=29500 WORLD_SIZE=4 RANK=<node_rank> \
DATA_PATH=/path/to/datacomp_parquet \
bash scripts/train_base.sh
```

#### MTV-Large (`patch16-256`, 100M samples × 32 epochs, global batch size 6144)

```bash
# Example for 8 nodes × 8 GPUs (8 * 8 * 96 = 6144)
MASTER_ADDR=<master_ip> MASTER_PORT=29500 WORLD_SIZE=8 RANK=<node_rank> \
DATA_PATH=/path/to/datacomp_parquet \
bash scripts/train_large.sh
```

> [!NOTE]
> All training scripts default to Hugging Face model configurations (`google/siglip-base-patch16-224` / `google/siglip-large-patch16-256`) and train from scratch (`--from_scratch True`). Override `PRETRAINED_MODEL` with a local path when training offline.

#### Common Environment Variables

`scripts/train_base.sh` (and `scripts/train_large.sh`, which delegates to it) defaults to single-node 8-GPU training and supports overriding the following variables:

| Variable | Default (`Base` / `Large`) | Description |
| :--- | :--- | :--- |
| `WORLD_SIZE`, `RANK` | `1`, `0` | Number of nodes (`--nnodes`) and node rank (`--node_rank`). |
| `GPUS` | `8` | GPUs per node (`--nproc_per_node`). |
| `MASTER_ADDR`, `MASTER_PORT` | `127.0.0.1`, `29500` | Rendezvous address and port for distributed training. |
| `DATA_PATH` | `data/datacomp` | Path to sharded Parquet dataset directory. |
| `OUTPUT_DIR` | `./outputs/mtv-base-patch16-224` / `./outputs/mtv-large-patch16-256` | Checkpoint and TensorBoard log directory. |
| `PRETRAINED_MODEL` | `google/siglip-base-patch16-224` / `google/siglip-large-patch16-256` | Hugging Face model config ID or local path (for offline runs). |
| `PER_DEVICE_BATCH_SIZE`, `GRAD_ACC` | `256` / `96`, `1` | Per-GPU batch size and gradient accumulation steps; global batch size is `WORLD_SIZE × GPUS × PER_DEVICE_BATCH_SIZE × GRAD_ACC`. |
| `MAX_SAMPLES`, `MAX_STEPS` | `100000000`, auto (`3.2B / global_bs`) | Dataset sample cap and total steps (`MAX_SEEN_SAMPLES=3200000000` by default). |
| `SAVE_STEPS`, `DEPTH_SIZE` | `10000`, `518` | Checkpoint save interval and pseudo-depth resolution (`0` for original resolution). |
| `RESUME_FROM_CHECKPOINT` | *(empty)* | Checkpoint directory to resume an interrupted run. |

### Resuming an Interrupted Run

To resume an interrupted run, set `RESUME_FROM_CHECKPOINT` to a checkpoint directory and relaunch with the same settings:

```bash
RESUME_FROM_CHECKPOINT=outputs/mtv-base-patch16-224/checkpoint-10000 \
MASTER_ADDR=<master_ip> MASTER_PORT=29500 WORLD_SIZE=4 RANK=<node_rank> \
DATA_PATH=/path/to/datacomp_parquet \
bash scripts/train_base.sh
```

This restores the model, EMA teacher, optimizer state, and step counter so that the learning-rate, teacher-temperature, and last-layer-freeze schedules continue from where they left off. Note that the streaming dataset is not fast-forwarded; the resumed run starts a new pass over the data with a fresh shuffle order.

> [!NOTE]
> `--model_path` behaves differently from `RESUME_FROM_CHECKPOINT`: it only initializes model weights from a `.safetensors` file and starts a new training run from step 0.

## 📤 Export to Hugging Face Format

After training, export a checkpoint (using the EMA DINO teacher vision backbone by default) to the standard Hugging Face `SiglipModel` format:

```bash
python export_model.py \
    --model_path outputs/mtv-base-patch16-224/checkpoint-10000/model.safetensors \
    --base_model google/siglip-base-patch16-224 \
    --output_path outputs/mtv-base-hf
```

The exported directory can be loaded directly via `SiglipModel.from_pretrained("outputs/mtv-base-hf")` and `SiglipProcessor.from_pretrained("outputs/mtv-base-hf")`.

## 📊 Evaluation

All evaluations accept a model in Hugging Face format—either a released model ID or a local output directory from `export_model.py`.

| Benchmark | Metric | Entry Point |
| :--- | :--- | :--- |
| ImageNet-1K zero-shot classification | Top-1 Accuracy | `eval/eval_imagenet.py` |
| COCO zero-shot retrieval | Recall@1 | `eval/eval_retrieval.py` |
| ADE20K linear segmentation probing | mIoU | [`eval/probes`](eval/probes) (InternVL) |
| NAVI / SPair-71k correspondence | Average Recall | [`eval/probes`](eval/probes) (Probe3D) |
| NYUv2 linear depth probing | RMSE | [`eval/probes`](eval/probes) (FiT3D) |
| VQA (MMVP, CV-Bench, RealWorldQA) | Average Score | [`eval/probes`](eval/probes) (TinyLLaVA Factory) |

The two zero-shot benchmarks run directly from this repository using the training environment.

### Zero-Shot ImageNet-1K Classification

Evaluates using the 80 CLIP prompt templates. `--imagenet_val` should point to the 50,000 validation images organized into one subdirectory per WordNet ID (`<imagenet_val>/n01440764/*.JPEG`, ...).

```bash
python -m eval.eval_imagenet \
    --model Becomebright/MTV-base-patch16-224 \
    --imagenet_val /path/to/imagenet/val
```

### Zero-Shot COCO Retrieval

Evaluates on the 5K test split of [Karpathy & Fei-Fei](https://cs.stanford.edu/people/karpathy/deepimagesent/) with five captions per image. `--ann_file` is `dataset_coco.json` from `caption_datasets.zip`, and `--image_root` points to the COCO 2014 image directory (`<image_root>/val2014/COCO_val2014_*.jpg`; only the 5,000 test images are read).

```bash
python -m eval.eval_retrieval \
    --model Becomebright/MTV-base-patch16-224 \
    --ann_file /path/to/dataset_coco.json \
    --image_root /path/to/coco
```

### Probing Evaluations

ADE20K linear segmentation probing, NYUv2 linear depth probing, NAVI / SPair-71k correspondence, and VQA are run with their original frameworks. See [`eval/probes`](eval/probes) for the patches that integrate MTV into each framework.

## 📅 Roadmap

- [x] Model
- [x] Paper
- [x] Training Code
- [x] Evaluation Code
- [ ] Data Construction Pipeline

## 📝 Citation

If you find this work useful for your research, please consider citing:

```bibtex
@inproceedings{di2026mtv,
  title={MTV: Revisiting Multi-Task Visual Representation Learning},
  author={Di, Shangzhe and Zhai, Zhonghua and Xie, Weidi},
  booktitle={ACCV},
  year={2026}
}
```

## 📄 License

- **Code**: Released under the [Apache License 2.0](LICENSE).
- **Pretrained Model Weights**: Released under the [CC-BY-NC-4.0](https://creativecommons.org/licenses/by-nc/4.0/) license (for non-commercial research use only), as the depth pseudo-labels used during pretraining are generated with Depth Anything V2 Large (licensed under CC-BY-NC-4.0).
