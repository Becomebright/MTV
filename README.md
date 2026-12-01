# MTV: Revisiting Multi-Task Visual Representation Learning

[*Shangzhe Di*](https://dszdsz.cn/), [*Zhonghua Zhai*](), [*Weidi Xie*](https://weidixie.github.io/)

Official implementation of **MTV**, a multi-task visual pretraining framework designed to bridge the gap between global semantic understanding and fine-grained spatial reasoning.

[![arXiv](https://img.shields.io/badge/arXiv-2601.13886-b31b1b.svg)](https://arxiv.org/abs/2601.13886)
[![Hugging Face Models](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-yellow)](https://huggingface.co/collections/Becomebright/mtv)

## 💡 Overview

MTV jointly optimizes a shared encoder across vision-language contrastive, self-supervised, and dense spatial objectives, by leveraging expert models to synthesize structured pseudo-labels at scale.

<img src="assets/radar_large.png" width="50%">

<img src="assets/table.png" width="80%">

## 🔥 News

- **[Nov 2026]** Training code is now released!
- **[Jan 2026]** Pretrained models are now available on Hugging Face!

## 🤗 Model Zoo

[[MTV-base-patch16-224]](https://huggingface.co/Becomebright/MTV-base-patch16-224) | [[MTV-large-patch16-256]](https://huggingface.co/Becomebright/MTV-large-patch16-256)

## 🚀 Quick Start

Our models are built on the SigLIP architecture and are compatible with the `transformers` library.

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

> **PyTorch ≥ 2.6 is required to resume from a checkpoint**: recent `transformers` releases refuse to load the optimizer state (`optimizer.pt`) with older PyTorch versions.

> **Optional (`xformers`)**: `xformers` is **not required**. If installed, `networks/dinov2/ibot_patch_loss.py` automatically uses `xformers.ops.cross_entropy` to reduce memory usage; otherwise it falls back to standard PyTorch.

## 📦 Data Preparation

Training reads sharded Parquet files in streaming mode via Hugging Face `datasets`. Each sample follows the schema below:

| Field | Type | Required When | Description |
| :--- | :--- | :--- | :--- |
| `image` | `bytes` | Always | Encoded image bytes (JPEG/PNG). |
| `caption` | `string` | `--train_vl True` | Image caption text. |
| `depth` | `bytes` | `--train_depth True` | Pseudo-depth map saved via `numpy.save` (`float16`/`float32`, shape `(H, W)`). Specify `--depth_size 518` (default for Depth Anything V2) or `--depth_size 0` if saved at original image resolution. |
| `grounding` | `list[dict]` | `--train_cloc True` | List of region annotations `{"bbox": [x1, y1, x2, y2], "class_name": str}` in pixel coordinates. |

> **Number of Parquet files**: files are distributed across GPUs and then across dataloader workers, so each GPU should receive at least as many files as it has dataloader workers (i.e. at least `number of GPUs × --dataloader_num_workers` files in total; the training scripts use 8 workers). With fewer files, only as many workers as files are started and `--max_samples` yields fewer samples than requested.

### Quick Smoke Test with Synthetic Data

To verify your environment and full multi-task training loop (VL + DINOv2/iBOT/KoLeo + Depth + CLOC) on a single GPU without downloading DataComp:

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

MTV jointly optimizes:
- **Vision-Language Contrastive (`--train_vl`)**: Global SigLIP loss across ranks.
- **Self-Supervised (`--train_dinov2`, `--train_ibot`, `--train_koleo`)**: Local-to-global DINOv2 distillation, iBOT masked patch modeling, and KoLeo regularization with an EMA teacher.
- **Dense Depth Estimation (`--train_depth`)**: Multi-scale DPT head with scale-and-shift-invariant loss.
- **Region-Level Concept Localization (`--train_cloc`)**: Attention-pooled region-text alignment with positional prompt tokens.

> **Objective dependencies**: `--train_cloc` requires `--train_vl` (CLOC shares the text encoder and logit scale/bias with the vision-language objective), and `--train_ibot` / `--train_koleo` require `--train_dinov2`. Training exits with an error at startup if these are not met.

### MTV-Base (`patch16-224`, 100M samples × 32 epochs, global batch size 8192)

```bash
# Example for 4 nodes × 8 GPUs (4 * 8 * 256 = 8192)
MASTER_ADDR=<master_ip> MASTER_PORT=29500 WORLD_SIZE=4 RANK=<node_rank> \
DATA_PATH=/path/to/datacomp_parquet \
bash scripts/train_base.sh
```

### MTV-Large (`patch16-256`, 100M samples × 32 epochs, global batch size 6144)

```bash
# Example for 8 nodes × 8 GPUs (8 * 8 * 96 = 6144)
MASTER_ADDR=<master_ip> MASTER_PORT=29500 WORLD_SIZE=8 RANK=<node_rank> \
DATA_PATH=/path/to/datacomp_parquet \
bash scripts/train_large.sh
```

> All scripts default to Hugging Face model configs (`google/siglip-base-patch16-224` / `google/siglip-large-patch16-256`) and train from scratch (`--from_scratch True`). Override `PRETRAINED_MODEL` with a local path if training offline.

### Resuming an Interrupted Run

Set `RESUME_FROM_CHECKPOINT` to a checkpoint directory and relaunch with the same settings:

```bash
RESUME_FROM_CHECKPOINT=outputs/mtv-base-patch16-224/checkpoint-10000 \
MASTER_ADDR=<master_ip> MASTER_PORT=29500 WORLD_SIZE=4 RANK=<node_rank> \
DATA_PATH=/path/to/datacomp_parquet \
bash scripts/train_base.sh
```

This restores the model, EMA teacher, optimizer state, and step counter, so the learning-rate, teacher-temperature, and last-layer-freeze schedules continue where they left off. The streaming dataset is not fast-forwarded: the resumed run starts a new pass over the data with a fresh shuffle order.

> `--model_path` is different: it only initializes model weights from a `.safetensors` file and starts a new run from step 0.

## 📤 Export to Hugging Face Format

After training, export the checkpoint (using the EMA DINO teacher vision backbone by default) to standard Hugging Face `SiglipModel` format:

```bash
python export_model.py \
    --model_path outputs/mtv-base-patch16-224/checkpoint-10000/model.safetensors \
    --base_model google/siglip-base-patch16-224 \
    --output_path outputs/mtv-base-hf
```

The exported directory can be loaded directly with `SiglipModel.from_pretrained("outputs/mtv-base-hf")` and `SiglipProcessor.from_pretrained("outputs/mtv-base-hf")`.

## 📅 Roadmap

- [x] Model
- [x] Paper
- [x] Training Code
- [ ] Evaluation Code

## 📝 Citation

If you find this work useful, please consider citing:
```bibtex
@inproceedings{di2026mtv,
  title={MTV: Revisiting Multi-Task Visual Representation Learning},
  author={Di, Shangzhe and Zhai, Zhonghua and Xie, Weidi},
  booktitle={Proceedings of the Asian Conference on Computer Vision (ACCV)},
  year={2026}
}
```
