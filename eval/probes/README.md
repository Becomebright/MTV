# Probing Evaluations

The probing benchmarks are run with the original evaluation frameworks. Each patch in this directory adds MTV as a backbone to one of them; all of them load the model in Hugging Face format (a Hub ID such as `Becomebright/MTV-base-patch16-224`, or an `export_model.py` output directory).

| Benchmark | Framework | Commit | Patch |
| :--- | :--- | :--- | :--- |
| NAVI, SPair-71k correspondence | [Probe3D](https://github.com/mbanani/probe3d) | `a1f1464` | `probe3d.patch` |
| NYUv2 linear depth probing | [FiT3D](https://github.com/ywyue/FiT3D) | `d47dcc5` | `fit3d.patch` |
| ADE20K linear segmentation probing | [InternVL](https://github.com/OpenGVLab/InternVL) (`segmentation/`) | `2410d1d` | `internvl_segmentation.patch` |
| VQA (MMVP, CV-Bench, RealWorldQA) | [TinyLLaVA Factory](https://github.com/TinyLLaVA/TinyLLaVA_Factory) | `48a0bf1` | `tinyllava_factory.patch` |

For every framework: clone it, check out the commit, and apply the patch from the repository root. Each framework needs its own environment; the sections below list the setups we tested.

```bash
git clone <framework-url> && cd <framework>
git checkout <commit>
git apply /path/to/MTV/eval/probes/<patch>
```

## NAVI and SPair-71k (Probe3D)

The patch adds the backbone `evals/models/mtv.py` with configs `mtv_b16` / `mtv_l16`, SigLIP image normalization (`image_mean=siglip`), and the average recall for NAVI. Features are the last-layer patch tokens after the final layer norm.

**Environment.** Probe3D's `requirements.txt` pins a `transformers` release without SigLIP, so install this smaller set instead (Python 3.10):

```bash
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install transformers==4.57.1 faiss-gpu-cu12==1.8.0.2 "numpy<2" hydra-core loguru einops tqdm albumentations==1.3.1 scipy
```

**Data.** Extract [SPair-71k](https://cvlab.postech.ac.kr/research/SPair-71k/) to `data/SPair-71k` and [NAVI v1](https://github.com/google/navi) to `data/navi_v1`, then create the downsampled NAVI images with `cd data_processing && python resize_navi.py`.

Run from the repository root:

```bash
python evaluate_navi_correspondence.py backbone=mtv_b16 dataset.image_mean=siglip
python evaluate_spair_correspondence.py backbone=mtv_b16 image_mean=siglip
```

We report the `Average Recall` line for NAVI (mean over the 1 / 2 / 5 cm thresholds) and the final `Recall@0.1  view diff=all` line for SPair-71k. Override the weights with `backbone.checkpoint=/path/to/exported_model`.

## NYUv2 Linear Depth Probing (FiT3D)

The patch adds the backbone builder `utils/model_utils_mtv.py`, the configs `evaluation/baseline_configs/mtv_{b16,l16}_nyu_depth_linear_config.py`, and the launcher below. The linear head predicts 256 depth bins from the patch tokens of the second-to-last block, concatenated with the pooled token.

**Environment.** Tested with Python 3.10, `torch==2.0.0` (CUDA 11.8), `transformers==4.46.3`, `timm==0.9.10`, `numpy<2`, and the `mmcv` / `mmsegmentation` copies bundled with FiT3D. The bundled `mmcv` must be built with its CUDA ops, which needs the CUDA 11.8 compiler (`conda install -c nvidia/label/cuda-11.8.0 cuda-toolkit`) and does not compile against `torch>=2.1`:

```bash
pip install "setuptools<70"
cd mmcv && MMCV_WITH_OPS=1 FORCE_CUDA=1 pip install -e . --no-build-isolation --config-settings editable_mode=compat && cd ..
cd mmsegmentation && pip install -e . --no-build-isolation --config-settings editable_mode=compat && cd ..
```

**Data.** `eval_data/nyu` holds the training scenes of the [BTS](https://github.com/cleinc/bts) `sync.zip`, the 654 official test images (the scene folders of `official_splits/test/`, extracted with the BTS scripts), and the split files `nyu_train.txt` / `nyu_test.txt` of the [Monocular-Depth-Estimation-Toolbox](https://github.com/zhyever/Monocular-Depth-Estimation-Toolbox).

```bash
bash eval_scripts/baseline/linear_eval_depth_mtv.sh mtv_base   # or mtv_large
bash eval_scripts/baseline/linear_eval_depth_mtv.sh mtv_base /path/to/exported_model
```

The recipe is 38,400 iterations on 8 GPUs with 2 images per GPU. To use fewer GPUs, set `NGPU` (e.g. `NGPU=4 bash eval_scripts/baseline/linear_eval_depth_mtv.sh mtv_base`): the launcher scales the number of iterations accordingly, and FiT3D's `dist_eval_depth.sh` runs on GPUs `0` to `NGPU - 1`. We report the `rmse` of the final `Iter(val)` line in `work_dirs/baseline_depth_eval/nyu/<model>/<timestamp>.log`.

## ADE20K Linear Segmentation Probing (InternVL)

The patch adds the backbone `MTVVisionEncoder` and the configs `segmentation/configs/mtv/linear_mtv_{b16,l16}_576_40k_ade20k_bs32_lr4e-5_frozen.py`: a linear head on the frozen patch tokens of the last block (before the final layer norm), 576×576 crops, 40k iterations, batch size 32, learning rate 4e-5, SigLIP image normalization.

**Environment.** Tested with Python 3.11, `torch==2.6.0`, `mmsegmentation==0.30.0`, `transformers==4.57.6`, `timm`, `einops`, `numpy<2`, `yapf==0.40.1`, and `mmcv-full==1.7.2` built from source:

```bash
MMCV_WITH_OPS=1 FORCE_CUDA=1 pip install --no-build-isolation mmcv-full==1.7.2
```

`mmcv-full` 1.7.2 predates recent PyTorch releases and needs two one-line edits in the installed package, otherwise the first training step and the distributed evaluation fail:

- `mmcv/parallel/_functions.py`: replace `_get_stream(device)` with `_get_stream(torch.device('cuda', device))`.
- `mmcv/parallel/distributed.py`: in `_run_ddp_forward`, replace the `module_to_run = ...` statement with `module_to_run = self.module`.

**Data.** Extract [ADE20K](http://data.csail.mit.edu/places/ADEchallenge/ADEChallengeData2016.zip) to `segmentation/data/ade/ADEChallengeData2016`.

The configs use 4 images per GPU, so run on 8 GPUs from `segmentation/` (with fewer GPUs, keep the total batch size at 32, e.g. `--cfg-options data.samples_per_gpu=8` on 4 GPUs):

```bash
torchrun --nproc_per_node=8 train.py configs/mtv/linear_mtv_b16_576_40k_ade20k_bs32_lr4e-5_frozen.py \
    --launcher pytorch --deterministic --work-dir work_dirs/mtv_b16
```

Override the weights with `--cfg-options model.backbone.model_name_or_path=/path/to/exported_model`. We report the `mIoU` of the final `Iter(val)` line (after 40k iterations) in `<work-dir>/<timestamp>.log`.

## VQA (TinyLLaVA Factory)

The frozen MTV encoder is paired with Qwen2.5-3B through a 2-layer MLP connector (features from the second-to-last layer). The connector is pretrained on LLaVA-558K, then the connector and the LLM are fine-tuned on LLaVA-NeXT-779K. The patch adds the training script and the MMVP / CV-Bench evaluation scripts, and makes the chat templates and the trainer work with Python 3.11 and image-only training data.

**Environment.** Tested with Python 3.11 and the framework's own pins (`transformers==4.40.1`) on `torch==2.0.1` (CUDA 11.8), plus `flash-attn==2.5.8`. Install the framework with `pip install -e . "fastapi<0.100"`. RealWorldQA is evaluated with [lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval) `v0.3.0`, installed into the same environment without its dependencies so that it does not upgrade `torch` and `transformers`:

```bash
git clone -b v0.3.0 https://github.com/EvolvingLMMs-Lab/lmms-eval && pip install --no-deps -e lmms-eval
pip install datasets==2.16.1 "fsspec<=2023.10.0" loguru sacrebleu evaluate sqlitedict==2.1.0 tenacity==8.3.0 pytablewriter jsonlines numexpr
```

**Data.** `datasets/Pretrain` holds `blip_laion_cc_sbu_558k.json` and the extracted images of [LLaVA-Pretrain](https://huggingface.co/datasets/liuhaotian/LLaVA-Pretrain); `datasets/Instruct` holds `llava_next_779k.json` and `images/`, converted from [LLaVA-NeXT-Data](https://huggingface.co/datasets/lmms-lab/LLaVA-NeXT-Data) (779K samples) with the snippet on its dataset card; `datasets/MMVP` and `datasets/CVBench` hold [MMVP](https://huggingface.co/datasets/MMVP/MMVP) and [CV-Bench](https://huggingface.co/datasets/nyu-visionx/CV-Bench).

The training script uses 8 GPUs by default (global batch size 256 for pretraining and 128 for fine-tuning); set `GPUS` and pass e.g. `--gradient_accumulation_steps 2` to keep them with fewer GPUs.

```bash
export RUN_NAME=mtv_b16-qwen2.5_3b
VT_VERSION=siglip:Becomebright/MTV-base-patch16-224 bash scripts/train/qwen2/train_mtv_qwen2.5_3b.sh

python -m tinyllava.eval.eval_mmvp --model-path checkpoints/$RUN_NAME/finetune --answers-file logs/$RUN_NAME/mmvp.jsonl
python -m tinyllava.eval.eval_cvbench --model-path checkpoints/$RUN_NAME/finetune --answers-file logs/$RUN_NAME/cvbench.csv

python -m lmms_eval --model tinyllava \
    --model_args pretrained=checkpoints/$RUN_NAME/finetune,conv_mode=qwen2_base \
    --gen_kwargs do_sample=False --seed 2025 --tasks realworldqa --batch_size 1 --output_path ./logs/

python -m tinyllava.eval.eval_vqa_average --mmvp logs/$RUN_NAME/mmvp.jsonl \
    --cvbench logs/$RUN_NAME/cvbench.csv --realworldqa logs/${RUN_NAME}__finetune
```

The last command prints the four vision-centric scores of [Cambrian-1](https://arxiv.org/abs/2406.16860) (MMVP, CV-Bench 2D, CV-Bench 3D, RealWorldQA) and their average, which is the VQA score we report.
