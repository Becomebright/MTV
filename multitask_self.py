import math
import os
from dataclasses import dataclass, field
from typing import Optional

import torch
import transformers
from transformers import SiglipConfig, SiglipProcessor
from transformers.trainer import TRAINER_STATE_NAME, TrainerState
from safetensors.torch import load_file
from logzero import logger, loglevel, INFO, DEBUG, WARNING

import dataset
from networks import SiglipEncoder
from networks.depth import ScaleAndShiftInvariantLoss, DPTHead
from networks.siglip.utils import siglip_loss_global
from my_trainer import MyTrainer, MyTrainerCallback


class SiglipSelf(torch.nn.Module):
    supports_report_metrics: bool = True

    def __init__(self, options):
        super().__init__()

        self.opt = options

        # Backbone
        self.encoder = SiglipEncoder(options)

        # VL
        if not options['train_vl']:
            del self.encoder.encoder.text_model
            del self.encoder.encoder.logit_scale
            del self.encoder.encoder.logit_bias

        # Depth
        if options['train_depth']:
            self.depth_head = DPTHead(
                in_channels=self.encoder.hidden_size,
                features=128,
                out_channels=[96, 192, 384, 768],
                patch_size=self.encoder.patch_size,
            )
            self.depth_loss = ScaleAndShiftInvariantLoss()
            # Four evenly spaced taps: [2, 5, 8, 11] for ViT-Base, [5, 11, 17, 23] for ViT-Large
            step = self.encoder.encoder.vision_model.config.num_hidden_layers // 4
            self.intermediate_layer_idx = [step * (i + 1) - 1 for i in range(4)]

    def forward(self, inputs, **kwargs):
        report_dict = {}
        loss = 0.0

        global_crops = inputs['global_crops']  # (B, 3, H, W)
        global_cls_tokens, features = self.encoder.forward_vision_with_hidden_states(global_crops)

        # Self-supervised (DINOv2 + iBOT + KoLeo)
        if self.opt['train_dinov2']:
            logger.debug('Task: DINOv2')
            dino_local_crops_loss, ibot_patch_loss, koleo_loss = self.encoder.forward_dinov2(
                student_global_cls_tokens=global_cls_tokens,
                **inputs,
            )
            loss += dino_local_crops_loss * 1.0 + ibot_patch_loss * 2.0 + koleo_loss * 0.1
            report_dict['dino_loss'] = dino_local_crops_loss
            report_dict['ibot_loss'] = ibot_patch_loss
            report_dict['koleo_loss'] = koleo_loss
            report_dict['teacher_temp'] = self.encoder.teacher_temp

        # Vision-Language contrastive (SigLIP)
        if self.opt['train_vl']:
            logger.debug('Task: VL')
            vl_loss = self.compute_vl_loss(global_cls_tokens, inputs['input_ids'])
            loss += vl_loss
            report_dict['vl_loss'] = vl_loss
            report_dict['logit_scale'] = self.encoder.encoder.logit_scale.exp()

        # Dense depth estimation (DPT)
        if self.opt['train_depth']:
            logger.debug('Task: Depth')
            # Disable bf16 autocast for numerical stability in SSI depth loss
            with torch.amp.autocast(device_type=global_crops.device.type, enabled=False):
                intermediate_features = [features[i].float() for i in self.intermediate_layer_idx]
                pred_depth = self.depth_head(
                    intermediate_features,
                    patch_h=global_crops.shape[2] // self.encoder.patch_size,
                    patch_w=global_crops.shape[3] // self.encoder.patch_size,
                )
                depth_loss = self.depth_loss(pred_depth, inputs['depth'].float())
            loss += depth_loss * 1.0
            report_dict['depth_loss'] = depth_loss

        # Region-level concept localization (CLOC)
        if self.opt['train_cloc']:
            logger.debug('Task: CLOC')
            if inputs['class_name'].shape[0] == 0:
                class_embeds = features[-1].new_zeros((0, self.encoder.hidden_size))
            else:
                class_embeds = self.encoder.encode_text(inputs['class_name'])
            cloc_loss = self.encoder.forward_cloc(features[-1], class_embeds, inputs['bbox'])
            loss += cloc_loss * 1.0
            report_dict['cloc_loss'] = cloc_loss

        if self.opt['local_rank'] in (-1, 0):
            detached_metrics = {
                k: v.detach() if torch.is_tensor(v) else v for k, v in report_dict.items()
            }
            self.report_metrics(
                loss=loss.detach(),
                learning_rate=self.opt['learning_rate'],
                **detached_metrics,
            )

        return {'loss': loss}

    def compute_vl_loss(self, image_embeds, input_ids):
        # Clamp to 4.6052 = ln(100), as in the original CLIP/SigLIP paper.
        with torch.no_grad():
            self.encoder.encoder.logit_scale.clamp_(0, math.log(100))

        text_embeds = self.encoder.encode_text(input_ids)
        image_embeds = image_embeds / image_embeds.norm(p=2, dim=-1, keepdim=True)
        text_embeds = text_embeds / text_embeds.norm(p=2, dim=-1, keepdim=True)

        return siglip_loss_global(
            text_embeds,
            image_embeds,
            self.encoder.encoder.logit_scale,
            self.encoder.encoder.logit_bias,
            varlen=False,
        )

    def predict_depth(self, images):
        """Predict depth map from input images."""
        features = self.encoder.encode_image_dense(images)
        with torch.amp.autocast(device_type=images.device.type, enabled=False):
            intermediate_features = [features[i].float() for i in self.intermediate_layer_idx]
            pred_depth = self.depth_head(
                intermediate_features,
                images.shape[2] // self.encoder.patch_size,
                images.shape[3] // self.encoder.patch_size,
            )
        return pred_depth


@dataclass
class ModelArguments:
    model_path: Optional[str] = field(
        default=None,
        metadata={
            "help": "Path to a safetensors checkpoint to initialize model weights from (weights only). "
            "To continue an interrupted run, use --resume_from_checkpoint instead."
        },
    )


@dataclass
class DataArguments:
    data_path: str = field(default="data/datacomp", metadata={"help": "Comma-separated path(s) to parquet dataset directories"})
    depth_size: int = field(default=518, metadata={"help": "Stored pseudo-depth resolution (H=W). Set 0 if stored at original image size."})
    max_samples: Optional[int] = field(default=None, metadata={"help": "Optional cap on number of training samples"})
    shuffle_buffer_size: int = field(default=4000, metadata={"help": "Streaming shuffle buffer size"})


@dataclass
class TrainingArguments(transformers.TrainingArguments):
    pretrained_model: str = field(
        default='google/siglip-base-patch16-224',
        metadata={"help": "Hugging Face model ID or local path for SigLIP architecture/initialization"},
    )
    remove_unused_columns: bool = field(default=False)
    report_to: str = field(default="none", metadata={"help": "Logging integration (e.g., tensorboard, wandb, none)"})
    train_depth: bool = field(default=False, metadata={"help": "Enable dense depth estimation objective"})
    train_vl: bool = field(default=False, metadata={"help": "Enable vision-language contrastive objective"})
    freeze_text: bool = field(default=False, metadata={"help": "Freeze text encoder weights"})
    train_dinov2: bool = field(default=False, metadata={"help": "Enable DINOv2 local-to-global self-distillation"})
    train_ibot: bool = field(default=False, metadata={"help": "Enable iBOT masked patch modeling loss"})
    train_koleo: bool = field(default=False, metadata={"help": "Enable KoLeo regularization loss"})
    train_cloc: bool = field(default=False, metadata={"help": "Enable region-level concept localization (CLOC) loss"})
    from_scratch: bool = field(default=True, metadata={"help": "Train from random initialization instead of pretrained weights"})


def train():
    parser = transformers.HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()
    # Only the main process logs below WARNING, so no call site needs its own rank check
    if training_args.process_index != 0:
        loglevel(WARNING)
    else:
        loglevel(DEBUG if training_args.log_level == 'debug' else INFO)

    # Objective dependencies
    if training_args.train_cloc and not training_args.train_vl:
        raise ValueError(
            "--train_cloc requires --train_vl: CLOC shares the text encoder and logit scale/bias "
            "with the vision-language objective."
        )
    if (training_args.train_ibot or training_args.train_koleo) and not training_args.train_dinov2:
        raise ValueError(
            "--train_ibot and --train_koleo require --train_dinov2: both losses are computed "
            "inside the DINOv2 self-distillation branch."
        )

    if training_args.from_scratch and training_args.train_vl:
        assert not training_args.freeze_text, "freeze_text must be False when training from scratch"

    processor = SiglipProcessor.from_pretrained(training_args.pretrained_model)
    vision_config = SiglipConfig.from_pretrained(training_args.pretrained_model).vision_config
    height = processor.image_processor.size['height']
    width = processor.image_processor.size['width']
    assert height == width, f"height and width must be equal, got {height} and {width}"

    # Resume: --resume_from_checkpoint restores model, EMA teacher, optimizer and step counter (and thereby all
    # step-indexed schedules). The streaming dataset cannot be fast-forwarded cheaply: the Trainer would re-decode
    # every batch seen so far, and stops outright once that exceeds one pass over the data. So instead of skipping,
    # start a fresh pass, shuffled with a seed that no earlier segment of the run has used.
    resume_step = 0
    if training_args.resume_from_checkpoint:
        state_file = os.path.join(training_args.resume_from_checkpoint, TRAINER_STATE_NAME)
        assert os.path.isfile(state_file), f"Not a Trainer checkpoint directory: {training_args.resume_from_checkpoint}"
        resume_step = TrainerState.load_from_json(state_file).global_step
        training_args.ignore_data_skip = True
        logger.info(f"Resuming from {training_args.resume_from_checkpoint} at step {resume_step}")

    # Dataset
    training_args.accelerator_config.dispatch_batches = False
    depth_shape = (
        (data_args.depth_size, data_args.depth_size)
        if training_args.train_depth and data_args.depth_size and data_args.depth_size > 0
        else None
    )

    datacomp_dataset = dataset.get_datacomp_dataset(
        data_args.data_path.split(','),
        image_size=height,
        max_samples=data_args.max_samples,
        get_depth=training_args.train_depth,
        depth_shape=depth_shape,
        get_bbox=training_args.train_cloc,
        shuffle_buffer_size=data_args.shuffle_buffer_size,
        shuffle_seed=resume_step,
    )
    data_collator = dataset.RecapDataCompDataCollator(
        processor,
        dinov2=training_args.train_dinov2,
        get_depth=training_args.train_depth,
        get_bbox=training_args.train_cloc,
        patch_size=vision_config.patch_size,
    )

    # Model
    options = {**vars(data_args), **vars(training_args), **vars(model_args)}
    model = SiglipSelf(options)

    if options['train_vl'] and options['freeze_text']:
        model.encoder.encoder.text_model.requires_grad_(False)

    def millions(module, trainable_only=False):
        return sum(p.numel() for p in module.parameters() if p.requires_grad or not trainable_only) / 1e6

    logger.info(f"Trainable parameters: {millions(model, trainable_only=True):.2f}M")
    logger.info(f"Total parameters: {millions(model):.2f}M")
    logger.info(f"├── Vision Encoder: {millions(model.encoder.encoder.vision_model):.2f}M")
    if options['train_dinov2']:
        logger.info(f"├── DINO Head: {millions(model.encoder.dino_head):.2f}M")
        if options['train_ibot']:
            logger.info(f"├── iBOT Head: {millions(model.encoder.ibot_head):.2f}M")
        logger.info(f"├── Vision Teacher: {millions(model.encoder.teacher):.2f}M")
    if options['train_vl']:
        logger.info(f"├── Text Encoder: {millions(model.encoder.encoder.text_model):.2f}M")
    if options['train_depth']:
        logger.info(f"├── Depth Head: {millions(model.depth_head):.2f}M")
    if options['train_cloc']:
        logger.info(f"├── CLOC Head: {millions(model.encoder.cloc_head):.2f}M")

    if options['model_path'] is not None:
        state_dict = load_file(options['model_path'], device="cpu")
        missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
        logger.info(f"Initializing weights from {options['model_path']}")
        logger.info(f"missing_keys: {missing_keys}")
        logger.info(f"unexpected_keys: {unexpected_keys}")

    # Trainer
    trainer = MyTrainer(
        model=model,
        train_dataset=datacomp_dataset,
        data_collator=data_collator,
        args=training_args,
        callbacks=[MyTrainerCallback],
    )

    trainer.train(resume_from_checkpoint=training_args.resume_from_checkpoint)
    trainer.save_state()


if __name__ == "__main__":
    train()
