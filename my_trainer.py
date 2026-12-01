from functools import partial

import numpy as np
import torch
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader
from transformers import TrainerCallback, set_seed
from hf_mtask_trainer import HfMultiTaskTrainer
from logzero import logger


def seed_worker(worker_id, num_workers, rank):
    """Seed a dataloader worker differently on every rank.

    PyTorch seeds worker i with `base_seed + i`, and `base_seed` is the same on all ranks, so without this every GPU
    would draw the same augmentations and iBOT masks.
    """
    set_seed(torch.initial_seed() % 2**32 + num_workers * rank)


class MyTrainer(HfMultiTaskTrainer):
    def get_train_dataloader(self):
        if self.train_dataset is None:
            raise ValueError("Trainer: training requires a train_dataset.")

        dataloader_params = {
            "batch_size": self.args.per_device_train_batch_size,
            "collate_fn": self.data_collator,
            "num_workers": self.args.dataloader_num_workers,
            "pin_memory": self.args.dataloader_pin_memory,
            "persistent_workers": self.args.dataloader_persistent_workers,
            "drop_last": True,
            "worker_init_fn": partial(
                seed_worker, num_workers=self.args.dataloader_num_workers, rank=self.args.process_index
            ),
        }
        return self.accelerator.prepare(DataLoader(self.train_dataset, **dataloader_params))

    def create_optimizer(self):
        """Setup optimizer with parameter groups for patch_embedding LR scaling and weight decay."""
        if self.optimizer is None:
            decay_parameters = self.get_decay_parameter_names(self.model)

            optimizer_grouped_parameters = []
            for name, param in self.model.named_parameters():
                if not param.requires_grad:
                    continue
                group = {
                    "params": param,
                    "is_last_layer": "last_layer" in name,
                    "lr_multiplier": 0.2 if "patch_embedding" in name else 1.0,
                    "wd_multiplier": 0.0
                    if (name not in decay_parameters or name.endswith(".bias") or "norm" in name or "gamma" in name)
                    else 1.0,
                    "name": name,
                }
                optimizer_grouped_parameters.append(group)
                logger.debug(f'{name}: lr_multiplier={group["lr_multiplier"]}, wd_multiplier={group["wd_multiplier"]}')

            optimizer_cls, optimizer_kwargs = (
                self.optimizer_cls_and_kwargs
                if self.optimizer_cls_and_kwargs is not None
                else self.get_optimizer_cls_and_kwargs(self.args, self.model)
            )
            self.optimizer = optimizer_cls(optimizer_grouped_parameters, **optimizer_kwargs)

        return self.optimizer

    def create_scheduler(self, num_training_steps: int, optimizer: torch.optim.Optimizer = None):
        """Use a no-op scheduler so MyTrainerCallback has sole control over per-step LR updates."""
        if self.lr_scheduler is None:
            opt = self.optimizer if optimizer is None else optimizer
            self.lr_scheduler = LambdaLR(opt, lambda _: 1.0)
            self._created_lr_scheduler = True
        return self.lr_scheduler


def apply_optim_scheduler(optimizer, lr, wd, last_layer_lr):
    for param_group in optimizer.param_groups:
        is_last_layer = param_group["is_last_layer"]
        lr_multiplier = param_group["lr_multiplier"]
        wd_multiplier = param_group["wd_multiplier"]
        param_group["weight_decay"] = wd * wd_multiplier
        param_group["lr"] = (last_layer_lr if is_last_layer else lr) * lr_multiplier


class ConstantWithWarmupScheduler:
    def __init__(self, base_value, total_iters, warmup_iters=0, start_warmup_value=0, freeze_iters=0):
        self.base_value = base_value
        self.total_iters = total_iters

        freeze_schedule = np.zeros((freeze_iters,))
        warmup_schedule = np.linspace(start_warmup_value, base_value, warmup_iters)

        remaining = max(total_iters - warmup_iters - freeze_iters, 0)
        constant_schedule = np.ones((remaining,)) * base_value
        self.schedule = np.concatenate((freeze_schedule, warmup_schedule, constant_schedule))

        assert len(self.schedule) == self.total_iters, (
            f"len(self.schedule): {len(self.schedule)}, self.total_iters: {self.total_iters}"
        )

    def __getitem__(self, it):
        if it >= self.total_iters:
            return self.base_value
        return self.schedule[it]


TEACHER_EMA_MOMENTUM = 0.999


class MyTrainerCallback(TrainerCallback):
    def on_init_end(self, args, state, control, **kwargs):
        total_iters = args.max_steps
        warmup_iters = min(args.warmup_steps, total_iters)

        self.lr_schedule = ConstantWithWarmupScheduler(
            base_value=args.learning_rate,
            total_iters=total_iters,
            warmup_iters=warmup_iters,
        )
        # Freeze DINO head's last layer during warmup
        self.last_layer_lr_schedule = ConstantWithWarmupScheduler(
            base_value=args.learning_rate,
            total_iters=total_iters,
            freeze_iters=warmup_iters,
        )
        self.teacher_temp_schedule = ConstantWithWarmupScheduler(
            base_value=0.07,
            total_iters=warmup_iters,
            warmup_iters=warmup_iters,
            start_warmup_value=0.04,
        )

    def on_step_begin(self, args, state, control, **kwargs):
        global_step = state.global_step
        model = kwargs['model']
        optimizer = kwargs['optimizer']

        lr = model.opt['learning_rate'] = float(self.lr_schedule[global_step])  # reported by the model for logging
        last_layer_lr = float(self.last_layer_lr_schedule[global_step])
        apply_optim_scheduler(optimizer, lr, args.weight_decay, last_layer_lr)

        if args.train_dinov2:
            model.encoder.teacher_temp = float(self.teacher_temp_schedule[global_step])

    def on_step_end(self, args, state, control, **kwargs):
        if args.train_dinov2:
            kwargs['model'].encoder.update_teacher(TEACHER_EMA_MOMENTUM)
