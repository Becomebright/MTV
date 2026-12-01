import io
import html
import string
from itertools import chain
from functools import partial

import ftfy
import torch
import numpy as np
from PIL import Image, ImageFile
from datasets import load_dataset, concatenate_datasets
from logzero import logger

from .dinov2_utils import DataAugmentationDINO, DINOv2DataCollator

ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None
Image.preinit()
Image._initialized = 2


class RecapDataCompDataCollator:
    def __init__(self, processor, dinov2=False, get_depth=False, get_bbox=False, patch_size=16):
        self.processor = processor
        self.dinov2 = dinov2
        self.get_depth = get_depth
        self.get_bbox = get_bbox
        if dinov2:
            self.dinov2_collator = DINOv2DataCollator(
                img_size=processor.image_processor.size['height'],
                patch_size=patch_size,
            )

    def __call__(self, samples):
        captions = [clean_canonicalize(sample['caption']) for sample in samples]
        input_ids = self.processor.tokenizer(
            captions, padding='max_length', truncation=True, max_length=64, return_tensors="pt"
        )['input_ids']

        outputs = {
            'inputs': {
                'input_ids': input_ids,
                'global_crops': torch.stack([sample['global_crops'] for sample in samples]),
            }
        }

        if self.dinov2:
            n_local_crops = len(samples[0]["local_crops"])
            outputs['inputs']['local_crops'] = torch.stack(
                [sample['local_crops'][i] for i in range(n_local_crops) for sample in samples]
            )
            outputs['inputs'].update(self.dinov2_collator(samples))

        if self.get_depth:
            outputs['inputs']['depth'] = torch.cat([sample['depth'] for sample in samples], dim=0)

        if self.get_bbox:
            outputs['inputs']['bbox'] = [sample['bbox'] if 'bbox' in sample else None for sample in samples]
            class_name = [sample['class_name'] if 'class_name' in sample else [] for sample in samples]
            class_name = list(chain.from_iterable(class_name))
            if class_name:
                outputs['inputs']['class_name'] = self.processor.tokenizer(
                    class_name, padding='max_length', truncation=True, max_length=64, return_tensors="pt"
                )['input_ids']
            else:
                outputs['inputs']['class_name'] = torch.empty((0, 64), dtype=torch.long)

        return outputs


def canonicalize_text(
    text,
    *,
    trans_punctuation: dict = str.maketrans("", "", string.punctuation),
):
    """Returns canonicalized `text` (lowercase and punctuation removed).

    Adapted from google-research/big_vision.
    """
    text = text.replace("_", " ").translate(trans_punctuation).lower()
    return " ".join(text.split()).strip()


def basic_clean(text):
    text = ftfy.fix_text(text)
    text = html.unescape(html.unescape(text))
    return text.strip()


def clean_canonicalize(x):
    return canonicalize_text(basic_clean(x))


def decode(sample, transform, get_depth=False, depth_shape=None, get_bbox=False):
    raw_img = sample['image']
    if isinstance(raw_img, (bytes, bytearray)):
        with io.BytesIO(raw_img) as buffer:
            img = Image.open(buffer)
            img.load()
    elif isinstance(raw_img, Image.Image):
        img = raw_img
    else:
        raise TypeError(f"Unsupported image type: {type(raw_img)}")

    if img.mode == 'P':
        img = img.convert('RGBA').convert('RGB')
    elif img.mode != 'RGB':
        img = img.convert('RGB')
    inputs = {'image': img}

    if get_depth:
        with io.BytesIO(sample['depth']) as buffer:
            depth_np = np.load(buffer).astype(np.float32)
        if depth_shape is None:
            depth_np = depth_np.reshape((img.height, img.width))
        else:
            depth_np = depth_np.reshape(depth_shape)
        inputs['depth'] = torch.from_numpy(depth_np).unsqueeze(0)  # (1, H_d, W_d)

    grounding = sample.get('grounding') if get_bbox else None
    if get_bbox and grounding and len(grounding) > 0:
        inputs['bbox'] = torch.tensor([x['bbox'] for x in grounding], dtype=torch.float32)
        sample['class_name'] = [x['class_name'].lower().strip() for x in grounding]

    sample.update(transform(inputs))

    if get_bbox:
        if not grounding or len(grounding) == 0:
            sample = {k: v for k, v in sample.items() if k not in ['bbox', 'class_name', 'bbox_valid_mask']}
            return sample

        bbox_valid_mask = sample['bbox_valid_mask']
        valid_indices = torch.nonzero(bbox_valid_mask, as_tuple=False).squeeze(1)
        if valid_indices.numel() == 0:
            sample = {k: v for k, v in sample.items() if k not in ['bbox', 'class_name', 'bbox_valid_mask']}
            return sample
        if valid_indices.numel() > 4:  # sample up to 4 bboxes per image
            valid_indices = valid_indices[torch.randperm(valid_indices.numel())[:4]]
        sample['bbox'] = sample['bbox'][valid_indices]
        sample['class_name'] = [sample['class_name'][i] for i in valid_indices.tolist()]
        assert sample['bbox'].shape[0] == len(sample['class_name']), (
            f"bbox shape: {sample['bbox'].shape}, class_name length: {len(sample['class_name'])}"
        )

    return sample


def get_datacomp_dataset(
    data_root,
    image_size=224,
    max_samples=None,
    get_depth=False,
    depth_shape=None,
    get_bbox=False,
    shuffle_buffer_size=4_000,
    shuffle_seed=0,
):
    transform = DataAugmentationDINO(
        global_crops_scale=(0.6, 1.0),
        local_crops_scale=(0.05, 0.4),  # follow SILC
        local_crops_number=6,  # follow TIPS
        global_crops_size=image_size,
        local_crops_size=image_size // 2,
    )

    logger.info(f"Loading dataset(s) from: {data_root}")
    if len(data_root) > 1:
        data = concatenate_datasets([
            load_dataset(x, split="train", streaming=True) for x in data_root
        ])
    else:
        data = load_dataset(data_root[0], split="train", streaming=True)

    remove_cols = []
    if not get_depth and data.column_names and 'depth' in data.column_names:
        remove_cols.append('depth')

    if max_samples is not None:
        data = data.take(max_samples)

    if shuffle_buffer_size and shuffle_buffer_size > 0:
        data = data.shuffle(buffer_size=shuffle_buffer_size, seed=shuffle_seed)

    data = data.map(
        partial(decode, transform=transform, get_depth=get_depth, depth_shape=depth_shape, get_bbox=get_bbox),
        remove_columns=remove_cols,
    )
    return data
