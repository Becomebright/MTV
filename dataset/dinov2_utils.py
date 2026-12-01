# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

import random
import math
from typing import Sequence

import torch
import numpy as np
from torchvision import transforms


# Use SigLIP's default normalization
DEFAULT_MEAN = (0.5, 0.5, 0.5)
DEFAULT_STD = (0.5, 0.5, 0.5)


def make_normalize_transform(
    mean: Sequence[float] = DEFAULT_MEAN,
    std: Sequence[float] = DEFAULT_STD,
) -> transforms.Normalize:
    return transforms.Normalize(mean=mean, std=std)


class MyRandomResizedCrop(transforms.RandomResizedCrop):
    """Apply the same random resized crop synchronously to image, depth, and bboxes."""

    def forward(self, imgs):
        img_h, img_w = imgs['image'].height, imgs['image'].width
        i, j, h, w = self.get_params(imgs['image'], self.scale, self.ratio)

        out = {}
        for k, img in imgs.items():
            if k == 'bbox':  # (N, 4) xyxy
                target_h, target_w = self.size
                scale_x = target_w / w
                scale_y = target_h / h

                bboxes = img.clone().float()
                bboxes[:, 0] = (bboxes[:, 0] - j).clamp_(0, w) * scale_x  # x1
                bboxes[:, 2] = (bboxes[:, 2] - j).clamp_(0, w) * scale_x  # x2
                bboxes[:, 1] = (bboxes[:, 1] - i).clamp_(0, h) * scale_y  # y1
                bboxes[:, 3] = (bboxes[:, 3] - i).clamp_(0, h) * scale_y  # y2
                img = bboxes.to(img.dtype)
            elif k == 'depth' and img.shape[-2:] != (img_h, img_w):
                dh, dw = img.shape[-2], img.shape[-1]
                di = min(max(int(round(i * dh / img_h)), 0), dh - 1)
                dj = min(max(int(round(j * dw / img_w)), 0), dw - 1)
                dh_c = max(1, min(int(round(h * dh / img_h)), dh - di))
                dw_c = max(1, min(int(round(w * dw / img_w)), dw - dj))
                img = transforms.functional.resized_crop(
                    img, di, dj, dh_c, dw_c, self.size, self.interpolation, antialias=self.antialias
                )
            else:  # PIL image or matching-resolution dense map
                img = transforms.functional.resized_crop(
                    img, i, j, h, w, self.size, self.interpolation, antialias=self.antialias
                )
            out[k] = img
        return out


class MyRandomHorizontalFlip(transforms.RandomHorizontalFlip):
    """Apply the same random horizontal flip synchronously to image, depth, and bboxes."""

    def forward(self, imgs):
        if torch.rand(1) < self.p:
            out = {}
            for k, img in imgs.items():
                if k == 'bbox':
                    image_width = imgs['image'].width
                    flipped = img.clone()
                    flipped[:, 0], flipped[:, 2] = image_width - img[:, 2], image_width - img[:, 0]
                    img = flipped
                else:
                    img = transforms.functional.hflip(img)
                out[k] = img
            return out

        return imgs


class DataAugmentationDINO(object):
    def __init__(
        self,
        global_crops_scale,
        local_crops_scale,
        local_crops_number,
        global_crops_size=224,
        local_crops_size=96,
    ):
        self.global_crops_scale = global_crops_scale
        self.local_crops_scale = local_crops_scale
        self.local_crops_number = local_crops_number
        self.global_crops_size = global_crops_size
        self.local_crops_size = local_crops_size

        self.geometric_augmentation_global = transforms.Compose(
            [
                MyRandomResizedCrop(
                    global_crops_size, scale=global_crops_scale, interpolation=transforms.InterpolationMode.BICUBIC
                ),
                MyRandomHorizontalFlip(p=0.5),
            ]
        )

        self.geometric_augmentation_local = transforms.Compose(
            [
                transforms.RandomResizedCrop(
                    local_crops_size, scale=local_crops_scale, interpolation=transforms.InterpolationMode.BICUBIC
                ),
                transforms.RandomHorizontalFlip(p=0.5),
            ]
        )

        self.normalize = transforms.Compose(
            [
                transforms.ToTensor(),
                make_normalize_transform(),
            ]
        )

    def __call__(self, inputs):
        output = {}

        # Global crop (synchronized with depth and bbox)
        out = self.geometric_augmentation_global(inputs)
        output["global_crops"] = self.normalize(out['image'])
        if 'depth' in out:
            output['depth'] = out['depth']
        if 'bbox' in out:
            output['bbox'] = out['bbox']
            output['bbox_valid_mask'] = (
                (output['bbox'][:, 0] < output['bbox'][:, 2]) & (output['bbox'][:, 1] < output['bbox'][:, 3])
            )

        # Local crops
        output["local_crops"] = [
            self.normalize(self.geometric_augmentation_local(inputs['image'])) for _ in range(self.local_crops_number)
        ]

        return output


class MaskingGenerator:
    def __init__(
        self,
        input_size,
        num_masking_patches=None,
        min_num_patches=4,
        max_num_patches=None,
        min_aspect=0.3,
        max_aspect=None,
    ):
        if not isinstance(input_size, tuple):
            input_size = (input_size,) * 2
        self.height, self.width = input_size

        self.num_patches = self.height * self.width
        self.num_masking_patches = num_masking_patches

        self.min_num_patches = min_num_patches
        self.max_num_patches = num_masking_patches if max_num_patches is None else max_num_patches

        max_aspect = max_aspect or 1 / min_aspect
        self.log_aspect_ratio = (math.log(min_aspect), math.log(max_aspect))

    def __repr__(self):
        return "Generator(%d, %d -> [%d ~ %d], max = %d, %.3f ~ %.3f)" % (
            self.height,
            self.width,
            self.min_num_patches,
            self.max_num_patches,
            self.num_masking_patches,
            self.log_aspect_ratio[0],
            self.log_aspect_ratio[1],
        )

    def get_shape(self):
        return self.height, self.width

    def _mask(self, mask, max_mask_patches):
        for _ in range(10):
            target_area = random.uniform(self.min_num_patches, max_mask_patches)
            aspect_ratio = math.exp(random.uniform(*self.log_aspect_ratio))
            h = int(round(math.sqrt(target_area * aspect_ratio)))
            w = int(round(math.sqrt(target_area / aspect_ratio)))
            if w < self.width and h < self.height:
                top = random.randint(0, self.height - h)
                left = random.randint(0, self.width - w)

                patch = mask[top : top + h, left : left + w]
                delta = h * w - int(patch.sum())
                if 0 < delta <= max_mask_patches:
                    patch[:] = 1
                    return delta
        return 0

    def __call__(self, num_masking_patches=0):
        mask = np.zeros(shape=self.get_shape(), dtype=bool)
        mask_count = 0
        while mask_count < num_masking_patches:
            max_mask_patches = num_masking_patches - mask_count
            max_mask_patches = min(max_mask_patches, self.max_num_patches)

            delta = self._mask(mask, max_mask_patches)
            if delta == 0:
                break
            mask_count += delta

        return mask


class DINOv2DataCollator:
    def __init__(self, img_size, patch_size=16):
        grid_size = img_size // patch_size
        self.mask_generator = MaskingGenerator(
            input_size=(grid_size, grid_size),
            max_num_patches=int(0.5 * grid_size * grid_size),
        )

    def __call__(self, samples):
        B = len(samples)
        N = self.mask_generator.num_patches
        mask_probability = 0.5
        mask_ratio_tuple = (0.1, 0.5)

        n_samples_masked = int(B * mask_probability)
        probs = torch.linspace(*mask_ratio_tuple, n_samples_masked + 1)
        masks_list = []
        for i in range(n_samples_masked):
            num_masked = int(N * random.uniform(probs[i], probs[i + 1]))
            masks_list.append(torch.BoolTensor(self.mask_generator(num_masked)))
        for _ in range(n_samples_masked, B):
            masks_list.append(torch.BoolTensor(self.mask_generator(0)))
        random.shuffle(masks_list)

        collated_masks = torch.stack(masks_list).flatten(1)
        mask_indices_list = collated_masks.flatten().nonzero().flatten()
        masks_weight = (
            (1 / collated_masks.sum(-1).clamp(min=1.0)).unsqueeze(-1).expand_as(collated_masks)[collated_masks]
        )

        return {
            'masks': collated_masks,
            'mask_indices_list': mask_indices_list,
            'masks_weight': masks_weight,
        }
