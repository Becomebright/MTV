"""Zero-shot ImageNet-1k classification with the 80 CLIP prompt templates.

    python -m eval.eval_imagenet --model Becomebright/MTV-base-patch16-224 --imagenet_val /path/to/imagenet/val

`--imagenet_val` must be in `torchvision.datasets.ImageFolder` layout: one sub-directory per WordNet ID.
"""
import argparse

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from tqdm import tqdm

from eval.common import build_image_transform, encode_images, encode_texts, load_model, tokenize
from eval.imagenet_zeroshot_data import IMAGENET_CLASSNAMES, IMAGENET_TEMPLATES


def build_zero_shot_classifier(model, tokenizer, classnames, templates, classes_per_batch=10):
    """Returns (num_classes, D): for every class, the normalized mean of its normalized prompt embeddings."""
    weights = []
    for start in tqdm(range(0, len(classnames), classes_per_batch), desc="Building classifier"):
        batch = classnames[start:start + classes_per_batch]
        texts = [template.format(name) for name in batch for template in templates]
        embeds = encode_texts(model, tokenize(tokenizer, texts))
        weights.append(F.normalize(embeds.reshape(len(batch), len(templates), -1).mean(dim=1), dim=-1))
    return torch.cat(weights)


def main():
    parser = argparse.ArgumentParser(description="Zero-shot ImageNet-1k classification.")
    parser.add_argument("--model", type=str, default="Becomebright/MTV-base-patch16-224",
                        help="Hub ID or local directory of a model in Hugging Face SiglipModel format.")
    parser.add_argument("--imagenet_val", type=str, required=True,
                        help="ImageNet validation directory with one sub-directory per WordNet ID.")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=8)
    args = parser.parse_args()

    model, tokenizer = load_model(args.model)

    dataset = ImageFolder(args.imagenet_val, transform=build_image_transform(model.config.vision_config.image_size))
    assert len(dataset.classes) == len(IMAGENET_CLASSNAMES), (
        f"Expected {len(IMAGENET_CLASSNAMES)} class sub-directories in {args.imagenet_val}, found {len(dataset.classes)}"
    )
    dataloader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.num_workers)

    classifier = build_zero_shot_classifier(model, tokenizer, IMAGENET_CLASSNAMES, IMAGENET_TEMPLATES)

    top1 = top5 = 0
    for images, targets in tqdm(dataloader, desc="Classifying"):
        top5_pred = (encode_images(model, images) @ classifier.T).topk(5, dim=-1).indices.cpu()
        top1 += (top5_pred[:, 0] == targets).sum().item()
        top5 += (top5_pred == targets[:, None]).any(dim=-1).sum().item()

    print(f"ImageNet-1k zero-shot top-1: {top1 / len(dataset) * 100:.2f}%")
    print(f"ImageNet-1k zero-shot top-5: {top5 / len(dataset) * 100:.2f}%")


if __name__ == "__main__":
    main()
