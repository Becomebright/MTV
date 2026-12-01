"""Zero-shot image-text retrieval on the COCO 5k test split of Karpathy & Fei-Fei (5 captions per image).

    python -m eval.eval_retrieval --model Becomebright/MTV-base-patch16-224 \
        --ann_file /path/to/dataset_coco.json --image_root /path/to/coco

`--ann_file` is the Karpathy split file (`dataset_coco.json`). `--image_root` holds the COCO 2014 images, i.e. the
test images are at `<image_root>/val2014/COCO_val2014_*.jpg`.
"""
import argparse
import json
import os

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from eval.common import build_image_transform, encode_images, encode_texts, load_model, tokenize

CAPTIONS_PER_IMAGE = 5


class KarpathyTestDataset(Dataset):
    def __init__(self, ann_file, image_root, transform):
        with open(ann_file) as f:
            self.images = [image for image in json.load(f)["images"] if image["split"] == "test"]
        self.image_root = image_root
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = self.images[idx]
        pixels = Image.open(os.path.join(self.image_root, image["filepath"], image["filename"])).convert("RGB")
        # A few images have a sixth caption; keep the first five like the standard protocol
        captions = [sentence["raw"] for sentence in image["sentences"][:CAPTIONS_PER_IMAGE]]
        return self.transform(pixels), captions


def collate(samples):
    images = torch.stack([image for image, _ in samples])
    captions = [caption for _, captions in samples for caption in captions]
    return images, captions


def recall_at_k(scores, ks=(1, 5, 10)):
    """scores: (num_images, num_images * CAPTIONS_PER_IMAGE) similarities, the captions grouped by image.

    A query counts as retrieved at k if fewer than k candidates score strictly higher than its best ground truth.
    """
    num_images = len(scores)
    # (num_images, CAPTIONS_PER_IMAGE): the score of every image with each of its own captions
    gt_scores = scores.view(num_images, num_images, CAPTIONS_PER_IMAGE).diagonal().T
    ranks = {
        "T->I": (scores > gt_scores.reshape(1, -1)).sum(dim=0),
        "I->T": (scores > gt_scores.max(dim=1, keepdim=True).values).sum(dim=1),
    }
    return {f"{name} R@{k}": (rank < k).float().mean().item() * 100 for name, rank in ranks.items() for k in ks}


def main():
    parser = argparse.ArgumentParser(description="Zero-shot image-text retrieval on the COCO 5k Karpathy test split.")
    parser.add_argument("--model", type=str, default="Becomebright/MTV-base-patch16-224",
                        help="Hub ID or local directory of a model in Hugging Face SiglipModel format.")
    parser.add_argument("--ann_file", type=str, required=True, help="Karpathy split file dataset_coco.json.")
    parser.add_argument("--image_root", type=str, required=True, help="Directory holding val2014/.")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=8)
    args = parser.parse_args()

    model, tokenizer = load_model(args.model)

    dataset = KarpathyTestDataset(
        args.ann_file, args.image_root, build_image_transform(model.config.vision_config.image_size)
    )
    dataloader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.num_workers, collate_fn=collate)

    image_embeds, text_embeds = [], []
    for images, captions in tqdm(dataloader, desc="Encoding"):
        image_embeds.append(encode_images(model, images))
        text_embeds.append(encode_texts(model, tokenize(tokenizer, captions)))
    image_embeds, text_embeds = torch.cat(image_embeds), torch.cat(text_embeds)

    print(f"{len(image_embeds)} images, {len(text_embeds)} captions")
    for name, value in recall_at_k(image_embeds @ text_embeds.T).items():
        print(f"{name}: {value:.2f}")


if __name__ == "__main__":
    main()
