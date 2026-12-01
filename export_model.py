import argparse
import os

import torch
from safetensors.torch import load_file
from transformers import SiglipConfig, SiglipModel, SiglipProcessor
from logzero import logger


def main():
    parser = argparse.ArgumentParser(description="Export a trained MTV checkpoint to Hugging Face SigLIP format.")
    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="Path to the trained model.safetensors (or pytorch_model.bin) checkpoint.",
    )
    parser.add_argument(
        "--base_model",
        type=str,
        required=True,
        help="Base SigLIP model ID or local config path (e.g., google/siglip-base-patch16-224 or google/siglip-large-patch16-256).",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        required=True,
        help="Output directory to save the Hugging Face SiglipModel and SiglipProcessor.",
    )
    parser.add_argument(
        "--no_teacher",
        action="store_true",
        help="Export the student vision backbone instead of the EMA DINO teacher backbone.",
    )
    args = parser.parse_args()

    logger.info(f"Initializing SiglipModel architecture from {args.base_model}")
    config = SiglipConfig.from_pretrained(args.base_model)
    model = SiglipModel(config)

    if args.model_path.endswith(".safetensors"):
        state_dict = load_file(args.model_path, device="cpu")
    else:
        state_dict = torch.load(args.model_path, map_location="cpu")

    has_teacher = "encoder.teacher.backbone.embeddings.patch_embedding.bias" in state_dict
    use_teacher = has_teacher and not args.no_teacher

    def strip_prefix(prefix, new_prefix=""):
        return {new_prefix + k[len(prefix):]: v for k, v in state_dict.items() if k.startswith(prefix)}

    # Student SiglipModel weights, with the vision tower overwritten by the EMA teacher's if requested
    new_state_dict = strip_prefix("encoder.encoder.")
    if use_teacher:
        logger.info("Exporting EMA DINO teacher vision backbone")
        new_state_dict.update(strip_prefix("encoder.teacher.backbone.", "vision_model."))
    else:
        logger.info("Exporting student vision backbone")

    load_result = model.load_state_dict(new_state_dict, strict=True)
    logger.info(f"Loaded weights from {args.model_path}: {load_result}")

    os.makedirs(args.output_path, exist_ok=True)
    model.save_pretrained(args.output_path)

    processor = SiglipProcessor.from_pretrained(args.base_model)
    processor.save_pretrained(args.output_path)
    logger.info(f"Saved Hugging Face model & processor to {args.output_path}")


if __name__ == "__main__":
    main()
