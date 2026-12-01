import torch
import torch.nn.functional as F
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from transformers import SiglipModel, SiglipTokenizer

from dataset import clean_canonicalize

CONTEXT_LENGTH = 64  # same as training


def load_model(model_name_or_path):
    """Load a model in Hugging Face `SiglipModel` format (a Hub ID or an `export_model.py` output directory) on the GPU if
    one is available."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SiglipModel.from_pretrained(model_name_or_path).to(device).eval()
    tokenizer = SiglipTokenizer.from_pretrained(model_name_or_path)
    return model, tokenizer


def build_image_transform(image_size):
    """Same preprocessing as `SiglipImageProcessor`: squash an RGB PIL image to a square with bicubic resampling, scale
    to [-1, 1]."""
    return transforms.Compose([
        transforms.Resize((image_size, image_size), interpolation=InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
    ])


def tokenize(tokenizer, texts):
    """Canonicalize (lowercase, strip punctuation) and tokenize texts the same way as the training captions."""
    texts = [clean_canonicalize(text) for text in texts]
    return tokenizer(
        texts, padding="max_length", truncation=True, max_length=CONTEXT_LENGTH, return_tensors="pt"
    )["input_ids"]


@torch.no_grad()
def encode_images(model, pixel_values):
    return F.normalize(model.get_image_features(pixel_values=pixel_values.to(model.device)), dim=-1)


@torch.no_grad()
def encode_texts(model, input_ids):
    return F.normalize(model.get_text_features(input_ids=input_ids.to(model.device)), dim=-1)
