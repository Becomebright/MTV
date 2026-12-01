import argparse
import io
import os

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image


def main():
    parser = argparse.ArgumentParser(description="Create a small synthetic Parquet dataset for MTV smoke testing.")
    parser.add_argument("--output_dir", type=str, default="data/dummy_mtv", help="Directory to write dummy parquet files.")
    parser.add_argument("--num_samples", type=int, default=32, help="Number of synthetic samples to generate.")
    parser.add_argument(
        "--num_files",
        type=int,
        default=8,
        help="Number of parquet files to split the samples into (use at least GPUs x dataloader workers).",
    )
    parser.add_argument("--image_size", type=int, default=320, help="Synthetic image resolution (H=W).")
    parser.add_argument("--depth_size", type=int, default=518, help="Synthetic depth map resolution (H=W).")
    args = parser.parse_args()
    assert 1 <= args.num_files <= args.num_samples, "--num_files must be between 1 and --num_samples"

    os.makedirs(args.output_dir, exist_ok=True)
    rng = np.random.default_rng(42)

    classes = ["cat", "dog", "car", "tree", "chair", "bottle", "person", "bicycle"]
    images, captions, depths, groundings = [], [], [], []

    for i in range(args.num_samples):
        # Synthetic RGB image bytes
        arr = rng.integers(0, 256, size=(args.image_size, args.image_size, 3), dtype=np.uint8)
        img_buf = io.BytesIO()
        Image.fromarray(arr).save(img_buf, format="JPEG")
        images.append(img_buf.getvalue())

        cls1 = classes[i % len(classes)]
        cls2 = classes[(i + 3) % len(classes)]
        captions.append(f"a photo of a {cls1} next to a {cls2}")

        # Synthetic depth map saved as .npy bytes (H, W) float16/float32
        depth = rng.uniform(0.5, 10.0, size=(args.depth_size, args.depth_size)).astype(np.float16)
        depth_buf = io.BytesIO()
        np.save(depth_buf, depth)
        depths.append(depth_buf.getvalue())

        # Synthetic region grounding annotations in [x1, y1, x2, y2] pixel coordinates
        s = args.image_size
        groundings.append([
            {"bbox": [s * 0.1, s * 0.1, s * 0.5, s * 0.5], "class_name": cls1},
            {"bbox": [s * 0.4, s * 0.4, s * 0.9, s * 0.9], "class_name": cls2},
        ])

    # Split evenly across files so every GPU / dataloader worker gets at least one
    for file_idx, rows in enumerate(np.array_split(np.arange(args.num_samples), args.num_files)):
        table = pa.table({
            "image": [images[i] for i in rows],
            "caption": [captions[i] for i in rows],
            "depth": [depths[i] for i in rows],
            "grounding": [groundings[i] for i in rows],
        })
        pq.write_table(table, os.path.join(args.output_dir, f"{file_idx:05d}.parquet"))
    print(f"Wrote {args.num_samples} synthetic samples to {args.num_files} parquet files in {args.output_dir}")


if __name__ == "__main__":
    main()
