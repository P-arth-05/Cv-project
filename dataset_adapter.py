"""
dataset_adapter.py
==================
Wraps your controlnet_dataset/train.jsonl and val.jsonl into a
HuggingFace Dataset object that train_controlnet.py can consume directly.

train_controlnet.py expects columns:
  - "image"            : PIL target image
  - "conditioning_image" : PIL condition image
  - "text"             : prompt string

Usage — two ways:

  A) Push to HF Hub (easiest, recommended):
       python dataset_adapter.py --push_to_hub --hub_repo your_username/material-edit

  B) Save to disk as Arrow dataset (local, no internet):
       python dataset_adapter.py --save_to_disk ./hf_dataset

Then pass to train_controlnet.py:
  --dataset_name your_username/material-edit       (option A)
  --train_data_dir ./hf_dataset                    (option B)
"""

import argparse
import json
import os
from pathlib import Path

from datasets import Dataset, DatasetDict, Features, Image, Value
from PIL import Image as PILImage


# ─────────────────────────────────────────────────────────────────────────────
# Loader
# ─────────────────────────────────────────────────────────────────────────────

def load_jsonl(jsonl_path: str, dataset_dir: str, split_name: str) -> Dataset:
    """
    Read a JSONL manifest and return a HuggingFace Dataset with columns:
      image, conditioning_image, text
    """
    dataset_dir = Path(dataset_dir)
    records = []

    with open(jsonl_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)

            target_path = dataset_dir / rec["target"]
            cond_path   = dataset_dir / rec["source"]

            # Skip if files missing
            if not target_path.exists() or not cond_path.exists():
                continue

            records.append({
                "image":              str(target_path),
                "conditioning_image": str(cond_path),
                "text":               rec["prompt"],
                "material":           rec.get("material", ""),
                "tint":               rec.get("tint", ""),
            })

    print(f"  [{split_name}] Loaded {len(records):,} samples")

    # Build HF Dataset — image columns are paths first, cast to Image() after
    ds = Dataset.from_list(records)

    # Cast string paths → HF Image objects (lazy decode, very fast)
    ds = ds.cast_column("image",              Image())
    ds = ds.cast_column("conditioning_image", Image())

    return ds


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main(args):
    dataset_dir = args.dataset_dir

    print("Building HuggingFace DatasetDict...")

    train_ds = load_jsonl(
        os.path.join(dataset_dir, "train.jsonl"),
        dataset_dir, "train"
    )
    val_ds = load_jsonl(
        os.path.join(dataset_dir, "val.jsonl"),
        dataset_dir, "val"
    )

    dd = DatasetDict({"train": train_ds, "validation": val_ds})
    print(f"\nDatasetDict:\n{dd}")

    if args.push_to_hub:
        print(f"\nPushing to HuggingFace Hub: {args.hub_repo}")
        dd.push_to_hub(args.hub_repo, private=args.private)
        print(f"Done. Use --dataset_name {args.hub_repo} in train_controlnet.py")

    if args.save_to_disk:
        print(f"\nSaving to disk: {args.save_to_disk}")
        dd.save_to_disk(args.save_to_disk)
        print(f"Done. Use --train_data_dir {args.save_to_disk} in train_controlnet.py")

    if not args.push_to_hub and not args.save_to_disk:
        print("\n[WARN] Neither --push_to_hub nor --save_to_disk specified.")
        print("  Run with --save_to_disk ./hf_dataset  to save locally.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_dir",  default="controlnet_dataset",
                    help="Root dir with train.jsonl, val.jsonl, conditioning/, targets/")
    ap.add_argument("--save_to_disk", default="./hf_dataset",
                    help="Save dataset as Arrow files here (for local training)")
    ap.add_argument("--push_to_hub",  action="store_true",
                    help="Push to HuggingFace Hub")
    ap.add_argument("--hub_repo",     default="your_username/material-controlnet",
                    help="HF Hub repo name (only used with --push_to_hub)")
    ap.add_argument("--private",      action="store_true",
                    help="Make Hub repo private")
    main(ap.parse_args())
