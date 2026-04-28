"""
ControlNet Dataset Builder — Option B
======================================
Mapping:
  CONDITION  : Original RGB image  +  SAM2 mask blended as 4th channel
               (saved as a visible 3-ch condition image for ControlNet)
  TARGET     : Edited composite image (metal or plastic)
  TEXT PROMPT: "convert object to {tint_name} {material}, photorealistic"

Output structure:
  controlnet_dataset/
  ├── conditioning/          # condition images (mask-overlay on source)
  ├── targets/               # edited output images (symlinked or copied)
  ├── train.jsonl            # HuggingFace-style dataset manifest
  ├── val.jsonl
  └── dataset_stats.json

Usage:
  python build_controlnet_dataset.py \
      --metal_csv   D:/cv_dataset/edited_output_metal/metadata.csv \
      --plastic_csv D:/cv_dataset/edited_output_plastic/metadata.csv \
      --metal_dir   D:/cv_dataset/edited_output_metal \
      --plastic_dir D:/cv_dataset/edited_output_plastic \
      --source_dir  dataset \
      --mask_dir    sam2_masks \
      --out_dir     controlnet_dataset \
      --val_split   0.05 \
      --workers     8
"""

import argparse
import csv
import json
import os
import random
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

# ─────────────────────────────────────────────────────────────────────────────
# Prompt templates
# ─────────────────────────────────────────────────────────────────────────────

METAL_PROMPTS = [
    "convert object to {tint} metal, photorealistic, studio lighting",
    "object made of {tint} metallic material, high quality render",
    "transform surface to {tint} metal finish, product photography",
    "photorealistic {tint} metal object, sharp specular highlights",
]

PLASTIC_PROMPTS = [
    "convert object to {tint} plastic, photorealistic, clean surface",
    "object made of {tint} colored plastic, smooth matte finish",
    "transform surface to {tint} plastic material, product photography",
    "photorealistic {tint} plastic object, soft diffuse highlight",
]

NEGATIVE_PROMPT = (
    "blurry, deformed, ugly, low quality, cartoon, painting, sketch, "
    "unrealistic, overexposed, text, watermark"
)


def make_prompt(material: str, tint: str, seed: int) -> str:
    templates = METAL_PROMPTS if material == "metal" else PLASTIC_PROMPTS
    rng = random.Random(seed)           # deterministic per sample
    return rng.choice(templates).format(tint=tint)


# ─────────────────────────────────────────────────────────────────────────────
# Condition image builder
#
# Strategy: paint the mask as a soft GREEN overlay on the source image.
# This gives ControlNet a 3-channel image that encodes both:
#   - what the original scene looks like  (structure, texture, background)
#   - where the edit should happen        (green tint on masked region)
# ─────────────────────────────────────────────────────────────────────────────

OVERLAY_COLOR  = np.array([0.0, 1.0, 0.2], dtype=np.float32)   # R G B
OVERLAY_ALPHA  = 0.45    # how strongly the mask color shows through


def build_condition_image(source_path: str, mask_path: str, hw=None) -> np.ndarray | None:
    """
    Returns a uint8 RGB condition image or None on failure.
    """
    src = cv2.imread(source_path)
    if src is None:
        return None
    src = cv2.cvtColor(src, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    mask_raw = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask_raw is None:
        return None
    mask = mask_raw.astype(np.float32) / 255.0

    # Resize both to a common hw if given, else keep source size
    if hw is not None:
        h, w = hw
        src  = cv2.resize(src,  (w, h), interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)

    # Soft Gaussian blur on mask edge (same as your pipeline)
    mask = cv2.GaussianBlur(mask, (21, 21), 0)
    mask3 = mask[..., None]             # (H, W, 1)

    # Blend: inside mask → tint toward overlay color; outside → original
    overlay = OVERLAY_COLOR.reshape(1, 1, 3)
    condition = src * (1 - OVERLAY_ALPHA * mask3) + overlay * OVERLAY_ALPHA * mask3
    condition = np.clip(condition, 0, 1)

    return (condition * 255).astype(np.uint8)


# ─────────────────────────────────────────────────────────────────────────────
# Per-row worker
# ─────────────────────────────────────────────────────────────────────────────

def process_row(row: dict, material: str,
                source_dir: str, mask_dir: str,
                edited_dir: str, cond_out_dir: str,
                target_out_dir: str) -> dict | None:
    """
    Build one dataset sample. Returns a dict record or None on error.
    """
    image_id   = row["image_id"]
    edit_id    = int(row["edit_id"])
    tint_name  = row["tint_type"]           # "silver", "red_plastic", etc.
    out_file   = row["output_file"]         # e.g. "1_metal_silver_edit_000.png"

    source_path = os.path.join(source_dir, f"{image_id}.jpg")
    mask_path   = os.path.join(mask_dir,   f"{image_id}.png")
    target_path = os.path.join(edited_dir, out_file)

    # ── Validate all inputs exist ──
    for p in (source_path, mask_path, target_path):
        if not os.path.exists(p):
            return None

    # ── Build condition image ──
    stem     = Path(out_file).stem                          # e.g. "1_metal_silver_edit_000"
    cond_name   = f"{stem}_cond.png"
    target_name = f"{stem}_target.png"

    cond_dst   = os.path.join(cond_out_dir,   cond_name)
    target_dst = os.path.join(target_out_dir, target_name)

    if not os.path.exists(cond_dst):
        cond_img = build_condition_image(source_path, mask_path)
        if cond_img is None:
            return None
        cv2.imwrite(cond_dst, cv2.cvtColor(cond_img, cv2.COLOR_RGB2BGR))

    if not os.path.exists(target_dst):
        shutil.copy2(target_path, target_dst)

    # ── Build text prompt ──
    prompt = make_prompt(material, tint_name, seed=hash(stem) & 0xFFFFFFFF)

    # ── Build metadata record ──
    record = {
        "source":          f"conditioning/{cond_name}",
        "target":          f"targets/{target_name}",
        "prompt":          prompt,
        "negative_prompt": NEGATIVE_PROMPT,
        "material":        material,
        "tint":            tint_name,
        "image_id":        image_id,
        "edit_id":         edit_id,
    }

    # Carry over numeric params from CSV for optional conditioning
    numeric_keys = [
        "sat_amount", "brighten", "tint_str",           # plastic
        "desat_amount", "albedo_darken", "scratch_str",  # metal
        "sd_mid_alpha", "sd_high_alpha", "amp_mid",
        "sp_high_alpha", "sp_mid_alpha", "amp_sp",
    ]
    for k in numeric_keys:
        if k in row and row[k] != "":
            try:
                record[k] = float(row[k])
            except ValueError:
                pass

    return record


# ─────────────────────────────────────────────────────────────────────────────
# CSV loader
# ─────────────────────────────────────────────────────────────────────────────

def load_csv(path: str) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main(args):
    random.seed(42)

    out_dir      = args.out_dir
    cond_dir     = os.path.join(out_dir, "conditioning")
    target_dir   = os.path.join(out_dir, "targets")

    os.makedirs(cond_dir,   exist_ok=True)
    os.makedirs(target_dir, exist_ok=True)

    # ── Load both CSVs ──
    all_jobs = []

    if args.metal_csv and os.path.exists(args.metal_csv):
        print(f"Loading metal CSV: {args.metal_csv}")
        metal_rows = load_csv(args.metal_csv)
        for row in metal_rows:
            all_jobs.append((row, "metal", args.metal_dir))
        print(f"  → {len(metal_rows):,} metal samples")
    else:
        print("[WARN] Metal CSV not found, skipping.")

    if args.plastic_csv and os.path.exists(args.plastic_csv):
        print(f"Loading plastic CSV: {args.plastic_csv}")
        plastic_rows = load_csv(args.plastic_csv)
        for row in plastic_rows:
            all_jobs.append((row, "plastic", args.plastic_dir))
        print(f"  → {len(plastic_rows):,} plastic samples")
    else:
        print("[WARN] Plastic CSV not found, skipping.")

    print(f"\nTotal jobs: {len(all_jobs):,}")

    # ── Process in parallel ──
    records = []
    errors  = 0

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(
                process_row,
                row, material,
                args.source_dir, args.mask_dir,
                edited_dir, cond_dir, target_dir
            ): i
            for i, (row, material, edited_dir) in enumerate(all_jobs)
        }

        done = 0
        for future in as_completed(futures):
            result = future.result()
            done  += 1
            if result is None:
                errors += 1
            else:
                records.append(result)

            if done % 1000 == 0:
                print(f"  Processed {done:,}/{len(all_jobs):,}  "
                      f"(ok={len(records):,}, err={errors})")

    print(f"\nBuilt {len(records):,} records  ({errors} skipped)")

    # ── Shuffle and split ──
    random.shuffle(records)
    n_val   = max(1, int(len(records) * args.val_split))
    val_set = records[:n_val]
    trn_set = records[n_val:]

    def write_jsonl(path, rows):
        with open(path, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")

    write_jsonl(os.path.join(out_dir, "train.jsonl"), trn_set)
    write_jsonl(os.path.join(out_dir, "val.jsonl"),   val_set)

    # ── Stats ──
    metal_count   = sum(1 for r in records if r["material"] == "metal")
    plastic_count = sum(1 for r in records if r["material"] == "plastic")

    tint_dist: dict[str, int] = {}
    for r in records:
        tint_dist[r["tint"]] = tint_dist.get(r["tint"], 0) + 1

    stats = {
        "total_samples":   len(records),
        "train_samples":   len(trn_set),
        "val_samples":     len(val_set),
        "metal_samples":   metal_count,
        "plastic_samples": plastic_count,
        "tint_distribution": tint_dist,
        "errors_skipped":  errors,
        "val_split":       args.val_split,
    }

    with open(os.path.join(out_dir, "dataset_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)

    print("\n── Dataset Stats ──────────────────────────────────────")
    print(f"  Total     : {stats['total_samples']:>10,}")
    print(f"  Train     : {stats['train_samples']:>10,}")
    print(f"  Val       : {stats['val_samples']:>10,}")
    print(f"  Metal     : {stats['metal_samples']:>10,}")
    print(f"  Plastic   : {stats['plastic_samples']:>10,}")
    print(f"\nOutput written to: {out_dir}/")
    print("  train.jsonl, val.jsonl, dataset_stats.json")
    print("  conditioning/  ← condition images (source + mask overlay)")
    print("  targets/       ← edited composite images")
    print("───────────────────────────────────────────────────────")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Build ControlNet Option-B dataset")

    ap.add_argument("--metal_csv",   default="D:/cv_dataset/edited_output_metal/metadata.csv")
    ap.add_argument("--plastic_csv", default="D:/cv_dataset/edited_output_plastic/metadata.csv")
    ap.add_argument("--metal_dir",   default="D:/cv_dataset/edited_output_metal")
    ap.add_argument("--plastic_dir", default="D:/cv_dataset/edited_output_plastic")
    ap.add_argument("--source_dir",  default="dataset",      help="Original JPG images")
    ap.add_argument("--mask_dir",    default="sam2_masks",   help="SAM2 mask PNGs")
    ap.add_argument("--out_dir",     default="controlnet_dataset")
    ap.add_argument("--val_split",   type=float, default=0.05)
    ap.add_argument("--workers",     type=int,   default=8,
                    help="Parallel threads for condition image generation")

    main(ap.parse_args())
