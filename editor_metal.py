import cv2
import numpy as np
import os
import random
import csv
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
from itertools import islice

# ---------------------------------------------------------------------------
# Directories
# ---------------------------------------------------------------------------

ID_DIR      = "generated/id_300"
FS_DIR      = "generated/f_output"
MASK_DIR    = "dataset_masks"
SOURCE_DIR  = "dataset"
OUT_DIR     = "generated/dataset_metal"

os.makedirs(OUT_DIR, exist_ok=True)

EDITS_PER_IMAGE = 65
FREQ_AMPLIFY    = 1.5
NUM_WORKERS     = 4
BATCH_SIZE      = 40   # edits per batch per worker  balances overhead vs granularity


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def load_img(path):
    img = cv2.imread(path)
    if img is None:
        return None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img.astype(np.float32) / 255.0


def save_img(path, img):
    img = np.clip(img, 0.0, 1.0)
    img = (img * 255).astype(np.uint8)
    cv2.imwrite(path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))


def load_band(path, target_hw):
    raw = load_img(path)
    if raw is None:
        return None
    band = (raw - 0.5) / FREQ_AMPLIFY
    h, w = target_hw
    if band.shape[:2] != (h, w):
        band = cv2.resize(band, (w, h), interpolation=cv2.INTER_LINEAR)
    return band


def load_sam_mask(path, target_hw):
    mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return None
    mask = mask.astype(np.float32) / 255.0
    h, w = target_hw
    mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)
    mask = cv2.GaussianBlur(mask, (21, 21), 0)
    return mask[..., None]


# ---------------------------------------------------------------------------
# Metallic transforms
# ---------------------------------------------------------------------------

def desaturate(img, amount):
    lum = (
        0.299 * img[..., 0] +
        0.587 * img[..., 1] +
        0.114 * img[..., 2]
    )[..., None]
    return img * (1 - amount) + lum * amount


def add_chromatic_tint(img, tint_color, tint_str):
    tint = np.array(tint_color, dtype=np.float32).reshape(1, 1, 3)
    return img * (1 - tint_str) + img * tint * tint_str


def apply_metallic_albedo(A, desat, darken, scratch_band, scratch_str, tint_color, tint_str):
    out = desaturate(A, desat)
    out = out * darken
    if scratch_band is not None:
        out = out + scratch_str * scratch_band
    else:
        noise = (np.random.rand(*out.shape).astype(np.float32) - 0.5) * scratch_str * 0.3
        out = out + noise
    out = add_chromatic_tint(out, tint_color, tint_str)
    return np.clip(out, 0, 1)


def apply_metallic_shading(Sd, mid_band, high_band, mid_alpha, high_alpha, amp_mid):
    out = Sd.copy()
    if mid_band is not None:
        out = out - mid_alpha * amp_mid * np.abs(mid_band)
    if high_band is not None:
        out = out + high_alpha * 0.4 * high_band
    return np.clip(out, 0, 1)


def soft_tonemap(x):
    return np.where(x > 1.0, x / (1.0 + x), x)


def apply_metallic_specularity(Sp, high_band, mid_band, sp_high_alpha, sp_mid_alpha, amp):
    out = Sp.copy()
    if high_band is not None:
        out = out + sp_high_alpha * amp * high_band
    if mid_band is not None:
        out = out + sp_mid_alpha * (amp * 0.6) * mid_band
    out = soft_tonemap(out)
    return np.clip(out, 0, 1.4)


def reconstruct(A, Sd, Sp):
    raw = A * Sd + Sp
    return soft_tonemap(np.clip(raw, 0, 2.0))


# ---------------------------------------------------------------------------
# Tint presets
# ---------------------------------------------------------------------------

TINT_PRESETS = [
    ([1.00, 1.00, 1.00], "silver"),
    ([1.00, 0.90, 0.60], "gold"),
    ([1.00, 0.75, 0.55], "copper"),
    ([0.85, 0.95, 1.00], "steel"),
    ([0.90, 1.00, 0.85], "titanium"),
]


# ---------------------------------------------------------------------------
# Pre-sample all random params for a full image upfront
# Avoids repeated random calls inside tight loop
# ---------------------------------------------------------------------------

def presample_params(n):
    tint_indices  = np.random.randint(0, len(TINT_PRESETS), size=n)
    tint_strs     = np.random.uniform(0.10, 0.35,  size=n)
    desat         = np.random.uniform(0.50, 0.80,  size=n)
    darken        = np.random.uniform(0.70, 1.00,  size=n)
    scratch       = np.random.uniform(0.15, 0.40,  size=n)
    sd_mid        = np.random.uniform(0.20, 0.45,  size=n)
    sd_high       = np.random.uniform(0.15, 0.35,  size=n)
    amp_mid       = np.random.uniform(0.50, 0.90,  size=n)
    sp_high       = np.random.uniform(1.00, 2.00,  size=n)
    sp_mid        = np.random.uniform(0.30, 0.60,  size=n)
    amp_sp        = np.random.uniform(0.80, 1.50,  size=n)
    return (tint_indices, tint_strs, desat, darken, scratch,
            sd_mid, sd_high, amp_mid, sp_high, sp_mid, amp_sp)


# ---------------------------------------------------------------------------
# Process a BATCH of edits for one image
# This is the unit of work sent to each worker
# ---------------------------------------------------------------------------

def process_batch(args):
    (
        name, edit_ids,
        A, Sd, Sp,
        A_high, Sd_high, Sd_mid, Sp_high, Sp_mid,
        mask, true_original,
        params_batch,
        out_dir
    ) = args

    rows    = []
    outputs = []

    (tint_indices, tint_strs, desats, darkens, scratches,
     sd_mids, sd_highs, amp_mids, sp_highs, sp_mids, amp_sps) = params_batch

    for i, edit_id in enumerate(edit_ids):

        tint_color, tint_name = TINT_PRESETS[tint_indices[i]]

        A_edit = apply_metallic_albedo(
            A, desats[i], darkens[i],
            A_high, scratches[i],
            tint_color, float(tint_strs[i])
        )

        Sd_edit = apply_metallic_shading(
            Sd, Sd_mid, Sd_high,
            sd_mids[i], sd_highs[i], amp_mids[i]
        )

        Sp_edit = apply_metallic_specularity(
            Sp, Sp_high, Sp_mid,
            sp_highs[i], sp_mids[i], amp_sps[i]
        )

        edited_obj = reconstruct(A_edit, Sd_edit, Sp_edit)

        final = mask * edited_obj + (1 - mask) * true_original

        output_name = f"{name}_metal_{tint_name}_edit_{edit_id:03d}.png"
        save_img(os.path.join(out_dir, output_name), final)

        rows.append([
            name, edit_id,
            float(desats[i]), float(darkens[i]), float(scratches[i]),
            tint_name, float(tint_strs[i]),
            float(sd_mids[i]), float(sd_highs[i]), float(amp_mids[i]),
            float(sp_highs[i]), float(sp_mids[i]), float(amp_sps[i]),
            output_name
        ])

    return name, True, rows, None


# ---------------------------------------------------------------------------
# Load all data for one image  done in main process before dispatch
# ---------------------------------------------------------------------------

def load_image_data(name):
    A  = load_img(f"{ID_DIR}/{name}_albedo.png")
    Sd = load_img(f"{ID_DIR}/{name}_shading.png")
    Sp = load_img(f"{ID_DIR}/{name}_specularity.png")

    if A is None or Sd is None or Sp is None:
        return None

    hw = A.shape[:2]
    h, w = hw

    true_original = load_img(f"{SOURCE_DIR}/{name}.jpg")
    if true_original is None:
        return None

    if true_original.shape[:2] != (h, w):
        true_original = cv2.resize(true_original, (w, h), interpolation=cv2.INTER_LINEAR)

    mask = load_sam_mask(f"{MASK_DIR}/{name}.png", hw)
    if mask is None:
        return None

    A_high  = load_band(f"{FS_DIR}/{name}_albedo_high.png",      hw)
    Sd_high = load_band(f"{FS_DIR}/{name}_shading_high.png",     hw)
    Sd_mid  = load_band(f"{FS_DIR}/{name}_shading_mid.png",      hw)
    Sp_high = load_band(f"{FS_DIR}/{name}_specularity_high.png", hw)
    Sp_mid  = load_band(f"{FS_DIR}/{name}_specularity_mid.png",  hw)

    if A_high is None or Sd_high is None or Sp_high is None:
        print(f"  [WARN] Some frequency bands missing for: {name}")

    return (A, Sd, Sp, A_high, Sd_high, Sd_mid, Sp_high, Sp_mid, mask, true_original)


# ---------------------------------------------------------------------------
# Chunk a list into batches of size n
# ---------------------------------------------------------------------------

def chunked(lst, n):
    for i in range(0, len(lst), n):
        yield lst[i:i + n]


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def process_images():

    files = sorted(os.listdir(ID_DIR))
    image_names = [
        f.replace("_albedo.png", "")
        for f in files if f.endswith("_albedo.png")
    ]

    if not image_names:
        print("No images found in", ID_DIR)
        return

    metadata_path = os.path.join(OUT_DIR, "metadata.csv")

    t_start     = time.time()
    total_edits = 0
    total_done  = 0
    all_edits   = len(image_names) * EDITS_PER_IMAGE

    with open(metadata_path, "w", newline="") as csvfile:

        writer = csv.writer(csvfile)
        writer.writerow([
            "image_id", "edit_id",
            "desat_amount", "albedo_darken", "scratch_str",
            "tint_type", "tint_str",
            "sd_mid_alpha", "sd_high_alpha", "amp_mid",
            "sp_high_alpha", "sp_mid_alpha", "amp_sp",
            "output_file"
        ])

        with ProcessPoolExecutor(max_workers=NUM_WORKERS) as executor:

            for name in image_names:

                print(f"\nLoading: {name}")

                data = load_image_data(name)
                if data is None:
                    print(f"  Skipping: {name}")
                    continue

                (A, Sd, Sp,
                 A_high, Sd_high, Sd_mid,
                 Sp_high, Sp_mid,
                 mask, true_original) = data

                # Pre-sample ALL params for this image at once
                params = presample_params(EDITS_PER_IMAGE)

                # Split edit_ids into batches and dispatch to workers
                edit_ids = list(range(EDITS_PER_IMAGE))
                batches  = list(chunked(edit_ids, BATCH_SIZE))

                # Slice params arrays to match each batch
                def slice_params(params, start, end):
                    return tuple(p[start:end] for p in params)

                futures = {}
                for batch in batches:
                    start = batch[0]
                    end   = batch[-1] + 1
                    batch_params = slice_params(params, start, end)

                    batch_args = (
                        name, batch,
                        A, Sd, Sp,
                        A_high, Sd_high, Sd_mid, Sp_high, Sp_mid,
                        mask, true_original,
                        batch_params,
                        OUT_DIR
                    )
                    f = executor.submit(process_batch, batch_args)
                    futures[f] = batch

                # Collect results as they complete
                for future in as_completed(futures):
                    img_name, success, rows, error = future.result()

                    if success:
                        for row in rows:
                            writer.writerow(row)
                        total_done += len(rows)

                        elapsed  = time.time() - t_start
                        avg      = elapsed / max(total_done, 1)
                        eta      = avg * (all_edits - total_done)

                        print(
                            f"  [{total_done}/{all_edits}]"
                            f"  {img_name}"
                            f"  |  avg {avg:.3f}s/edit"
                            f"  |  ETA {eta/60:.1f} min"
                        )
                    else:
                        print(f"  BATCH FAILED: {img_name}  {error}")

    total_time = time.time() - t_start
    print(f"\nFinished in {total_time/60:.1f} min")
    print(f"Total edits saved: {total_done}")


if __name__ == "__main__":
    process_images()