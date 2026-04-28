import cv2
import numpy as np
import os
import csv
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

# ---------------------------------------------------------------------------
# Directories
# ---------------------------------------------------------------------------

ID_DIR      = "generated/id_300"
FS_DIR      = "generated/f_output"
MASK_DIR    = "dataset_masks"
SOURCE_DIR  = "dataset"
OUT_DIR     = "generated/dataset_plastic"

os.makedirs(OUT_DIR, exist_ok=True)

EDITS_PER_IMAGE = 65
FREQ_AMPLIFY    = 1.5
NUM_WORKERS     = 4
BATCH_SIZE      = 40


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
# Plastic transforms
# ---------------------------------------------------------------------------

def saturate(img, amount):
    lum = (
        0.299 * img[..., 0] +
        0.587 * img[..., 1] +
        0.114 * img[..., 2]
    )[..., None]
    return np.clip(lum + (img - lum) * amount, 0, 1)


def add_plastic_tint(img, tint_color, tint_str):
    tint = np.array(tint_color, dtype=np.float32).reshape(1, 1, 3)
    return np.clip(img * (1 - tint_str) + tint * tint_str, 0, 1)


def apply_plastic_albedo(A, sat_amount, brighten, tint_color, tint_str):
    out = saturate(A, sat_amount)
    out = np.clip(out * brighten, 0, 1)
    out = add_plastic_tint(out, tint_color, tint_str)
    return out


def apply_plastic_shading(Sd, mid_band, high_band, mid_alpha, high_alpha, amp_mid):
    out = Sd.copy()
    if mid_band is not None:
        out = out - mid_alpha * amp_mid * np.abs(mid_band) * 0.3
    if high_band is not None:
        out = out + high_alpha * 0.08 * high_band
    return np.clip(out, 0, 1)


def soft_tonemap(x):
    return np.where(x > 1.0, x / (1.0 + x), x)


def apply_plastic_specularity(Sp, high_band, mid_band,
                               sp_high_alpha, sp_mid_alpha, amp,
                               blob, highlight_str, mask):
    """
    Gaussian highlight blob is pre-generated in presample_params
    and passed in — no random calls inside this function.
    """
    out = Sp * 0.25

    if mid_band is not None:
        positive_mid = np.clip(mid_band, 0, None)
        out = out + sp_mid_alpha * amp * positive_mid * 1.5

    if high_band is not None:
        positive_high = np.clip(high_band, 0, None)
        out = out + sp_high_alpha * amp * positive_high * 0.3

    # blob is shape (H, W, 3) — prebuilt white highlight
    out = out + blob * highlight_str * mask

    out = soft_tonemap(out)
    return np.clip(out, 0, 1.4)


def reconstruct(A, Sd, Sp):
    raw = A * Sd + Sp
    return soft_tonemap(np.clip(raw, 0, 2.0))


# ---------------------------------------------------------------------------
# Tint presets
# ---------------------------------------------------------------------------

TINT_PRESETS = [
    ([1.00, 1.00, 1.00], "white"),
    ([0.10, 0.10, 0.10], "black"),
    ([0.85, 0.15, 0.15], "red"),
    ([0.15, 0.35, 0.85], "blue"),
    ([0.10, 0.75, 0.20], "green"),
    ([1.00, 0.85, 0.10], "yellow"),
    ([0.85, 0.45, 0.10], "orange"),
    ([0.55, 0.15, 0.85], "purple"),
    ([0.10, 0.75, 0.75], "cyan"),
    ([0.95, 0.95, 0.95], "pearl"),
]


# ---------------------------------------------------------------------------
# Pre-sample ALL random params for a full image upfront
# Critically: the Gaussian blob is pre-built here, not inside the worker.
# ---------------------------------------------------------------------------

def presample_params(n, hw):
    h, w = hw

    tint_indices    = np.random.randint(0, len(TINT_PRESETS), size=n)
    tint_strs       = np.random.uniform(0.20, 0.55,  size=n)
    sat_amounts     = np.random.uniform(1.10, 1.50,  size=n)
    brightens       = np.random.uniform(0.90, 1.15,  size=n)
    sd_mid_alphas   = np.random.uniform(0.05, 0.15,  size=n)
    sd_high_alphas  = np.random.uniform(0.02, 0.08,  size=n)
    amp_mids        = np.random.uniform(0.20, 0.50,  size=n)
    sp_high_alphas  = np.random.uniform(0.10, 0.30,  size=n)
    sp_mid_alphas   = np.random.uniform(0.40, 0.80,  size=n)
    amp_sps         = np.random.uniform(0.60, 1.20,  size=n)
    highlight_strs  = np.random.uniform(0.15, 0.45,  size=n)

    # Pre-build all Gaussian blobs (H×W) vectorized.
    # Instead of a Python loop with random.uniform, sample all centres/sigmas
    # at once and evaluate the Gaussian on a shared meshgrid.
    cxs      = np.random.uniform(0.2, 0.8, size=n)
    cys      = np.random.uniform(0.2, 0.8, size=n)
    sigma_xs = np.random.uniform(0.15, 0.40, size=n)
    sigma_ys = np.random.uniform(0.15, 0.40, size=n)

    ys = np.linspace(0, 1, h, dtype=np.float32)[:, None]   # (H, 1)
    xs = np.linspace(0, 1, w, dtype=np.float32)[None, :]   # (1, W)

    # blobs: shape (n, H, W) computed in one broadcast
    # Each blob[i] = exp(-((xs-cx[i])^2/(2*sx[i]^2) + (ys-cy[i])^2/(2*sy[i]^2)))
    cxs      = cxs[:, None, None]       # (n,1,1)
    cys      = cys[:, None, None]
    sigma_xs = sigma_xs[:, None, None]
    sigma_ys = sigma_ys[:, None, None]

    blobs = np.exp(
        -(
            (xs - cxs) ** 2 / (2 * sigma_xs ** 2) +
            (ys - cys) ** 2 / (2 * sigma_ys ** 2)
        )
    ).astype(np.float32)               # (n, H, W)

    # Expand to RGB immediately so workers don't repeat this
    blobs = np.stack([blobs, blobs, blobs], axis=-1)  # (n, H, W, 3)

    return (
        tint_indices, tint_strs, sat_amounts, brightens,
        sd_mid_alphas, sd_high_alphas, amp_mids,
        sp_high_alphas, sp_mid_alphas, amp_sps,
        highlight_strs, blobs
    )


# ---------------------------------------------------------------------------
# Process a BATCH of edits for one image (runs in worker process)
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

    rows = []

    (
        tint_indices, tint_strs, sat_amounts, brightens,
        sd_mid_alphas, sd_high_alphas, amp_mids,
        sp_high_alphas, sp_mid_alphas, amp_sps,
        highlight_strs, blobs
    ) = params_batch

    for i, edit_id in enumerate(edit_ids):

        tint_color, tint_name = TINT_PRESETS[tint_indices[i]]

        A_edit = apply_plastic_albedo(
            A, float(sat_amounts[i]), float(brightens[i]),
            tint_color, float(tint_strs[i])
        )

        Sd_edit = apply_plastic_shading(
            Sd, Sd_mid, Sd_high,
            float(sd_mid_alphas[i]), float(sd_high_alphas[i]), float(amp_mids[i])
        )

        Sp_edit = apply_plastic_specularity(
            Sp, Sp_high, Sp_mid,
            float(sp_high_alphas[i]), float(sp_mid_alphas[i]), float(amp_sps[i]),
            blobs[i],                   # pre-built (H,W,3) blob
            float(highlight_strs[i]),
            mask
        )

        edited_obj = reconstruct(A_edit, Sd_edit, Sp_edit)
        final = mask * edited_obj + (1 - mask) * true_original

        output_name = f"{name}_plastic_{tint_name}_edit_{edit_id:03d}.png"
        save_img(os.path.join(out_dir, output_name), final)

        rows.append([
            name, edit_id,
            float(sat_amounts[i]), float(brightens[i]),
            tint_name, float(tint_strs[i]),
            float(sd_mid_alphas[i]), float(sd_high_alphas[i]), float(amp_mids[i]),
            float(sp_high_alphas[i]), float(sp_mid_alphas[i]), float(amp_sps[i]),
            output_name
        ])

    return name, True, rows, None


# ---------------------------------------------------------------------------
# Load all data for one image — done in main process before dispatch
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

    t_start    = time.time()
    total_done = 0
    all_edits  = len(image_names) * EDITS_PER_IMAGE

    with open(metadata_path, "w", newline="") as csvfile:

        writer = csv.writer(csvfile)
        writer.writerow([
            "image_id", "edit_id",
            "sat_amount", "brighten", "tint_type", "tint_str",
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

                hw = A.shape[:2]

                # Pre-sample ALL params (including blobs) in one shot
                params = presample_params(EDITS_PER_IMAGE, hw)

                edit_ids = list(range(EDITS_PER_IMAGE))
                batches  = list(chunked(edit_ids, BATCH_SIZE))

                def slice_params(params, start, end):
                    # All entries are numpy arrays — slice uniformly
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

                for future in as_completed(futures):
                    img_name, success, rows, error = future.result()

                    if success:
                        for row in rows:
                            writer.writerow(row)
                        total_done += len(rows)

                        elapsed = time.time() - t_start
                        avg     = elapsed / max(total_done, 1)
                        eta     = avg * (all_edits - total_done)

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
