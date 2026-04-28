import torch
import torch.hub
import numpy as np
from PIL import Image
from chrislib.data_util import load_image
from intrinsic.pipeline import load_models, run_pipeline
import importlib
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing

DATASET_DIR = "dataset"
OUTPUT_DIR  = "generated/id_300"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# How many parallel workers
# Leave 1 CPU free for the OS
# ---------------------------------------------------------------------------
NUM_WORKERS = 4


# ---------------------------------------------------------------------------
# Each worker process runs this — loads its OWN model instance
# Models are NOT shared across processes (not picklable)
# ---------------------------------------------------------------------------

def init_worker():
    """Called once per worker process at startup — loads model into process."""
    global _models

    # Patch hub inside each worker process
    importlib.reload(torch.hub)
    _true_load = torch.hub.load_state_dict_from_url

    def forced_cpu_load(url, **kwargs):
        kwargs['map_location'] = 'cpu'
        return _true_load(url, **kwargs)

    torch.hub.load_state_dict_from_url = forced_cpu_load

    print(f"  [Worker {os.getpid()}] Loading model...")
    _models = load_models('v2', device='cpu')
    print(f"  [Worker {os.getpid()}] Model ready.")


def process_file(args):
    """
    Called per image inside a worker process.
    Uses the worker-local _models loaded in init_worker().
    """
    image_path, name, output_dir = args

    try:
        image = load_image(image_path)

        # Ensure 3-channel RGB
        if image.ndim == 2:
            image = np.stack([image, image, image], axis=-1)
        elif image.ndim == 3 and image.shape[-1] == 1:
            image = np.concatenate([image, image, image], axis=-1)
        elif image.ndim == 3 and image.shape[-1] == 4:
            image = image[..., :3]   # drop alpha if present

        results = run_pipeline(_models, image, device='cpu')

        def save(arr, suffix):
            res = (arr.clip(0, 1) * 255).astype(np.uint8)
            Image.fromarray(res).save(os.path.join(output_dir, f"{name}_{suffix}.png"))

        save(results['hr_alb'],   'albedo')
        save(results['dif_shd'],  'shading')
        save(results['residual'], 'specularity')

        return name, True, None

    except Exception as e:
        return name, False, str(e)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":

    files = sorted([
        f for f in os.listdir(DATASET_DIR)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ])

    if not files:
        print("No images found in", DATASET_DIR)
        exit()

    # Build task list
    tasks = [
        (os.path.join(DATASET_DIR, f), os.path.splitext(f)[0], OUTPUT_DIR)
        for f in files
    ]

    total    = len(tasks)
    done     = 0
    failed   = []
    t_start  = time.time()

    print(f"Found {total} images — running with {NUM_WORKERS} workers\n")

    with ProcessPoolExecutor(
        max_workers=NUM_WORKERS,
        initializer=init_worker       # each worker loads its own model
    ) as executor:

        futures = {executor.submit(process_file, t): t for t in tasks}

        for future in as_completed(futures):
            name, success, error = future.result()
            done += 1
            elapsed  = time.time() - t_start
            avg_time = elapsed / done
            remaining = avg_time * (total - done)

            if success:
                print(
                    f"  [{done}/{total}] OK: {name}"
                    f"  |  avg {avg_time:.1f}s/img"
                    f"  |  ETA {remaining/60:.1f} min"
                )
            else:
                print(f"  [{done}/{total}] FAILED: {name} — {error}")
                failed.append(name)

    # ---------------------------------------------------------------------------
    # Summary
    # ---------------------------------------------------------------------------
    total_time = time.time() - t_start
    print(f"\nFinished {total} images in {total_time/60:.1f} min")
    print(f"Successful : {total - len(failed)}")
    print(f"Failed     : {len(failed)}")

    if failed:
        print("\nFailed images:")
        for f in failed:
            print("  ", f)