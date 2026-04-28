import cv2
import torch
import torch.nn.functional as F
import numpy as np
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing

INPUT_DIR  = "generated/id_300"
OUTPUT_DIR = "generated/f_output"

os.makedirs(OUTPUT_DIR, exist_ok=True)

NUM_WORKERS = 4


# ---------------------------------------------------------------------------
# Laplacian Pyramid — defined at module level so workers can pickle it
# ---------------------------------------------------------------------------

class LaplacianPyramid:

    def __init__(self, num_levels=3, channels=3):
        self.num_levels = num_levels
        self.channels   = channels
        self.kernel     = self._gaussian_kernel()

    def _gaussian_kernel(self, size=5, sigma=1.0):
        ax     = torch.arange(size).float() - size // 2
        xx, yy = torch.meshgrid(ax, ax, indexing="ij")
        kernel = torch.exp(-(xx**2 + yy**2) / (2 * sigma**2))
        kernel = kernel / kernel.sum()
        kernel = kernel.view(1, 1, size, size)
        kernel = kernel.repeat(channels := self.channels, 1, 1, 1)
        return kernel

    def gaussian_blur(self, x):
        return F.conv2d(x, self.kernel, padding=2, groups=self.channels)

    def downsample(self, x):
        return x[:, :, ::2, ::2]

    def upsample(self, x, size):
        return F.interpolate(x, size=size, mode="bilinear", align_corners=False)

    def build_pyramid(self, x):
        pyramid = []
        current = x
        for _ in range(self.num_levels - 1):
            blurred = self.gaussian_blur(current)
            down    = self.downsample(blurred)
            up      = self.upsample(down, current.shape[-2:])
            pyramid.append(current - up)
            current = down
        pyramid.append(current)
        return pyramid


# ---------------------------------------------------------------------------
# Worker initializer — build pyramid once per worker process
# ---------------------------------------------------------------------------

def init_worker():
    global _pyramid
    _pyramid = LaplacianPyramid(num_levels=3, channels=3)
    print(f"  [Worker {os.getpid()}] Ready.")


# ---------------------------------------------------------------------------
# Per-file processing — runs inside worker
# ---------------------------------------------------------------------------

def process_file(args):
    image_path, prefix = args

    try:
        img = cv2.imread(image_path)
        if img is None:
            return image_path, False, "Could not read file"

        img    = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img    = img.astype(np.float32) / 255.0
        tensor = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0)

        with torch.no_grad():
            levels = _pyramid.build_pyramid(tensor)

        high, mid, low = levels

        def to_img(x, amplify=5):
            x = x.squeeze().permute(1, 2, 0).detach().numpy()
            x = x * amplify + 0.5
            return np.clip(x, 0, 1)

        def save(arr, suffix):
            out = (arr * 255).astype(np.uint8)
            cv2.imwrite(prefix + suffix, out)

        save(to_img(high), "_high.png")
        save(to_img(mid),  "_mid.png")
        save(to_img(low),  "_low.png")

        return image_path, True, None

    except Exception as e:
        return image_path, False, str(e)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":

    files = sorted(os.listdir(INPUT_DIR))

    tasks = [
        (
            os.path.join(INPUT_DIR, f),
            os.path.join(OUTPUT_DIR, f.replace(".png", ""))
        )
        for f in files
        if any(tag in f for tag in ("_albedo.png", "_shading.png", "_specularity.png"))
    ]

    if not tasks:
        print("No matching files found in", INPUT_DIR)
        exit()

    total   = len(tasks)
    done    = 0
    failed  = []
    t_start = time.time()

    print(f"Found {total} files — running with {NUM_WORKERS} workers\n")

    with ProcessPoolExecutor(
        max_workers=NUM_WORKERS,
        initializer=init_worker
    ) as executor:

        futures = {executor.submit(process_file, t): t for t in tasks}

        for future in as_completed(futures):
            image_path, success, error = future.result()
            done    += 1
            elapsed  = time.time() - t_start
            avg_time = elapsed / done
            eta      = avg_time * (total - done)

            if success:
                print(
                    f"  [{done}/{total}] OK: {os.path.basename(image_path)}"
                    f"  |  avg {avg_time:.2f}s/file"
                    f"  |  ETA {eta/60:.1f} min"
                )
            else:
                print(f"  [{done}/{total}] FAILED: {os.path.basename(image_path)} — {error}")
                failed.append(image_path)

    total_time = time.time() - t_start
    print(f"\nFinished {total} files in {total_time/60:.1f} min")
    print(f"Successful : {total - len(failed)}")
    print(f"Failed     : {len(failed)}")

    if failed:
        print("\nFailed files:")
        for f in failed:
            print("  ", f)