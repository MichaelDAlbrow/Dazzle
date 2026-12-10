"""
Run the reference-construction / difference-imaging loop of tests/test_difference_images.py on a
directory of images, timing each stage, with either the original or the optimised package.

    python run_reference.py --pkg /path/to/repo_root --data DIR --root sim_t --out OUTDIR --save result.npz

The saved npz (theta, last difference images, masks) is used by compare_reference.py.
"""

import argparse
import os
import sys
import time
from collections import defaultdict

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--pkg", required=True, help="directory containing the 'dazzle' package")
p.add_argument("--data", required=True)
p.add_argument("--root", default="sim_t")
p.add_argument("--out", required=True)
p.add_argument("--save", default=None)
p.add_argument("--iterations", type=int, default=5)
p.add_argument("--expand-factor", type=float, default=1.2)
p.add_argument("--n-images", type=int, default=None)
p.add_argument("--refine-offsets", action="store_true")
p.add_argument("--min-rows", type=int, default=None)
p.add_argument("--no-write", action="store_true", help="skip writing difference images (isolates compute time)")
a = p.parse_args()

sys.path.insert(0, os.path.abspath(a.pkg))
from dazzle import dazzle  # noqa: E402

timers = defaultdict(float)


def timed(name, fn, *args, **kw):
    t0 = time.perf_counter()
    r = fn(*args, **kw)
    timers[name] += time.perf_counter() - t0
    return r


files = sorted(f"{a.data}/{f}" for f in os.listdir(a.data) if a.root in f and f.endswith(".fits"))
if a.n_images:
    files = files[:a.n_images]
os.makedirs(a.out, exist_ok=True)

t_start = time.perf_counter()
images = timed("read", lambda: [dazzle.Image(f) for f in files])
offsets = np.array([im.compute_offset(images[0]) for im in images])

# NOTE: +1 on the lower bound. The original driver omits it and then data_matrix() indexes row -1 whenever
# an image with the most negative integer dither also has a sub-pixel dither < 0.5*f-1 (see review).
xr = (-np.rint(np.min(offsets[:, 0])).astype(int) + 1, images[0].data.shape[0] - np.rint(np.max(offsets[:, 0])).astype(int) - 1)
yr = (-np.rint(np.min(offsets[:, 1])).astype(int) + 1, images[0].data.shape[1] - np.rint(np.max(offsets[:, 1])).astype(int) - 1)

theta = None
n_masked = 1
z = None
for it in range(a.iterations + 1):
    if n_masked > 0:
        theta = timed("solve_linear", dazzle.solve_linear, images, xr, yr, reference_image_range=(0, len(images)),
                      save=False, output_dir=a.out, expand_factor=a.expand_factor, theta=theta,
                      **({} if a.min_rows is None else {'min_rows': a.min_rows}))
        z = timed("evaluate_basis", dazzle.evaluate_bipolynomial_basis, theta, xr, yr, expand_factor=a.expand_factor)
        last = it == a.iterations
        timed("make_difference_images", dazzle.make_difference_images, images, theta, xr, yr, output_dir=a.out,
              iteration=it, expand_factor=a.expand_factor, write_debug_images=False,
              write_difference_images=last and not a.no_write)
        if it % 4 != 0:
            n_masked = timed("mask_residuals", dazzle.mask_difference_image_residuals, images, threshold=4,
                             output_dir=a.out, iteration=it)
        if a.refine_offsets and it % 4 == 0 and it < a.iterations:
            d = timed("refine_offsets", dazzle.refine_offsets, images)
            print("refine_offsets rms correction:", np.sqrt(np.mean(d ** 2)))

total = time.perf_counter() - t_start
import resource  # noqa: E402
peak_rss_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 ** 2 if sys.platform != "darwin" else 1024 ** 3)
print("\n--- timings (s) ---")
for k, v in timers.items():
    print(f"{k:26s} {v:9.2f}")
print(f"{'TOTAL':26s} {total:9.2f}")
print(f"peak resident memory {peak_rss_gb:.2f} GB")

if a.save:
    np.savez(a.save, theta=theta, z=z, diff=np.array([im.difference for im in images]),
             vmask=np.array([im.vmask for im in images]), xr=xr, yr=yr,
             offsets=np.array([[im.dx_int + im.dx_subpix, im.dy_int + im.dy_subpix] for im in images]),
             timers=np.array(list(timers.items()), dtype=object), total=total, peak_rss_gb=peak_rss_gb)
