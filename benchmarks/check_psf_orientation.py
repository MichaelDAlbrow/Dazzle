"""
Which way round is the PSF?

The original photometry code evaluates the PSF grid with Dazzle's x and y interchanged
(psf_grid.evaluate(yy, xx, 1.0, y_0, x_0).T). Whether that is right depends on how the simulated
(or real) images are oriented relative to the WebbPSF/STPSF grid, which cannot be decided from
the code alone. This script decides it from the data: it fits a set of bright transients on a set
of difference images with both orientations and compares the chi^2 of the PSF fits.

    python check_psf_orientation.py --pkg /path/to/Dazzle_cf5.2 --diff-dir RESULTS_0_0 --iteration 5 \
        --psf PSFs/wfi_sca01_f146_fovp101_samp10_npsf9.fits \
        --variables RESULTS_0_0/detected_variables/variables_2.txt [--image-offset X0 Y0] [--n 20]

--variables is a file written by tests/test_detect.py (columns: image index, x, y, value, with x, y
in the frame of the detection stack). Alternatively give --positions, a text file with columns
x y [peak image index] in the reference frame.

Then set dazzle.photometry.SWAP_PSF_AXES accordingly (True is the original behaviour).
"""

import argparse
import os
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore")

p = argparse.ArgumentParser()
p.add_argument("--pkg", required=True)
p.add_argument("--diff-dir", required=True)
p.add_argument("--iteration", type=int, default=5)
p.add_argument("--psf", required=True)
p.add_argument("--variables")
p.add_argument("--positions")
p.add_argument("--truth", help="truth.npz of benchmarks/simulate.py (for testing this script)")
p.add_argument("--image-offset", type=int, nargs=2, default=(0, 0))
p.add_argument("--n", type=int, default=20, help="number of (brightest) transients to use")
p.add_argument("--window", type=int, default=10, help="half-width in images of the window around the peak")
a = p.parse_args()

sys.path.insert(0, os.path.abspath(a.pkg))
from dazzle import photometry as P  # noqa: E402

files = sorted(f"{a.diff_dir}/{f}" for f in os.listdir(a.diff_dir) if f.startswith(f"d_{a.iteration:02d}_"))
images = [P.Image(f) for f in files]
psf = P.read_psf_grid(a.psf)

if a.variables:
    v = np.atleast_2d(np.loadtxt(a.variables))
    v = v[np.argsort(-v[:, 3])][:a.n]
    # detection-stack frame -> reference frame
    xy = v[:, 1:3] - np.array([max(im.dx_int for im in images), max(im.dy_int for im in images)])
    peak = v[:, 0].astype(int)
elif a.positions:
    v = np.atleast_2d(np.loadtxt(a.positions))[:a.n]
    xy = v[:, :2]
    peak = v[:, 2].astype(int) if v.shape[1] > 2 else np.full(len(v), -1)
elif a.truth:
    tr = np.load(a.truth)
    xy = np.rint(np.column_stack([tr["xs"][tr["ev_idx"]], tr["ys"][tr["ev_idx"]]]))[:a.n]
    peak = np.full(len(xy), int(np.argmin(np.abs(tr["t"] - tr["t0"]))))
else:
    raise SystemExit("Give one of --variables, --positions, --truth")

print(f"{len(images)} images, {len(xy)} transients\n")
print(f"{'x':>8s} {'y':>8s} {'chi2/N swapped':>15s} {'chi2/N direct':>15s}  better")
tot = {True: 0.0, False: 0.0}
wins = {True: 0, False: 0}
for (x, y), k in zip(xy, peak):
    red = {}
    for swap in (True, False):
        epochs = None if k < 0 else np.arange(max(0, k - a.window), min(len(images), k + a.window + 1))
        try:
            r = P.fit_star(images, psf, (x, y), rad=5, fit_radius=3.0, image_offset=tuple(a.image_offset),
                           swap_axes=swap, epochs=epochs)
        except ValueError:
            break
        sel = r["valid"] if epochs is None else r["valid"] & np.isin(np.arange(len(images)), epochs)
        red[swap] = np.sum(r["chi2"][sel]) / max(1, np.sum(r["n_pix"][sel] - 1))
    if len(red) < 2:
        continue
    better = min(red, key=red.get)
    wins[better] += 1
    for s in red:
        tot[s] += red[s]
    print(f"{x:8.1f} {y:8.1f} {red[True]:15.2f} {red[False]:15.2f}  {'swapped' if better else 'direct'}")

n = wins[True] + wins[False]
print(f"\nmean reduced chi2: swapped (original convention) {tot[True] / max(n, 1):.2f}, direct {tot[False] / max(n, 1):.2f}")
print(f"lower chi2 for: swapped {wins[True]} / direct {wins[False]} of {n} transients")
print("=> use SWAP_PSF_AXES = " + ("True (the original convention)" if wins[True] > wins[False] else "False"))
