"""
Regression tests and timings of the optimised detect and photometry modules against the original
package, on difference images produced by run_reference.py.

    python test_equivalence.py --orig /path/to/original/Dazzle --new /path/to/Dazzle_cf5.2 \
        --diff-dir OUT --iteration 5 --truth DATA/truth.npz --psf PSFs/wfi_..._npsf9.fits
"""

import argparse
import importlib
import importlib.util
import io
import os
import sys
import time
import warnings
from contextlib import redirect_stdout

import numpy as np

warnings.filterwarnings("ignore")


def load_pkg(path: str, alias: str):
    """Import the 'dazzle' package found in path under another name, so two versions can coexist."""
    spec = importlib.util.spec_from_file_location(alias, f"{path}/dazzle/__init__.py",
                                                  submodule_search_locations=[f"{path}/dazzle"])
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return {name: importlib.import_module(f"{alias}.{name}") for name in ("dazzle", "detect", "photometry")}


def timed(fn, *a, quiet=True, **k):
    t0 = time.perf_counter()
    if quiet:
        with redirect_stdout(io.StringIO()):
            r = fn(*a, **k)
    else:
        r = fn(*a, **k)
    return r, time.perf_counter() - t0


p = argparse.ArgumentParser()
p.add_argument("--orig", required=True)
p.add_argument("--new", required=True)
p.add_argument("--diff-dir", required=True)
p.add_argument("--iteration", type=int, default=5)
p.add_argument("--truth", required=True)
p.add_argument("--psf", required=True)
p.add_argument("--n-stars", type=int, default=6)
a = p.parse_args()

O = load_pkg(a.orig, "dazzle_orig")
N = load_pkg(a.new, "dazzle_new")

files = sorted(f"{a.diff_dir}/{f}" for f in os.listdir(a.diff_dir) if f.startswith(f"d_{a.iteration:02d}_"))
images_o = [O["photometry"].Image(f) for f in files]
images_n = [N["photometry"].Image(f) for f in files]
truth = np.load(a.truth)
print(f"{len(files)} difference images of shape {images_n[0].data.shape}\n")

# ------------------------------------------------------------------ detection
print("=== Detection ===")
threshold = 4.0
ro, to = timed(O["detect"].detect_variables_from_difference_image_stack, images_o, threshold=threshold)
rn, tn = timed(N["detect"].detect_variables_from_difference_image_stack, images_n, threshold=threshold)
rn32, tn32 = timed(N["detect"].detect_variables_from_difference_image_stack, images_n, threshold=threshold,
                   dtype=np.float32)
for key in ro:
    same_loc = ro[key].shape == rn[key].shape and np.array_equal(ro[key][:, :3], rn[key][:, :3])
    dv = np.max(np.abs(ro[key][:, 3] - rn[key][:, 3]) / np.abs(ro[key][:, 3])) if same_loc and len(ro[key]) else np.nan
    s32 = {tuple(r) for r in rn32[key][:, :3].astype(int)}
    s64 = {tuple(r) for r in ro[key][:, :3].astype(int)}
    print(f"sigma_t={key:>2s}: {len(ro[key]):5d} peaks (orig) {len(rn[key]):5d} (new); identical locations: {same_loc}; "
          f"max rel. value diff {dv:.1e}; float32 run: {len(s32 & s64)} in common, {len(s32 ^ s64)} differ")
print(f"time: original {to:.2f} s, new (float64) {tn:.2f} s [{to / tn:.1f}x], new (float32) {tn32:.2f} s [{to / tn32:.1f}x]")

# recovery of injected events, flux-threshold filter vs noise-weighted matched filter
dx_max = max(im.dx_int for im in images_n)
dy_max = max(im.dy_int for im in images_n)
ex = truth["xs"][truth["ev_idx"]] + dx_max  # stack coordinates
ey = truth["ys"][truth["ev_idx"]] + dy_max


def recovery(peaks):
    """(injected events with a detection within 3 pixels, detections more than 6 pixels from any event)"""
    if len(peaks) == 0:
        return 0, 0
    d = np.hypot(peaks[:, 1][:, None] - ex[None, :], peaks[:, 2][:, None] - ey[None, :])
    return int(np.sum(d.min(axis=0) <= 3.0)), int(np.sum(d.min(axis=1) > 6.0))


rm, tm = timed(N["detect"].detect_variables_matched_filter, images_n)
print(f"\nInjected events: {len(ex)}.  (recovered, spurious) for each temporal width")
for key in ro:
    print(f"  sigma_t={key:>2s}:  flux filter, threshold {threshold:g}: {recovery(rn[key])}   "
          f"noise-weighted matched filter, S > 20: {recovery(rm[key])}")
print(f"matched-filter time {tm:.2f} s")

# ------------------------------------------------------------------ photometry
print("\n=== Photometry ===")
psf_o = O["photometry"].read_psf_grid(a.psf)
psf_n = N["photometry"].read_psf_grid(a.psf)

# Reproduce the original conventions exactly for the regression test
N["photometry"].SWAP_PSF_AXES = True
N["photometry"].LEGACY_APERTURE_MASK = True

rad = 4
ev = truth["ev_idx"][:a.n_stars]
pos0 = [(int(truth["xs"][i]), int(truth["ys"][i])) for i in ev]

# chi^2 function itself
c_o, t_o = timed(lambda: [O["photometry"].chi2_fit_stack((x + 0.3, y - 0.2), images_o, psf_o, rad) for x, y in pos0])
fitters = [N["photometry"].StackFitter(images_n, psf_n, pq, rad) for pq in pos0]
c_n, t_n = timed(lambda: [f.chi2((x + 0.3, y - 0.2)) for f, (x, y) in zip(fitters, pos0)])
print(f"chi2_fit_stack: max relative difference {np.max(np.abs(np.array(c_o) - c_n) / np.array(c_o)):.2e}; "
      f"time per evaluation: original {t_o / len(pos0) * 1e3:.1f} ms, new {t_n / len(pos0) * 1e3:.2f} ms "
      f"[{t_o / t_n:.0f}x]")

po, to = timed(lambda: [O["photometry"].optimize_position_stack(images_o, pq, psf_o, rad) for pq in pos0])
pn, tn = timed(lambda: [N["photometry"].optimize_position_stack(images_n, pq, psf_n, rad) for pq in pos0])
po, pn = np.array(po), np.array(pn)
print(f"optimize_position_stack: max |position difference| {np.max(np.abs(po - pn)):.2e} pixel; "
      f"time per star: original {to / len(pos0):.2f} s, new {tn / len(pos0):.3f} s [{to / tn:.0f}x]")
true_xy = np.array([[truth["xs"][i], truth["ys"][i]] for i in ev])
print(f"   rms position error w.r.t. truth: original {np.sqrt(np.mean((po - true_xy) ** 2)):.4f}, "
      f"new {np.sqrt(np.mean((pn - true_xy) ** 2)):.4f} pixel")


def phot_original(images, psf_grid, ref_pos, aperture_radius):
    """The per-image loop of the original tests/test_photometry.py::phot_multiple."""
    x0, y0 = ref_pos
    flux = np.zeros(len(images))
    err = np.zeros(len(images))
    for i, im in enumerate(images):
        xpos = x0 + im.dx_int + im.dx_sub
        ypos = y0 + im.dy_int + im.dy_sub
        xgrid = np.rint(xpos).astype(int)
        ygrid = np.rint(ypos).astype(int)
        x = np.arange(xgrid - aperture_radius, xgrid + aperture_radius + 1)
        y = np.arange(ygrid - aperture_radius, ygrid + aperture_radius + 1)
        xx, yy = np.meshgrid(x, y)
        z = psf_grid.evaluate(yy, xx, 1.0, ypos, xpos).T
        z[(xx - xpos) ** 2 + (yy - ypos) ** 2 > aperture_radius ** 2] = 0.0
        z /= np.sum(z)
        flux[i], err[i] = O["photometry"].fit_psf(z, im.data[x[0]:x[-1] + 1, y[0]:y[-1] + 1],
                                                  im.inv_var[x[0]:x[-1] + 1, y[0]:y[-1] + 1])
        if im.inv_var[xgrid, ygrid] < 1e-6:
            flux[i] = np.nan
    return flux, err


fo, to = timed(lambda: [phot_original(images_o, psf_o, pq, 3) for pq in po])
fn, tn = timed(lambda: [N["photometry"].photometry_stack(images_n, psf_n, pq, 3) for pq in po])
dmax = 0.0
emax = 0.0
for (f1, e1), r in zip(fo, fn):
    ok = np.isfinite(f1) & np.isfinite(r["flux"])
    assert np.array_equal(np.isfinite(f1), np.isfinite(r["flux"]))
    dmax = max(dmax, np.max(np.abs(f1[ok] - r["flux"][ok]) / e1[ok]))
    emax = max(emax, np.max(np.abs(e1[ok] - r["err_flux_original"][ok]) / e1[ok]))
print(f"light curves (aperture_radius=3): max |flux difference| = {dmax:.1e} x (original error bar); "
      f"max rel. difference of original-formula error {emax:.1e}; "
      f"time per star: original {to / len(po) * 1e3:.1f} ms, new {tn / len(po) * 1e3:.2f} ms [{to / tn:.0f}x]")
