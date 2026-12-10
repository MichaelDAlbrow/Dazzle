"""
Photometric accuracy of several variants of the PSF photometry, measured against the truth of a
simulate.py data set, on difference images produced by run_reference.py.

    python photometry_experiments.py --pkg /path/to/Dazzle_cf5.2 --diff-dir OUT --truth DATA/truth.npz --psf PSF.fits

Variants
    original   : the conventions of the original code and test script (position from the chi^2 over a
                 moving 9x9 stamp, PSF truncated at 2 pixels; photometry with the PSF truncated at 3
                 pixels and renormalised per image; mis-centred aperture mask)
    +centred   : as original, with the aperture mask centred on the star
    +no renorm : as +centred, without the per-image renormalisation
    fit_star   : photometry.fit_star (smooth objective, outlier rejection, no renormalisation)
    fit_star+window : as fit_star, with the position determined from the 21 images around the peak
Each is run with both PSF orientations (SWAP_PSF_AXES True / False).

Metrics (over all injected events)
    pos    : rms error of the fitted position (pixels)
    mag    : rms fractional error of the difference flux, at epochs where the true difference flux
             exceeds the star's baseline flux, after fitting one scale factor per star (parts per thousand;
             robust: 1.48 x median absolute deviation, and the plain rms in brackets)
    base   : rms of flux / error at epochs before the event (should be 1), with the corrected error
             and, in brackets, with the original error formula
"""

import argparse
import io
import os
import sys
import warnings
from contextlib import redirect_stdout

import numpy as np

warnings.filterwarnings("ignore")

p = argparse.ArgumentParser()
p.add_argument("--pkg", required=True)
p.add_argument("--diff-dir", required=True)
p.add_argument("--iteration", type=int, default=5)
p.add_argument("--truth", required=True)
p.add_argument("--psf", required=True)
a = p.parse_args()

sys.path.insert(0, os.path.abspath(a.pkg))
from dazzle import photometry as P  # noqa: E402

files = sorted(f"{a.diff_dir}/{f}" for f in os.listdir(a.diff_dir) if f.startswith(f"d_{a.iteration:02d}_"))
images = [P.Image(f) for f in files]
truth = np.load(a.truth)
psf = P.read_psf_grid(a.psf)

t = truth["t"]
ev = truth["ev_idx"]


def pspl(tt, t0, tE, u0):
    u = np.sqrt(u0 ** 2 + ((tt - t0) / tE) ** 2)
    return (u ** 2 + 2) / (u * np.sqrt(u ** 2 + 4))


def run(variant: str, swap: bool):
    P.SWAP_PSF_AXES = swap
    pos_err, mag, base, base_orig = [], [], [], []
    for n, i in enumerate(ev):
        xs, ys, f0 = truth["xs"][i], truth["ys"][i], truth["flux"][i]
        start = (int(xs), int(ys))
        with redirect_stdout(io.StringIO()):
            try:
                if variant.startswith("fit_star"):
                    # "+window": position from the 21 images around the (detected) peak only
                    k0 = int(np.argmin(np.abs(t - truth["t0"])))
                    window = np.arange(k0 - 10, k0 + 11) if variant.endswith("window") else None
                    r = P.fit_star(images, psf, start, rad=5, fit_radius=3.0, epochs=window)
                    pos = r["position"]
                else:
                    P.LEGACY_APERTURE_MASK = variant == "original"
                    pos = P.optimize_position_stack(images, start, psf, 4)
                    r = P.photometry_stack(images, psf, pos, 3,
                                           normalize="none" if variant == "+no renorm" else "stamp")
            except ValueError:
                continue
        pos_err.append(np.hypot(pos[0] - xs, pos[1] - ys))
        dF = f0 * (pspl(t, truth["t0"], truth["ev_tE"][n], truth["ev_u0"][n]) - 1.0)
        ok = np.isfinite(r["flux"])
        m = ok & (dF > f0)
        if m.sum() > 3:
            s = np.median(r["flux"][m] / dF[m])
            mag.extend((r["flux"][m] / s - dF[m]) / dF[m])
        b = ok & (t < truth["t0"] - 1500)  # magnification - 1 < 0.01
        base.extend((r["flux"][b] / r["err_flux"][b]))
        base_orig.extend((r["flux"][b] / r["err_flux_original"][b]))
    mag = np.array(mag)
    rob = 1.4826 * np.median(np.abs(mag - np.median(mag))) if len(mag) else np.nan
    return (np.sqrt(np.mean(np.square(pos_err))), 1e3 * rob, 1e3 * np.sqrt(np.mean(mag ** 2)) if len(mag) else np.nan,
            np.std(base), np.std(base_orig), len(pos_err))


print(f"{len(files)} images, {len(ev)} injected events\n")
print(f"{'variant':16s} {'PSF axes':9s} {'pos (pix)':>10s} {'mag (ppt)':>16s} {'base':>14s} {'stars':>6s}")
for swap in (True, False):
    for variant in ("original", "+centred", "+no renorm", "fit_star", "fit_star+window"):
        pe, rob, rms, b, bo, n = run(variant, swap)
        print(f"{variant:16s} {'swapped' if swap else 'direct':9s} {pe:10.3f} {rob:8.1f} ({rms:6.0f}) {b:6.2f} ({bo:5.2f}) {n:6d}")
