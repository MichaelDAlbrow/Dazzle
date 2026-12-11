"""
Photometric accuracy with different PSF grids, on a simulate.py data set processed by
tests/test_difference_images.py (any number of sections).

    python epsf_photometry.py CONFIG.json DATA_DIR/truth.npz LABEL=PSF_FILE[:direct|:swapped] ...
    python epsf_photometry.py CONFIG.json DATA_DIR/truth.npz --write-true-grid TRUE_GRID.fits

--write-true-grid writes the simulator's true (spatially variable) ePSF as a 5 x 5 grid, for comparison.

For each PSF grid, every injected event is fitted with photometry.fit_star (position from the 21 images
around the peak). Reported:
    pos    rms position error (pixels)
    scat   robust fractional scatter of the difference flux at magnified epochs, after one scale factor
           per star (parts per thousand)
    scale  rms across stars of that scale factor, relative to its mean (per cent): a PSF that is wrong in
           some parts of the field makes the stars there systematically too bright or too faint
"""

import io
import os
import sys
import warnings
from contextlib import redirect_stdout

import numpy as np
from astropy.io import fits

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from simulate import VariableEPSF, load_epsf  # noqa: E402
from dazzle import photometry as P, utils  # noqa: E402


def pspl(tt, t0, tE, u0):
    u = np.sqrt(u0 ** 2 + ((tt - t0) / tE) ** 2)
    return (u ** 2 + 2) / (u * np.sqrt(u ** 2 + 4))


def write_true_grid(truth, f_name, extent, n=5, os_=10, half_width=12.0):
    hw = int(truth["half_width"])
    var = float(truth["psf_variation"])
    if np.isfinite(var):
        vp = VariableEPSF(str(truth["psf_file"]), scale=float(truth["psf_scale"]), amplification=var,
                          half_width=hw, swap_axes=bool(truth["swap_psf_axes"]))
        true = lambda x, y, d: vp(x, y, d, d)
    else:
        e = load_epsf(str(truth["psf_file"]), half_width=hw, swap_axes=bool(truth["swap_psf_axes"]))
        true = lambda x, y, d: e(d, d)
    H = int(half_width * os_)
    d = np.arange(-H, H + 1) / os_
    R2 = d[:, None] ** 2 + d[None, :] ** 2
    xs = np.linspace(extent[0][0], extent[0][1], n)
    ys = np.linspace(extent[1][0], extent[1][1], n)
    pos = [(x, y) for y in ys for x in xs]
    cube = []
    for x, y in pos:
        p = true(x, y, d) * (R2 <= half_width ** 2)
        cube.append((p * os_ ** 2 / p.sum()).T)   # [y, x]
    h = fits.Header()
    h["OVERSAMP"] = os_
    h["NUM_PSFS"] = len(pos)
    for i, (x, y) in enumerate(pos):
        h[f"DET_YX{i}"] = f"({y:.1f}, {x:.1f})"
    h["DZORIENT"] = "DIRECT"
    fits.PrimaryHDU(np.array(cube, dtype=np.float32), header=h).writeto(f_name, overwrite=True)


def main():
    config = utils.read_config(sys.argv[1])
    truth = np.load(sys.argv[2], allow_pickle=True)
    xin, yin = config["input_xrange"], config["input_yrange"]
    if sys.argv[3] == "--write-true-grid":
        write_true_grid(truth, sys.argv[4], ((xin[0], xin[1] - 1), (yin[0], yin[1] - 1)))
        print(f"wrote {sys.argv[4]}")
        return

    splits = int(config.get("image_splits", 1))
    sx, sy = (xin[1] - xin[0]) // splits, (yin[1] - yin[0]) // splits
    t = truth["t"]
    k0 = int(np.argmin(np.abs(t - truth["t0"])))
    window = np.arange(max(0, k0 - 10), min(len(t), k0 + 11))

    images = {}

    def section_images(i, j):
        if (i, j) not in images:
            d = f"{config['output_dir']}_{i}_{j}"
            images[(i, j)] = [P.Image(f) for f in utils.difference_image_files(config, d, 5)]
        return images[(i, j)]

    print(f"{'PSF':16s} {'pos (pix)':>10s} {'scat (ppt)':>11s} {'scale (%)':>10s} {'stars':>6s}")
    for spec in sys.argv[3:]:
        label, rest = spec.split("=", 1)
        f_name, _, orient = rest.partition(":")
        swap = P.psf_axes_swapped(f_name) if not orient else orient == "swapped"
        psf = P.read_psf_grid(f_name)
        perr, scat, scales = [], [], []
        for n, idx in enumerate(truth["ev_idx"]):
            xs, ys, f0 = truth["xs"][idx], truth["ys"][idx], truth["flux"][idx]
            i, j = int((xs - xin[0]) // sx), int((ys - yin[0]) // sy)
            lx, ly = xs - xin[0] - i * sx, ys - yin[0] - j * sy
            if not (12 < lx < sx - 12 and 12 < ly < sy - 12):
                continue
            ims = section_images(i, j)
            with redirect_stdout(io.StringIO()):
                try:
                    r = P.fit_star(ims, psf, (round(lx), round(ly)), rad=5, fit_radius=3.0,
                                   image_offset=(xin[0] + i * sx, yin[0] + j * sy), epochs=window, swap_axes=swap)
                except ValueError:
                    continue
            perr.append(np.hypot(r["position"][0] - lx, r["position"][1] - ly))
            dF = f0 * (pspl(t, truth["t0"], truth["ev_tE"][n], truth["ev_u0"][n]) - 1.0)
            m = np.isfinite(r["flux"]) & (dF > f0)
            if m.sum() > 3:
                s = np.median(r["flux"][m] / dF[m])
                scales.append(s)
                scat.extend((r["flux"][m] / s - dF[m]) / dF[m])
        scat = np.array(scat)
        rob = 1.4826 * np.median(np.abs(scat - np.median(scat)))
        print(f"{label:16s} {np.sqrt(np.mean(np.square(perr))):10.3f} {1e3 * rob:11.1f} "
              f"{100 * np.std(scales) / np.mean(scales):10.2f} {len(perr):6d}")


if __name__ == "__main__":
    main()
