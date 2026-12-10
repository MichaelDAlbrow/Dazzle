"""
Small, self-contained simulator of dithered, under-sampled, crowded-field images,
used only to regression-test and benchmark Dazzle. It is NOT a substitute for RomanISIM.

Each output file mimics what dazzle.Image expects:
    HDU 0 : image (e-/s) with a translation-only TAN WCS
    HDU 1 : per-pixel sigma (NaN for saturated pixels)

Conventions (identical to Dazzle's):  a star at reference-frame position (xs, ys) is centred
at (xs + dx_k, ys + dy_k) in image k, where (dx_k, dy_k) is what Image.compute_offset returns.
Arrays are written so that after Dazzle's ``.T`` the first numpy axis is x.

Usage:
    python simulate.py OUTDIR --size 256 --n-images 192 --psf PSFs/wfi_sca01_f146_fovp101_samp10_npsf9.fits
"""

import argparse
import os

import numpy as np
from astropy.io import fits
from scipy.interpolate import RectBivariateSpline

EXPTIME = 145.92  # s
READ_NOISE = 0.05  # e-/s equivalent
SATURATION = 2900.0  # e-/s
SKY = 30.0  # e-/s; unresolved background of a crowded field


def load_epsf(psf_file: str, index: int = 4, half_width: int = 12, swap_axes: bool = False):
    """Return a spline epsf(dx, dy) of one PSF from the WebbPSF grid, as a function of detector-pixel
    offsets, normalised so that it sums to 1 when sampled at detector pixels.

    By default image x (FITS NAXIS1) is the PSF array's x (second numpy) axis, which is the usual
    convention. swap_axes=True renders stars with the transposed PSF."""
    with fits.open(psf_file) as f:
        d = np.array(f[0].data[index], dtype=float)
        os_ = int(f[0].header["OVERSAMP"])
    n = d.shape[0]
    c = (n - 1) / 2.0
    u = (np.arange(n) - c) / os_
    keep = np.abs(u) <= half_width + 1
    d = d[np.ix_(keep, keep)]
    u = u[keep]
    d *= os_ ** 2 / d.sum()  # unit volume in detector pixel units (truncated)
    if not swap_axes:
        d = d.T  # -> indexed [x, y]
    return RectBivariateSpline(u, u, d, kx=3, ky=3)


def pspl(t, t0, tE, u0):
    u = np.sqrt(u0 ** 2 + ((t - t0) / tE) ** 2)
    return (u ** 2 + 2) / (u * np.sqrt(u ** 2 + 4))


def simulate(outdir: str, psf_file: str, size: int = 256, n_images: int = 192, star_density: float = 0.03,
             n_events: int = 12, n_saturated: int = 2, cr_rate: float = 2e-4, max_dither: float = 2.5,
             seed: int = 1, root: str = "sim_t", half_width: int = 10, dither_error: float = 0.0,
             swap_psf_axes: bool = False, sky: float = SKY,
             event_flux: tuple = (0.0, 400.0), event_u0: tuple = (0.1, 0.03)) -> dict:
    rng = np.random.default_rng(seed)
    os.makedirs(outdir, exist_ok=True)
    epsf = load_epsf(psf_file, half_width=half_width, swap_axes=swap_psf_axes)

    # Stars (reference-frame coordinates, [x, y]), steep luminosity function
    n_stars = int(star_density * size * size)
    xs = rng.uniform(-5, size + 5, n_stars)
    ys = rng.uniform(-5, size + 5, n_stars)
    flux = 30.0 * (1.0 - rng.uniform(0, 1, n_stars)) ** (-1.0 / 1.2)
    flux = np.minimum(flux, 8000.0)
    sat_idx = rng.choice(n_stars, n_saturated, replace=False)
    flux[sat_idx] = 60000.0

    # Microlensing events on faint-ish, interior stars
    margin = 25
    interior = np.where((xs > margin) & (xs < size - margin) & (ys > margin) & (ys < size - margin)
                        & (flux > event_flux[0]) & (flux < event_flux[1]))[0]
    interior = np.setdiff1d(interior, sat_idx)
    ev_idx = rng.choice(interior, min(n_events, len(interior)), replace=False)
    t = np.arange(n_images) * 15.0
    t0 = t[int(0.75 * n_images)]
    ev_u0 = rng.choice(list(event_u0), len(ev_idx))
    ev_tE = np.full(len(ev_idx), 400.0)

    # Dithers: image 0 is the reference
    dx = rng.uniform(-max_dither, max_dither, n_images)
    dy = rng.uniform(-max_dither, max_dither, n_images)
    dx[0] = dy[0] = 0.0
    # Optional error in the *recorded* dither (the WCS) relative to the true one
    ex = rng.normal(0, dither_error, n_images)
    ey = rng.normal(0, dither_error, n_images)
    ex[0] = ey[0] = 0.0

    hw = half_width
    offs = np.arange(-hw, hw + 1)

    for k in range(n_images):
        rate = np.full((size, size), float(sky))  # [x, y]
        fk = flux.copy()
        fk[ev_idx] *= pspl(t[k], t0, ev_tE, ev_u0)
        xk = xs + dx[k]
        yk = ys + dy[k]
        ix = np.rint(xk).astype(int)
        iy = np.rint(yk).astype(int)
        for s in range(n_stars):
            x0, y0 = ix[s], iy[s]
            if x0 < -hw or y0 < -hw or x0 >= size + hw or y0 >= size + hw:
                continue
            stamp = fk[s] * epsf(x0 + offs - xk[s], y0 + offs - yk[s])
            a0, a1 = max(0, x0 - hw), min(size, x0 + hw + 1)
            b0, b1 = max(0, y0 - hw), min(size, y0 + hw + 1)
            rate[a0:a1, b0:b1] += stamp[a0 - x0 + hw:a1 - x0 + hw, b0 - y0 + hw:b1 - y0 + hw]

        var = np.maximum(rate, 0) / EXPTIME + READ_NOISE ** 2
        data = rate + rng.normal(0, 1, rate.shape) * np.sqrt(var)
        sigma = np.sqrt(var)

        # Cosmic rays
        n_cr = rng.poisson(cr_rate * size * size)
        cx = rng.integers(0, size, n_cr)
        cy = rng.integers(0, size, n_cr)
        data[cx, cy] += rng.uniform(20, 500, n_cr)

        # Saturation
        sat = rate > SATURATION
        data[sat] = SATURATION
        sigma[sat] = np.nan

        hdr = fits.Header()
        hdr["CTYPE1"] = "RA---TAN"
        hdr["CTYPE2"] = "DEC--TAN"
        hdr["CRVAL1"] = 268.0
        hdr["CRVAL2"] = -29.0
        hdr["CRPIX1"] = size / 2 + 1 + dx[k] + ex[k]
        hdr["CRPIX2"] = size / 2 + 1 + dy[k] + ey[k]
        hdr["CD1_1"] = -0.11 / 3600
        hdr["CD1_2"] = 0.0
        hdr["CD2_1"] = 0.0
        hdr["CD2_2"] = 0.11 / 3600
        hdul = fits.HDUList([fits.PrimaryHDU(data.T.astype(np.float32), header=hdr),
                             fits.ImageHDU(sigma.T.astype(np.float32), name="ERR")])
        hdul.writeto(f"{outdir}/{root}{k:04d}.fits", overwrite=True)

    truth = dict(xs=xs, ys=ys, flux=flux, dx=dx, dy=dy, ex=ex, ey=ey, ev_idx=ev_idx, ev_u0=ev_u0, ev_tE=ev_tE,
                 t0=t0, t=t, sat_idx=sat_idx)
    np.savez(f"{outdir}/truth.npz", **truth)
    return truth


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("outdir")
    p.add_argument("--psf", required=True)
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--n-images", type=int, default=192)
    p.add_argument("--density", type=float, default=0.03)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--dither-error", type=float, default=0.0)
    p.add_argument("--swap-psf-axes", action="store_true")
    p.add_argument("--sky", type=float, default=SKY)
    p.add_argument("--event-flux", type=float, nargs=2, default=(0.0, 400.0), help="baseline flux range of event stars")
    p.add_argument("--event-u0", type=float, nargs="+", default=(0.1, 0.03))
    p.add_argument("--cr-rate", type=float, default=2e-4, help="cosmic-ray hits per pixel per image")
    a = p.parse_args()
    simulate(a.outdir, a.psf, size=a.size, n_images=a.n_images, star_density=a.density, seed=a.seed,
             dither_error=a.dither_error, swap_psf_axes=a.swap_psf_axes, sky=a.sky, cr_rate=a.cr_rate,
             event_flux=tuple(a.event_flux), event_u0=tuple(a.event_u0))
