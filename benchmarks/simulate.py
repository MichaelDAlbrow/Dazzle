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


class VariableEPSF:
    """
    Spatially variable ePSF for the simulator: the 3 x 3 WebbPSF grid, bilinearly interpolated in
    detector position, with the departures from the central PSF multiplied by `amplification`
    (1 = the model's own variation, about 5% in peak across a detector).

    `scale` maps simulator pixel coordinates to the grid's detector coordinates (e.g. 4096 / size, so that
    a small simulated image spans the whole detector's PSF variation).

    __call__(x, y, dx, dy) evaluates the ePSF of a star at simulator position (x, y) on offsets dx, dy
    (grids, as RectBivariateSpline), normalised like load_epsf.
    """

    def __init__(self, psf_file: str, scale: float, amplification: float = 1.0, half_width: int = 12,
                 swap_axes: bool = False):
        with fits.open(psf_file) as f:
            n = int(f[0].header["NUM_PSFS"])
            pos = []
            for k in range(n):
                yv, xv = (float(v) for v in f[0].header[f"DET_YX{k}"].strip("()").split(","))
                pos.append((xv, yv))
        self.pos = np.array(pos)
        self.splines = [load_epsf(psf_file, index=k, half_width=half_width, swap_axes=swap_axes) for k in range(n)]
        self.xg = np.unique(self.pos[:, 0])
        self.yg = np.unique(self.pos[:, 1])
        self.centre = int(np.argmin(np.hypot(self.pos[:, 0] - self.xg.mean(), self.pos[:, 1] - self.yg.mean())))
        self.scale = scale
        self.amplification = amplification

    def weights(self, x: float, y: float):
        X = min(max(x * self.scale, self.xg[0]), self.xg[-1])
        Y = min(max(y * self.scale, self.yg[0]), self.yg[-1])
        i = min(np.searchsorted(self.xg, X, side="right") - 1, len(self.xg) - 2)
        j = min(np.searchsorted(self.yg, Y, side="right") - 1, len(self.yg) - 2)
        tx = (X - self.xg[i]) / (self.xg[i + 1] - self.xg[i])
        ty = (Y - self.yg[j]) / (self.yg[j + 1] - self.yg[j])
        w = {}
        for (a, b, wt) in ((i, j, (1 - tx) * (1 - ty)), (i + 1, j, tx * (1 - ty)), (i, j + 1, (1 - tx) * ty),
                           (i + 1, j + 1, tx * ty)):
            k = int(np.flatnonzero((self.pos[:, 0] == self.xg[a]) & (self.pos[:, 1] == self.yg[b]))[0])
            w[k] = w.get(k, 0.0) + wt
        # P = Pc + A * (sum w_k P_k - Pc)
        A = self.amplification
        w = {k: A * v for k, v in w.items()}
        w[self.centre] = w.get(self.centre, 0.0) + (1.0 - A)
        return w

    def __call__(self, x, y, dx, dy):
        return sum(wt * self.splines[k](dx, dy) for k, wt in self.weights(x, y).items() if wt != 0.0)


def pspl(t, t0, tE, u0):
    u = np.sqrt(u0 ** 2 + ((t - t0) / tE) ** 2)
    return (u ** 2 + 2) / (u * np.sqrt(u ** 2 + 4))


def simulate(outdir: str, psf_file: str, size: int = 256, n_images: int = 192, star_density: float = 0.03,
             n_events: int = 12, n_saturated: int = 2, cr_rate: float = 2e-4, max_dither: float = 2.5,
             seed: int = 1, root: str = "sim_t", half_width: int = 10, dither_error: float = 0.0,
             swap_psf_axes: bool = False, sky: float = SKY, psf_variation: float = None,
             event_flux: tuple = (0.0, 400.0), event_u0: tuple = (0.1, 0.03), n_periodic: int = 0,
             n_stochastic: int = 0, variable_flux: tuple = (150.0, 3000.0)) -> dict:
    rng = np.random.default_rng(seed)
    os.makedirs(outdir, exist_ok=True)
    epsf = load_epsf(psf_file, half_width=half_width, swap_axes=swap_psf_axes)
    vpsf = None
    if psf_variation is not None:
        # PSF varying across the simulated image as across a whole 4096-pixel detector
        vpsf = VariableEPSF(psf_file, scale=4096.0 / size, amplification=psf_variation,
                            half_width=half_width, swap_axes=swap_psf_axes)
        star_weights = None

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

    # Periodic and stochastic variables (a separate random stream, so that data sets made without them
    # are unchanged). Times in minutes; the multiplicative light curves are stored in var_curve.
    vrng = np.random.default_rng(seed + 1000)
    pool = np.where((xs > margin) & (xs < size - margin) & (ys > margin) & (ys < size - margin)
                    & (flux > variable_flux[0]) & (flux < variable_flux[1]))[0]
    pool = np.setdiff1d(pool, np.concatenate([sat_idx, ev_idx]))
    n_var = min(n_periodic + n_stochastic, len(pool))
    var_idx = vrng.choice(pool, n_var, replace=False)
    var_type, var_period, var_amp = [], [], []
    var_curve = np.ones((n_var, n_images))
    span = n_images * 15.0
    for q in range(n_var):
        if q < n_periodic:
            P = float(np.exp(vrng.uniform(np.log(60.0), np.log(span / 2.0))))   # 1 hour to half the span
            A = float(vrng.uniform(0.05, 0.3))
            phase = (t / P + vrng.uniform()) % 1.0
            if vrng.uniform() < 0.5:
                var_type.append("sine")
                var_curve[q] = 1.0 + A * np.sin(2 * np.pi * phase)
            else:
                # detached eclipsing binary: primary and secondary eclipses, width 5% of the period
                var_type.append("eclipse")
                w = 0.05
                d1 = np.minimum(np.abs(phase - 0.0), np.abs(phase - 1.0))
                d2 = np.abs(phase - 0.5)
                var_curve[q] = 1.0 - A * np.exp(-0.5 * (d1 / (w / 2.355)) ** 2) - 0.5 * A * np.exp(-0.5 * (d2 / (w / 2.355)) ** 2)
            var_period.append(P)
        else:
            # damped random walk, time scale 2 - 20 hours
            tau = float(vrng.uniform(120.0, 1200.0))
            sig = float(vrng.uniform(0.05, 0.2))
            x = np.zeros(n_images)
            x[0] = vrng.normal(0, sig)
            for k in range(1, n_images):
                a = np.exp(-(t[k] - t[k - 1]) / tau)
                x[k] = a * x[k - 1] + sig * np.sqrt(1 - a * a) * vrng.normal()
            var_type.append("stochastic")
            var_curve[q] = np.clip(1.0 + x, 0.05, None)
            var_period.append(np.nan)
            A = sig
        var_amp.append(A)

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

    if vpsf is not None:
        star_weights = [vpsf.weights(xs[s], ys[s]) for s in range(n_stars)]

    for k in range(n_images):
        rate = np.full((size, size), float(sky))  # [x, y]
        fk = flux.copy()
        fk[ev_idx] *= pspl(t[k], t0, ev_tE, ev_u0)
        if n_var:
            fk[var_idx] *= var_curve[:, k]
        xk = xs + dx[k]
        yk = ys + dy[k]
        ix = np.rint(xk).astype(int)
        iy = np.rint(yk).astype(int)
        for s in range(n_stars):
            x0, y0 = ix[s], iy[s]
            if x0 < -hw or y0 < -hw or x0 >= size + hw or y0 >= size + hw:
                continue
            if vpsf is None:
                stamp = fk[s] * epsf(x0 + offs - xk[s], y0 + offs - yk[s])
            else:
                # the PSF of a star depends on its position (xs, ys), not on the dither
                stamp = fk[s] * sum(wt * vpsf.splines[g](x0 + offs - xk[s], y0 + offs - yk[s])
                                    for g, wt in star_weights[s].items() if wt != 0.0)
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
                 t0=t0, t=t, sat_idx=sat_idx, psf_file=psf_file, psf_index=4, half_width=half_width,
                 psf_variation=np.nan if psf_variation is None else psf_variation, psf_scale=4096.0 / size,
                 swap_psf_axes=swap_psf_axes, var_idx=var_idx, var_type=np.array(var_type, dtype=str),
                 var_period=np.array(var_period), var_amp=np.array(var_amp), var_curve=var_curve)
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
    p.add_argument("--psf-variation", type=float, default=None,
                   help="use a spatially variable PSF (the grid's variation across a whole detector, times this factor)")
    p.add_argument("--event-flux", type=float, nargs=2, default=(0.0, 400.0), help="baseline flux range of event stars")
    p.add_argument("--event-u0", type=float, nargs="+", default=(0.1, 0.03))
    p.add_argument("--n-events", type=int, default=12)
    p.add_argument("--n-periodic", type=int, default=0, help="sinusoidal and eclipsing variables")
    p.add_argument("--n-stochastic", type=int, default=0, help="damped-random-walk variables")
    p.add_argument("--cr-rate", type=float, default=2e-4, help="cosmic-ray hits per pixel per image")
    a = p.parse_args()
    simulate(a.outdir, a.psf, size=a.size, n_images=a.n_images, star_density=a.density, seed=a.seed,
             dither_error=a.dither_error, swap_psf_axes=a.swap_psf_axes, sky=a.sky, cr_rate=a.cr_rate,
             event_flux=tuple(a.event_flux), event_u0=tuple(a.event_u0),
             psf_variation=a.psf_variation, n_events=a.n_events, n_periodic=a.n_periodic,
             n_stochastic=a.n_stochastic)
