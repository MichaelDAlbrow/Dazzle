"""
Compare an empirical ePSF grid (tests/make_epsf.py) with the true ePSF of a simulate.py data set.

    python check_epsf.py EPSF_GRID.fits DATA_DIR/truth.npz [PSF_GRID_USED_BY_THE_SIMULATOR]

(the last argument is only needed for truth files written by older versions of simulate.py)

For every grid position, the true ePSF (with the simulator's spatial variation, if any) is aligned to the
empirical one (best sub-sample shift and flux scale, since the two may define the centre differently) and
the difference is reported relative to the peak:
    core   rms of the difference within 3 pixels of the centre
    all    rms within the whole ePSF
    var    rms of (true ePSF here - true ePSF at the centre of the field) within 3 pixels: the size of the
           spatial variation that the model has to capture
"""

import os
import sys

import numpy as np
from astropy.io import fits
from scipy.ndimage import map_coordinates, spline_filter
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from simulate import load_epsf, VariableEPSF  # noqa: E402

grid_file, truth_file = sys.argv[1], sys.argv[2]
tr = dict(np.load(truth_file, allow_pickle=True))
# defaults for truth files from older versions of simulate.py (constant PSF, index 4, half-width 10)
tr.setdefault("psf_file", sys.argv[3] if len(sys.argv) > 3 else None)
tr.setdefault("half_width", 10)
tr.setdefault("psf_variation", np.nan)
tr.setdefault("swap_psf_axes", False)
if tr["psf_file"] is None:
    sys.exit("This truth file does not name the simulator's PSF grid: give it as the third argument.")
with fits.open(grid_file) as f:
    cube = f[0].data.astype(float)          # [g, y, x]
    h = f[0].header
os_ = int(h["OVERSAMP"])
pos = []
for i in range(int(h["NUM_PSFS"])):
    yv, xv = (float(v) for v in h[f"DET_YX{i}"].strip("()").split(","))
    pos.append((xv, yv))
pos = np.array(pos)

n = cube.shape[1] // 2
u = np.arange(-n, n + 1) / os_
psf_file = str(tr["psf_file"])
hw = int(tr["half_width"])
var = float(tr["psf_variation"])
if np.isfinite(var):
    vp = VariableEPSF(psf_file, scale=float(tr["psf_scale"]), amplification=var, half_width=hw,
                      swap_axes=bool(tr["swap_psf_axes"]))
    true = lambda x, y, dx, dy: vp(x, y, dx, dy)
else:
    e = load_epsf(psf_file, half_width=hw, swap_axes=bool(tr["swap_psf_axes"]))
    true = lambda x, y, dx, dy: e(dx, dy)

R2 = u[:, None] ** 2 + u[None, :] ** 2
core = R2 <= 9
xc, yc = pos[:, 0].mean(), pos[:, 1].mean()
T0 = true(xc, yc, u, u)

print(f"{'x':>7s} {'y':>7s} {'shift x':>8s} {'shift y':>8s} {'core':>7s} {'all':>7s} {'var':>7s}   (rms / peak)")
res = []
for g, (x, y) in enumerate(pos):
    E = cube[g].T                       # -> [x, y]
    T = true(x, y, u, u)                # [x, y]
    coef = spline_filter(T, order=3, mode="constant")
    kx = np.arange(E.shape[0], dtype=float)

    def shifted(sx, sy):
        X, Y = np.meshgrid(kx + sx * os_, kx + sy * os_, indexing="ij")
        return map_coordinates(coef, [X, Y], order=3, prefilter=False, mode="constant")

    def cost(v):
        Ts = shifted(*v)
        a = np.sum(Ts[core] * E[core]) / np.sum(Ts[core] ** 2)
        return np.sum((E[core] - a * Ts[core]) ** 2)

    r = minimize(cost, [0.0, 0.0], method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-14})
    Ts = shifted(*r.x)
    a = np.sum(Ts[core] * E[core]) / np.sum(Ts[core] ** 2)
    d = E - a * Ts
    pk = (a * Ts).max()
    c_rms = np.sqrt(np.mean(d[core] ** 2)) / pk
    all_rms = np.sqrt(np.mean(d[R2 <= (n / os_) ** 2] ** 2)) / pk
    v_rms = np.sqrt(np.mean((T - T0)[core] ** 2)) / T0.max()
    res.append((c_rms, all_rms, v_rms))
    print(f"{x:7.1f} {y:7.1f} {r.x[0]:8.3f} {r.x[1]:8.3f} {100 * c_rms:6.2f}% {100 * all_rms:6.2f}% {100 * v_rms:6.2f}%")
res = np.array(res)
print(f"\nmedian: core {100 * np.median(res[:, 0]):.2f}%, all {100 * np.median(res[:, 1]):.2f}% of peak; "
      f"spatial variation to be captured: {100 * np.median(res[:, 2]):.2f}%")
