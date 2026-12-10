"""
Monte-Carlo check of the uncertainty of the optimal PSF flux estimate (Eqs. 18 and 19 of the paper).

For F = sum(P D / s^2) / sum(P^2 / s^2) with independent Gaussian pixel noise of standard deviation s,
    var(F) = 1 / sum(P^2 / s^2).
Eq. 19 of the paper, and fit_psf in the original code, have  sum(P^2) / sum(P^2 / s^2)  instead.

    python check_error_formula.py PSFs/wfi_sca01_f146_fovp101_samp10_npsf9.fits
"""
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore")
from photutils.psf import GriddedPSFModel  # noqa: E402

try:
    from photutils.psf import webbpsf_reader
    grid = webbpsf_reader(sys.argv[1])
except ImportError:
    grid = GriddedPSFModel.read(sys.argv[1], format="webbpsf")

rng = np.random.default_rng(1)
print(f"{'radius':>6s} {'empirical sd':>13s} {'1/sqrt(sum P^2/s^2)':>20s} {'Eq. 19':>10s} {'Eq.19 / empirical':>18s}")
for rad in (3, 5, 8):
    x = np.arange(2000 - rad, 2000 + rad + 1)
    xx, yy = np.meshgrid(x, x)
    xpos, ypos = 2000.23, 1999.61
    P = grid.evaluate(xx, yy, 1.0, xpos, ypos)
    P[(xx - xpos) ** 2 + (yy - ypos) ** 2 > rad ** 2] = 0.0
    P /= P.sum()
    true_flux = 500.0
    sigma = np.sqrt((30.0 + true_flux * P) / 145.92 + 0.05 ** 2)  # sky + star, e-/s
    w = 1.0 / sigma ** 2
    D = true_flux * P + rng.normal(size=(20000,) + P.shape) * sigma
    F = np.sum(P * D * w, axis=(1, 2)) / np.sum(P * P * w)
    correct = 1.0 / np.sqrt(np.sum(P * P * w))
    eq19 = np.sqrt(np.sum(P * P) / np.sum(P * P * w))
    print(f"{rad:6d} {F.std():13.4f} {correct:20.4f} {eq19:10.4f} {eq19 / F.std():18.3f}")
