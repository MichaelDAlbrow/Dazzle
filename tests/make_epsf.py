"""
Build an empirical, spatially variable ePSF from the oversampled images of a test_difference_images.py run.

    python make_epsf.py config.json

Uses the same configuration file. Options may be set in an "epsf" block, e.g.

    "epsf": {"half_width": 12, "degree": 2, "grid": 5, "psf_snr_min": 40}

(see dazzle.epsf.DEFAULTS for all of them). Output, in <output_dir>/epsf/:

    epsf_grid.fits   the ePSF on a grid x grid set of detector positions, in WebbPSF format: give it to
                     test_photometry.py as "psf_file". Extension COEFFS holds the polynomial model itself.
    epsf_stars.fits  the PSF stars: position, flux, background, residual, whether used
    epsf.png         the ePSF across the detector, its variation, and where the PSF stars are
"""

import sys
import time

from context import utils, epsf

if __name__ == "__main__":

    config_data = utils.read_config(utils.find_config(sys.argv[1], __file__))
    config_data.setdefault("expand_factor", 1.2)
    config_data.setdefault("image_splits", 1)

    t0 = time.time()
    result = epsf.make_epsf(config_data)
    print(f"Done in {time.time() - t0:.0f} s. Set \"psf_file\": \"{result['grid_file']}\" in the configuration "
          f"to use this ePSF for the photometry.")
