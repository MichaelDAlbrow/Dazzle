# Dazzle

A python package for over-sampled image construction, difference-imaging, transient detection, and difference-image PSF
photometry for the Nancy Grace Roman Space Telescope.

The algorithms are described in the accompanying paper.

# Citation

[Albrow, M.D., 2025, AJ, 169, 297](https://iopscience.iop.org/article/10.3847/1538-3881/adc9a1)

# Usage

The tests directory contains sample scripts for running the package. Typically they would be run in the order:

python test_difference_images.py config_paper_split.json

python test_detect.py config_paper_split.json

python test_photometry.py config_paper_split.json

The config file, and the scripts, should be edited for your specific purpose.

# Configuration

A sample json configuration file looks like:

```json
{
  "data_dir": "/home/users/mda45/RomanISIM/Data/paper",
  "data_root": "dazzle_paper_t",
  "output_dir": "/home/users/mda45/RomanISIM/Data/paper_results",
  "input_xrange": [
    0,
    4088
  ],
  "input_yrange": [
    0,
    4088
  ],
  "image_splits": 4,
  "difference_image_iterations": 5
}
```

Most of this is self explanatory. Setting image_splits = 4 means 
that the 4088 x 4088 images are split into 16 x (1022 x 1022)
size, processed in parallel, and with the output sent to different 
directories.

# Changes since the paper version

The code used for the paper is tagged `paper-v1`. The current version is a reviewed and optimised
refactoring (see `review/review.pdf` for details and measurements):

- About 3.4x faster and 2.4x less memory for the reference/difference-image loop, 5-8x faster detection,
  10x faster position fitting. Results agree with `paper-v1` to rounding error where the algorithms
  are unchanged.
- `fit_psf` returns the correct flux uncertainty, 1/sqrt(sum P^2/sigma^2); Eq. 19 of the paper underestimates
  it by a factor of about 2.5.
- `test_photometry.py` uses `photometry.fit_star` (outlier rejection, a centred aperture, no per-image
  renormalisation of the truncated PSF). Set `USE_FIT_STAR = False` for the original algorithm.
- `dazzle.Image` applies `input_xrange` to FITS x and `input_yrange` to FITS y, so section `_i_j` is the
  transpose of the `paper-v1` section `_i_j`.
- Difference images are written as float32 and masks as uint8.
- New: `detect.detect_variables_matched_filter`, a noise-weighted detection statistic.
- `benchmarks/` contains a simulator and regression tests against the paper version.

# Reference


Simulated images used in the paper are available at http://www2.phys.canterbury.ac.nz/data/RomanISIM/


