# Dazzle

A python package for over-sampled image construction, difference-imaging, transient detection, and difference-image PSF
photometry for the Nancy Grace Roman Space Telescope.

The algorithms are described in the accompanying paper.

# Citation

[Albrow, M.D., 2025, AJ, 169, 297](https://iopscience.iop.org/article/10.3847/1538-3881/adc9a1)

# Installation

```bash
git clone https://github.com/MichaelDAlbrow/Dazzle.git
cd Dazzle
pip install -e ".[roman]"     # or: pip install -e .   (without ASDF support)
```

The scripts in `tests/` use the repository copy of the package when run from the repository, and an installed
copy otherwise.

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

Each section is read over its own tile (its *core*) plus an overlap with its neighbours, so that the output
range, which loses the range of the integer dither offsets at each edge, still covers the whole core and
nothing is lost at the joins (only the outer edges of `input_xrange`/`input_yrange` lose those pixels). The
overlap is found from the offsets (at least 8 pixels), or set with `"section_overlap"`. The core is recorded in
the output headers (`DZCORX0`, ...); `stitch_oversampled.py` and `find_variables.py` use each section's core
only, so sources in the overlaps are not duplicated.

Only the files that later steps use are written: the final difference images (`d_`), the oversampled image,
`coverage.fits`, the image catalogue and the offsets. `"write_extra_images": true` also writes diagnostics:
section copies of the input images and their masks (`a_`, `m_`), the outlier masks (`vm_`) and the residuals
in units of their uncertainties (`e_`).

The dither offsets come from the WCS and are refined against the reference image (Eq. 15 of the paper) after
the iterations listed in `"refine_offsets_after"` (0-based; default `[2, 4]` with the default 5
`difference_image_iterations`; `[]` turns refinement off). Outlying pixels (cosmic rays, variables) must be
masked before a refinement, and the reference rebuilt after it, so the default is: build, mask, refine, mask,
refine, final build. On a simulation with 0.05 px (per axis) errors in the WCS offsets this reduced the offset
errors from 0.067 to 0.018 px rms, at no extra cost; refining after iterations 2, 4 and 6 of 7 gave 0.015 px.

# Input images from a list

Instead of `"data_dir"` + `"data_root"`, the configuration can name a text file of input images:

```json
"image_list": "wfi_images.lst",
"data_dir": "/path/to/images",
```

- One image per line, **in time order**; the first is the astrometric reference.
- Blank lines and `#` comments are ignored; only the first item on a line is read, so extra columns are allowed.
- Relative image paths are taken relative to `"data_dir"` if given, otherwise to the list file's directory.
  A relative `"image_list"` path is relative to the configuration file.
- File names must be unique (outputs are named after them); missing files are reported before anything runs.

`test_detect.py` and `test_photometry.py` then read the difference images in the same order.
Without `"image_list"` everything works as before.

# Roman ASDF input, times and the image catalogue

Input images may be Roman WFI Level-2 (`_cal.asdf`) files or FITS as before, chosen by file extension
(`dazzle/image_io.py`). ASDF needs `roman_datamodels` (and `gwcs`), as installed on the Roman Research Nexus.

- Pixels: `data` and `err`; pixels with any of the DQ flags in `"dq_bad_flags"` get zero weight.
  Default: `DO_NOT_USE, SATURATED, DEAD, NON_SCIENCE, REFERENCE_PIXEL, NO_GAIN_VALUE, NO_FLAT_FIELD`
  (`JUMP_DET` pixels are kept). Set e.g. `"dq_bad_flags": ["DO_NOT_USE", "SATURATED", "HOT"]` in the config.
- WCS: the file's gwcs. Each image's offset from the reference is now measured at the centre of the section
  being processed (with real distortion it varies across the detector).
- Times: `meta.exposure.start_time` / `end_time` (UTC), mid-point = their mean.

Outputs (all FITS):
- `<output_dir>/image_catalogue.fits`: one row per input image, in processing order, written before any
  processing: name, file, MJD start/mid/end, exposure time, filter, detector, program, visit and observation
  ids, exposure number, dither pattern names, PA_V3, reference RA/Dec, `t_hours`. Warnings are printed if
  the images mix filters or detectors, or are not in time order.
- `<output_dir>_i_j/image_catalogue.fits`: the same per section, plus the offsets from the reference image
  (`wcs_dx`, `wcs_dy`, `dx_int`, `dx_sub`, ...) and the number of zero-weight pixels.
- Difference-image headers carry `SRCFILE`, `MJD-BEG`, `MJD-MID`, `MJD-END`, `EXPTIME`, `FILTER`, `DETECTOR`.
  Output names are the input names with `.asdf` replaced by `.fits`.
- `test_photometry.py` uses `MJD-MID` for the light-curve times (minutes from the first image) and adds an
  `mjd_mid` column to the `.phot` files; it falls back to a fixed cadence only if the times are missing.

`benchmarks/fits_to_roman_asdf.py` converts the simulated FITS images into Level-2 ASDF files for testing.

# Empirical ePSF

`tests/make_epsf.py` builds a spatially variable effective PSF from the oversampled images of a
`test_difference_images.py` run (all sections), for use in the photometry instead of a model PSF:

```bash
python ~/Packages/Dazzle/tests/make_epsf.py config.json
```

It picks bright, unsaturated PSF stars in every section, models and subtracts their neighbours, and fits each
sample of the ePSF as a polynomial in detector position (degree 2 by default). The result,
`<output_dir>/epsf/epsf_grid.fits`, is a 5 x 5 grid in WebbPSF format; set `"psf_file"` to it in the
configuration and `test_photometry.py` uses it (and its orientation) automatically. Also written:
`epsf_stars.fits` (the PSF stars) and `epsf.png` (the ePSF across the detector, its variation, the stars).

Options go in an `"epsf"` block of the configuration, e.g. `"epsf": {"degree": 2, "grid": 5, "psf_snr_min": 60}`;
see `dazzle/epsf.py` (`DEFAULTS`) for all of them. The ePSF is normalised within `half_width` (12) pixels.

It works on existing runs; newer runs of `test_difference_images.py` also record each section's geometry in the
oversampled image header and write `coverage.fits` (the fraction of images with a usable pixel), which makes it
faster. On simulations with a strongly varying PSF in a crowded field, the ePSF matches the true one to 0.15% of
the peak (rms within 3 pixels), and its contribution to star-to-star flux errors is about 0.4%
(`benchmarks/check_epsf.py`, `benchmarks/epsf_photometry.py`).

# Stitching the sections

`tests/stitch_oversampled.py` puts the oversampled images of all the sections into one image of the detector,
with a TAN-SIP WCS fitted to that of the first input image:

```bash
python ~/Packages/Dazzle/tests/stitch_oversampled.py config.json --bin 10      # native pixels (~67 MB)
python ~/Packages/Dazzle/tests/stitch_oversampled.py config.json --region 1500 2000 2000 2500
```

`--bin B` averages B x B samples; `--region X0 X1 Y0 Y1` (detector pixels) cuts out a region. At full resolution
the whole detector is 6.7 GB (written through a memory map). Each section contributes its core, so there are no
gaps between sections (runs made before sections overlapped have NaN gaps of a few pixels at the joins). Output: `<output_dir>/oversampled_stitched.fits`
or `--output`.

# Variable stars

`tests/find_variables.py` searches the difference images of a `test_difference_images.py` run for variable
objects of every kind (periodic, stochastic, single events), not only microlensing:

```bash
python ~/Packages/Dazzle/tests/find_variables.py config.json
```

For each section it filters every difference image with the PSF and builds variability maps: a robust,
clipped chi-squared about the mean, and a lag-1 statistic (sum of products of successive deviations in time
order), which picks up slow, correlated variation that is invisible epoch by epoch while ignoring single cosmic
rays. Both are converted to significances in robust units; candidates are local maxima above `threshold` (8).
Each candidate is then measured with PSF photometry at a refined position, and its light curve characterised:
Lomb-Scargle period and false-alarm probability (with a check for eclipsing binaries found at half their
period), amplitude, skewness, and a class: `periodic`, `single event (brightening/dimming)`, `variable`
(aperiodic but coherent), `excess scatter`, `weak`, `artefact?` (flux correlated with the dither phase),
`near saturated star` or `too few points`.

On real data the difference-image residuals of bright stars exceed their uncertainties (PSF, flat-field and
sub-pixel errors), so every bright star would have a large chi-squared. The significances are therefore measured
against stars of similar brightness: the median and scatter of each statistic at the centres of stars are found
as functions of their brightness, and a candidate must stand out from those. Brightness is estimated from the
source noise in the uncertainties of the difference images (`"brightness": "errors"`, the default), or from the
oversampled reference (`"reference"`, which can be corrupted near saturated stars); `"none"` turns this off. The lag-1 statistic is the autocorrelation of the
deviations, which does not grow with underestimated errors, and the clipping limits scale with each pixel's own
scatter. Light-curve uncertainties smaller than the point-to-point scatter are scaled up to it before classification, so
the classes are relative to the real noise. Periodic candidates are also checked against the dither pattern
(class `artefact?`), periods shorter than
`min_period_cadences` (4) cadences are not searched, and periods shared by many candidates are classed
`common period`; periods at a multiple of a period of the exposure sequence (a peak of the spectral window of
the observation times) are classed `sampling harmonic`. Sections already done are skipped unless `--redo`, so an
interrupted run carries on where it stopped, and a section that fails is reported and skipped. Light curves and plots of the likely
variables (classes `periodic`, `single event`, `variable`) are in `variables/`, those of the other candidates in
`variables/rejected/`.

`tests/collect_variables.py config.json [more configs] [--dest DIR] [--rejected-dest REJ] [--no-rejected]`
copies the light curves and plots of all sections into two directories: the likely variables into `DIR`
(default `variables_collected`) and the rejected candidates into `REJ` (default `DIR_rejected`). Files are named
`<field><split>_var_NNNN` (e.g. `wfi02_f146_3_4_var_0001.png`), and each directory has an index
(`variables_index.csv`, `rejected_index.csv`) with class, period, position, RA/Dec, median flux and
significance; `--no-rejected` copies the likely variables only.

Use the ePSF (`"psf_file"`); options go in a `"variables"` block, e.g. `"variables": {"threshold": 10}`; see
`dazzle/variability.py` (`DEFAULTS`). `DAZZLE_PROCESSES` sets the number of sections processed at once.
Output, in `<output_dir>`: `variables.fits` (all candidates with positions, RA/Dec, significances, periods,
classes, sorted by significance) and `variables.png`; per section, `variables/var_maps.fits` (significance maps),
`candidates.fits`, and a light curve (`var_NNNN.phot`: time in minutes, flux, error, chi2, MJD) and plot for each
candidate. The plot also shows a cutout of the oversampled reference around the star (`cutout_half_width`, 20
native pixels), its RA and Dec, and its median flux: the PSF-fitted flux of the star in the oversampled
reference plus the median difference flux (also in the tables: `ra`, `dec`, `reference_flux`, `median_flux`). Times come from the image MJDs. On a simulation (160 epochs, 15-minute cadence), 49 of 51 injected
variables were found (all sinusoidal and microlensing, 15/16 eclipsing, 14/15 stochastic); periods were right
for most, but eclipsing binaries with equal eclipses keep half their period, periodic classification needs at
least 2.5 cycles, and long microlensing events are classed `variable`.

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


