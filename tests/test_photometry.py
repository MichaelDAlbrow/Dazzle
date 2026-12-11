import sys
import os
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.optimize import curve_fit

from multiprocessing import Pool
from functools import partial

from context import utils, photometry

# For parallel processing. Set this to 1 if you don't want parallel processing.
# MAX_PARALLEL_PROCESSES = 1
MAX_PARALLEL_PROCESSES = int(os.cpu_count() / 2)

# True : photometry.fit_star (position from the images around the detected peak, outlier rejection,
#        centred aperture, no per-image renormalisation of the PSF, corrected uncertainties).
# False: the algorithm of the original script (optimize_position_stack on all images, PSF truncated at
#        aperture_radius and renormalised on every image), evaluated with the vectorised code.
USE_FIT_STAR = True

# Orientation of the PSF grid relative to the images. True is what the original code did.
# Run benchmarks/check_psf_orientation.py on your difference images to find out which is right.
photometry.SWAP_PSF_AXES = True

CADENCE = 15.0  # minutes; only used if the difference images carry no exposure times

# Light curves with fewer valid (finite) flux measurements than this are not saved, plotted or fitted.
MIN_VALID_EPOCHS = 10


def ulens_model1(t: np.ndarray, u0: float, t0: float, tE: float, base_flux: float) -> np.ndarray:
    """Return PSPL microlensing model for given parameters at t."""
    u = np.sqrt(u0 ** 2 + (t - t0) ** 2 / tE ** 2)
    a = (u ** 2 + 2) / (u * np.sqrt(u ** 2 + 4))
    return base_flux * (a - 1.0)


def ulens_model2(t: np.ndarray, u0: float, t0: float, tE: float, base_flux: float, base_measure: float) -> np.ndarray:
    """Return PSPL microlensing model for given parameters at t."""
    return ulens_model1(t, u0, t0, tE, base_flux) + base_measure


def fit_ulens(t: np.ndarray, f: np.ndarray, err_f: np.ndarray, params_guess: list[float] = None) -> list[float]:
    """Fit ulens model to given data. Unless a starting point is given, several starting values of
    (u0, tE) are tried and the fit with the lowest chi^2 is returned."""
    good = np.isfinite(f) & np.isfinite(err_f) & (err_f > 0)
    if np.count_nonzero(good) < MIN_VALID_EPOCHS:
        raise RuntimeError(f"only {np.count_nonzero(good)} valid epochs; not fitting a PSPL model")
    t, f, err_f = t[good], f[good], err_f[good]
    if params_guess is not None:
        guesses = [params_guess]
    else:
        guesses = [[u0, t[np.argmax(f)], tE, np.max(f) * u0] for u0 in (0.01, 0.1) for tE in (5.0, 50.0, 500.0)]

    best = None
    for guess in guesses:
        try:
            params, cov = curve_fit(ulens_model1, t, f, p0=guess, sigma=err_f, absolute_sigma=True)
            params, cov = curve_fit(ulens_model2, t, f, p0=params.tolist() + [0.0], sigma=err_f, absolute_sigma=True)
        except (RuntimeError, ValueError, TypeError):
            continue
        chi2 = np.sum(((f - ulens_model2(t, *params)) / err_f) ** 2)
        if np.isfinite(chi2) and (best is None or chi2 < best[0]):
            best = (chi2, params, cov)

    if best is None:
        raise RuntimeError("PSPL fit did not converge")

    return best[1], best[2]


def phot_multiple(images: list[photometry.Image], detections: np.ndarray, psf_grid, timescale: float,
                  image_offset: (int, int) = (0, 0), root_out: str = "var",
                  position_convergence_size: int = 4, aperture_radius: int = 3,
                  plot_ulens_model: bool = False, make_stamps: bool = False) -> None:
    """
    Fit PSFs to the image stack for each detection.

    detections has columns (image index of peak, x, y, ...) as written by test_detect.py, with x and y
    in the frame of the detection stack, which is displaced from the reference frame by the largest
    integer dither. (The original script used these coordinates as if they were in the reference frame
    and relied on the +/- 2 pixel grid search to absorb the difference.)
    """

    print("Multiple image photometry ...")

    dx_max = max(im.dx_int for im in images)
    dy_max = max(im.dy_int for im in images)
    shape = images[0].data.shape
    # Time in minutes from the first image: from the exposure mid-times in the difference-image headers
    # (MJD-MID), or, if any image has none (e.g. FITS simulations), image index x CADENCE as before.
    mjd = np.array([getattr(im, "mjd", np.nan) for im in images], dtype=float)
    if np.all(np.isfinite(mjd)):
        t = (mjd - mjd[0]) * 1440.0
    else:
        t = np.arange(len(images)) * CADENCE
        mjd = np.full(len(images), np.nan)

    for m, det in enumerate(np.atleast_2d(detections)):

        if os.path.exists(f"{root_out}_{m:04d}_lightcurve.png"):
            continue

        k_peak = int(det[0])
        ref_pos = (int(det[1]) - dx_max, int(det[2]) - dy_max)

        if not (10 <= ref_pos[0] <= shape[0] - 10 and 10 <= ref_pos[1] <= shape[1] - 10):
            continue

        try:
            if USE_FIT_STAR:
                half = max(5, int(np.ceil(2.5 * timescale)))
                epochs = np.arange(max(0, k_peak - half), min(len(images), k_peak + half + 1))
                r = photometry.fit_star(images, psf_grid, ref_pos, rad=position_convergence_size + 1,
                                        fit_radius=aperture_radius, image_offset=image_offset, epochs=epochs)
                pos = r["position"]
            else:
                pos = photometry.optimize_position_stack(images, ref_pos, psf_grid, position_convergence_size,
                                                         image_offset=image_offset, verbose=False)
                r = photometry.photometry_stack(images, psf_grid, pos, aperture_radius, image_offset=image_offset,
                                                normalize="stamp")
        except ValueError as e:
            print(f"Detection {m}: {e}")
            continue

        flux, err_flux = r["flux"], r["err_flux"]
        n_valid = int(np.count_nonzero(np.isfinite(flux)))
        if n_valid < MIN_VALID_EPOCHS:
            # Typically a detection on the residuals of a saturated star, where the central pixel has
            # no weight in most images. Nothing useful can be measured.
            print(f"Detection {m}: position ({pos[0]:.3f}, {pos[1]:.3f}), only {n_valid} valid epochs; skipped")
            continue
        print(f"Detection {m}: position ({pos[0]:.3f}, {pos[1]:.3f}), {n_valid} valid epochs, "
              f"peak flux {np.nanmax(flux):.2f}")

        if make_stamps:
            for i in range(len(images)):
                utils.write_as_fits(f"{root_out}_{m:04d}_{i:04d}_stamp_diff.fits", r["data"][i])
                utils.write_as_fits(f"{root_out}_{m:04d}_{i:04d}_stamp_pdiff.fits",
                                    r["data"][i] - np.nan_to_num(flux[i]) * r["psf"][i])

        np.savetxt(f"{root_out}_{m:04d}.phot",
                   np.vstack((t, flux, err_flux, r["aperture_flux"], r["chi2"], r["n_pix"], mjd)).T,
                   fmt='%10.4f   %12.4f   %12.4f   %12.4f   %12.4f   %4d   %14.7f',
                   header=f"position {pos[0]:.4f} {pos[1]:.4f}\n"
                          f"t(min)  flux  err_flux  aperture_flux  chi2  n_pix  mjd_mid(UTC)")

        fig, ax = plt.subplots(2, 1, figsize=(9, 8))

        ax[0].errorbar(t, flux, err_flux, fmt=".", c='b')

        imax = int(np.nanargmax(flux))
        ind_range = np.arange(max(0, imax - 10), min(len(images), imax + 11))

        if plot_ulens_model:

            try:
                params, cov = fit_ulens(t, flux, err_flux)
            except (RuntimeError, ValueError, TypeError) as e:
                print(f"Detection {m}: PSPL fit failed ({e})")
                params = None

            if params is not None:
                tt = np.linspace(t[0], t[-1], 1001)
                ax[0].plot(tt, ulens_model2(tt, *params), 'r')
                tt_zoom = np.linspace(t[ind_range][0], t[ind_range][-1], 1001)
                ax[1].plot(tt_zoom, ulens_model2(tt_zoom, *params), 'r')

        ax[1].errorbar(t[ind_range], flux[ind_range], err_flux[ind_range], fmt=".", c="b")

        for axis in ax:
            axis.tick_params(axis='y', which='both', direction='in', right=True)
            axis.tick_params(axis='x', which='both', direction='in', top=True)
            axis.set_xlabel('Time (min)')
            axis.set_ylabel('Flux')

        fig.tight_layout()
        plt.savefig(f"{root_out}_{m:04d}_lightcurve.png")
        plt.close(fig)


def process_image_section(config_data: dict, psf_file: str, label: str, image_offset: (int, int) = (0, 0),
                          timescales=None) -> None:

    if timescales is None:
        timescales = [2, 4]

    file_iteration_number = f"{config_data['difference_image_iterations']:02d}"

    # Difference images are in the section's output directory; detections are in its sub-directory.
    image_dir = f"{config_data['output_dir']}{label}"
    output_dir = f"{image_dir}/detected_variables"
    # in input-image (time) order
    files = utils.difference_image_files(config_data, image_dir, config_data['difference_image_iterations'])

    images = [photometry.Image(f) for f in files]

    # Outside the section's output range the difference images hold raw data: give it zero weight
    try:
        from context import epsf
        sec = next(s for s in epsf.sections_from_config(config_data) if s.label == label)
        photometry.mask_outside_output(images, sec.xrange, sec.yrange)
    except (FileNotFoundError, StopIteration, ValueError) as e:
        print(f"{label}: could not determine the output range ({e}); stars near the section edges may be affected")

    # The PSF grid is read in each worker process (it does not need to be pickled, and the
    # module-level variable of the original script was undefined in spawned workers).
    psf_grid = photometry.read_psf_grid(psf_file)

    for timescale in timescales:

        detections = np.atleast_2d(np.loadtxt(f"{output_dir}/variables_{timescale}.txt"))
        if detections.size == 0:
            continue

        phot_multiple(images, detections, psf_grid, float(timescale), image_offset,
                      f"{output_dir}/variables_{timescale}_d{file_iteration_number}",
                      position_convergence_size=4, aperture_radius=3, plot_ulens_model=True, make_stamps=False)


if __name__ == "__main__":

    #
    #  Configuration
    #

    print(sys.argv)

    config_data = utils.read_config(utils.find_config(sys.argv[1], __file__))

    config_data.setdefault("expand_factor", 1.2)
    config_data.setdefault("image_splits", 1)
    config_data.setdefault("difference_image_iterations", 5)

    # The PSF grid: "psf_file" in the configuration file, else PSFs/ in this package, else PSFs/ in a
    # copy of the original repository alongside this one.
    here = os.path.dirname(os.path.abspath(__file__))
    PSF_name = "wfi_sca01_f146_fovp101_samp10_npsf9.fits"
    candidates = [config_data.get("psf_file"), f"{here}/../PSFs/{PSF_name}", f"{here}/../../Dazzle/PSFs/{PSF_name}"]
    PSF_file = next((os.path.abspath(c) for c in candidates if c and os.path.exists(c)), None)
    if PSF_file is None:
        raise FileNotFoundError(f"PSF grid {PSF_name} not found; set \"psf_file\" in {sys.argv[1]}.")

    # An empirical ePSF from make_epsf.py says in its header which way round it is; for other grids
    # keep the setting at the top of this script.
    if not photometry.psf_axes_swapped(PSF_file):
        photometry.SWAP_PSF_AXES = False
    print(f"PSF grid: {PSF_file} (SWAP_PSF_AXES = {photometry.SWAP_PSF_AXES})")

    #
    #   Set up image sections
    #

    splits = config_data["image_splits"]
    section_size_x = (config_data["input_xrange"][1] - config_data["input_xrange"][0]) // splits
    section_size_y = (config_data["input_yrange"][1] - config_data["input_yrange"][0]) // splits

    labels = []
    offsets = []
    for i in range(splits):
        for j in range(splits):
            labels.append(f"_{i}_{j}")
            # Detector coordinates [x, y] of the section's first pixel (dazzle.Image now applies
            # input_xrange to FITS x and input_yrange to FITS y).
            offsets.append((config_data["input_xrange"][0] + i * section_size_x,
                            config_data["input_yrange"][0] + j * section_size_y))

    #
    #   Process each image section
    #

    if MAX_PARALLEL_PROCESSES > 1 and len(labels) > 1:

        with Pool(min(len(labels), MAX_PARALLEL_PROCESSES)) as pool:
            pool.starmap(partial(process_image_section, config_data, PSF_file), zip(labels, offsets))

    else:

        for label, offset in zip(labels, offsets):
            process_image_section(config_data, PSF_file, label, image_offset=offset)
