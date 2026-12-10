import sys
import os
import numpy as np

import matplotlib.pyplot as plt

from astropy.io import fits
from photutils.psf import GriddedPSFModel

from scipy.optimize import curve_fit

from multiprocessing import Pool
from functools import partial
from typing import List, Tuple, Optional, Any

from context import utils, photometry

# For parallel processing. Set this to 1 if you don't want parallel processing.
# max_parallel_processes = 1
MAX_PARALLEL_PROCESSES = int(os.cpu_count() / 2)


def ulens_model1(t: np.ndarray, u0: float, t0: float, tE: float, base_flux: float) -> np.ndarray:
    """Return PSPL microlensing model for given parameters at t.    """
    u = np.sqrt(u0 ** 2 + (t - t0) ** 2 / tE ** 2)
    a = (u ** 2 + 2) / (u * np.sqrt(u ** 2 + 4))
    return base_flux * (a - 1.0)


def ulens_model2(t: np.ndarray, u0: float, t0: float, tE: float, base_flux: float, base_measure: float) -> np.ndarray:
    """Return PSPL microlensing model for given parameters at t."""
    return ulens_model1(t, u0, t0, tE, base_flux) + base_measure


def fit_ulens(t: np.ndarray, f: np.ndarray, err_f: np.ndarray, params_guess: List[float] = None) -> Tuple[Any, Any]:
    """Fit ulens model to given data."""

    print(f)
    good = ~np.isnan(f)
    if params_guess is None:
        params_guess = [0.01, 2180, 5.0, np.max(f[good])]
    params, cov = curve_fit(ulens_model1, t[good], f[good], p0=params_guess, sigma=err_f[good], absolute_sigma=True)
    params = params.tolist()
    params.append(0.0)
    params, cov = curve_fit(ulens_model2, t[good], f[good], p0=params, sigma=err_f[good], absolute_sigma=True)

    return params, cov


def fit_ulens_base(t: np.ndarray, f: np.ndarray, err_f: np.ndarray, fixed_params: list,
                   params_guess: list[float] = None) -> Tuple[Any, Any]:
    """Fit ulens model to given data."""
    print(f)
    good = ~np.isnan(f)
    if params_guess is None:
        params_guess = [np.max(f[good]), 0.0]
    func = lambda t, a, b: ulens_model2(t, *(fixed_params + [a, b]))
    params, cov = curve_fit(func, t[good], f[good], p0=params_guess, sigma=err_f[good], absolute_sigma=True)

    return params, cov


def optimize_initial_position(images: List[photometry.Image],
                              initial_pos: Tuple[int, int],
                              psf_grid: GriddedPSFModel,
                              convergence_size: int,
                              offset: Tuple[int, int]) -> Tuple[float, float]:
    """Optimize the reference position across an image stack."""

    try:
        ref_pos = photometry.optimize_position_stack(images, initial_pos, psf_grid, convergence_size,
                                                     image_offset=offset)
    except ValueError:
        raise ValueError("Position optimization failed")

    return ref_pos[0], ref_pos[1]


def compute_photometry(images: List[photometry.Image],
                       direct_images: Optional[List[np.ndarray]],
                       pos: Tuple[float, float],
                       psf_grid: GriddedPSFModel,
                       aperture_radius: int,
                       offset: Tuple[int, int]) -> Tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute PSF and aperture photometry for a stack of images at a given position."""

    flux = np.zeros(len(images))
    err_flux = np.zeros(len(images))
    base_flux = np.zeros(len(images))
    aperture_flux = np.zeros(len(images))
    err_aperture_flux = np.zeros(len(images))
    pixel_max_diff = np.zeros(len(images))
    pixel_max_direct = np.zeros(len(images))

    direct_images = direct_images or ["" for _ in images]

    for i, (im, direct_im) in enumerate(zip(images, direct_images)):

        xgrid, ygrid = int(np.rint(pos[0] + im.dx_int + im.dx_sub)), int(np.rint(pos[1] + im.dy_int + im.dy_sub))
        x = np.arange(xgrid - aperture_radius, xgrid + aperture_radius + 1)
        y = np.arange(ygrid - aperture_radius, ygrid + aperture_radius + 1)

        z = evaluate_psf(pos, psf_grid, aperture_radius, offset, im)

        if z.shape == im.data[x[0]:x[-1] + 1, y[0]:y[-1] + 1].shape:
            flux[i], err_flux[i] = photometry.fit_psf(
                z, im.data[x[0]:x[-1] + 1, y[0]:y[-1] + 1], im.inv_var[x[0]:x[-1] + 1, y[0]:y[-1] + 1]
            )

            condition = z > 0.01 * np.max(z)
            pixel_max_diff[i] = np.max(im.data[x[0]:x[-1] + 1, y[0]:y[-1] + 1][condition])
            pixel_max_direct[i] = (np.max(direct_im[x[0]:x[-1] + 1, y[0]:y[-1] + 1][condition])
                                   if isinstance(direct_im, np.ndarray) else np.nan)

            if im.inv_var[xgrid, ygrid] < 1e-6:
                flux[i] = np.nan

            aperture_flux[i] = np.sum(im.data[x[0]:x[-1] + 1, y[0]:y[-1] + 1])
            err_aperture_flux[i] = np.sqrt(aperture_flux[i])
        else:
            flux[i], err_flux[i], pixel_max_diff[i], pixel_max_direct[i] = np.nan, 1e5, np.nan, np.nan

    return flux, err_flux, base_flux, aperture_flux, err_aperture_flux, pixel_max_diff, pixel_max_direct


def evaluate_psf(pos: Tuple[float, float], psf_grid: GriddedPSFModel, aperture_radius: int,
                 offset: Tuple[int, int], im: photometry.Image) -> np.ndarray:
    """Evaluate the PSF model at a given position for an image."""

    xpos = pos[0] + im.dx_int + im.dx_sub
    ypos = pos[1] + im.dy_int + im.dy_sub
    xgrid, ygrid = int(np.rint(xpos)), int(np.rint(ypos))

    x = np.arange(xgrid - aperture_radius, xgrid + aperture_radius + 1)
    y = np.arange(ygrid - aperture_radius, ygrid + aperture_radius + 1)
    xx, yy = np.meshgrid(x + offset[0], y + offset[1])

    z = psf_grid.evaluate(yy, xx, 1.0, ypos + offset[1], xpos + offset[0]).T
    z[(xx - xpos - offset[0]) ** 2 + (yy - ypos - offset[1]) ** 2 > aperture_radius ** 2] = 0.0

    return z


def plot_image_stamps(images: List[photometry.Image],
                      flux: np.ndarray,
                      pos: Tuple[float, float],
                      psf_grid: GriddedPSFModel,
                      root_out: str,
                      m: int,
                      aperture_radius: int,
                      offset: Tuple[int, int]) -> None:
    """Generate multi-panel plots of PSF, data, and residuals."""

    columns_per_page, rows_per_page = 2, 10
    images_per_page = columns_per_page * rows_per_page

    for i, im in enumerate(images):

        counter = i % images_per_page
        page = i // images_per_page

        if counter == 0:
            fig, ax = plt.subplots(rows_per_page, 3 * columns_per_page, figsize=(20, 30))

        row = counter % rows_per_page
        col = counter // rows_per_page

        xgrid, ygrid = int(np.rint(pos[0] + im.dx_int + im.dx_sub)), int(np.rint(pos[1] + im.dy_int + im.dy_sub))
        x = np.arange(xgrid - aperture_radius, xgrid + aperture_radius + 1)
        y = np.arange(ygrid - aperture_radius, ygrid + aperture_radius + 1)

        z = evaluate_psf(pos, psf_grid, aperture_radius, offset, im)

        d_max = 0.5 * np.max([np.max(im.data[x[0]:x[-1] + 1, y[0]:y[-1] + 1]),
                              -np.min(im.data[x[0]:x[-1] + 1, y[0]:y[-1] + 1])])

        ax[row, 3 * col + 0].imshow(z, origin='lower', extent=[y[0] - 0.5, y[-1] + 0.5, x[0] - 0.5, x[-1] + 0.5])
        cm2 = ax[row, 3 * col + 1].imshow(im.data[x[0]:x[-1] + 1, y[0]:y[-1] + 1], origin='lower',
                                          vmin=-d_max, vmax=d_max, cmap='bwr',
                                          extent=[y[0] - 0.5, y[-1] + 0.5, x[0] - 0.5, x[-1] + 0.5])
        ax[row, 3 * col + 2].imshow(im.data[x[0]:x[-1] + 1, y[0]:y[-1] + 1] - flux[i] * z,
                                    origin='lower', vmin=-d_max, vmax=d_max, cmap='bwr',
                                    extent=[y[0] - 0.5, y[-1] + 0.5, x[0] - 0.5, x[-1] + 0.5])

        fig.colorbar(cm2, ax=ax[row, 3 * col:3 * col + 3], shrink=0.9, location="right")
        ax[row, 3 * col + 1].axes.xaxis.set_ticks([])
        ax[row, 3 * col + 1].axes.yaxis.set_ticks([])
        ax[row, 3 * col + 2].axes.xaxis.set_ticks([])
        ax[row, 3 * col + 2].axes.yaxis.set_ticks([])
        ax[row, 3 * col + 1].set_title(f"t = {15 * i}")
        ax[row, 3 * col + 0].set_title(f"image {im.f_name.split('.')[-2][-4:]}")

        if counter == images_per_page - 1 or i == len(images) - 1:
            plt.savefig(f"{root_out}_{m:04d}_{page:04d}.png")
            plt.close(fig)


def save_image_stamps(images: List[photometry.Image],
                      direct_images: Optional[List[np.ndarray]],
                      flux: np.ndarray,
                      pos: Tuple[float, float],
                      root_out: str,
                      m: int,
                      aperture_radius: int,
                      psf_grid: GriddedPSFModel,
                      offset: Tuple[int, int]) -> None:
    """Save FITS files of difference and direct image stamps."""

    for i, (im, direct_im) in enumerate(zip(images, direct_images or ["" for _ in images])):

        xgrid, ygrid = int(np.rint(pos[0] + im.dx_int + im.dx_sub)), int(np.rint(pos[1] + im.dy_int + im.dy_sub))
        x = np.arange(xgrid - aperture_radius, xgrid + aperture_radius + 1)
        y = np.arange(ygrid - aperture_radius, ygrid + aperture_radius + 1)

        z = evaluate_psf(pos, psf_grid, aperture_radius, offset, im)

        utils.write_as_fits(f"{root_out}_{m:04d}_{i:04d}_stamp_diff.fits",
                            im.data[x[0]:x[-1] + 1, y[0]:y[-1] + 1])
        utils.write_as_fits(f"{root_out}_{m:04d}_{i:04d}_stamp_pdiff.fits",
                            im.data[x[0]:x[-1] + 1, y[0]:y[-1] + 1] - flux[i] * z)

        if isinstance(direct_im, np.ndarray):
            utils.write_as_fits(f"{root_out}_{m:04d}_{i:04d}_stamp_im.fits",
                                direct_im[x[0]:x[-1] + 1, y[0]:y[-1] + 1])


def plot_and_fit_lightcurve(t: np.ndarray,
                            flux: np.ndarray,
                            err_flux: np.ndarray,
                            root_out: str,
                            m: int,
                            plot_aperture: bool,
                            plot_ulens: bool,
                            pixel_max_diff: np.ndarray,
                            pixel_max_direct: np.ndarray,
                            aperture_flux: Optional[np.ndarray] = None,
                            err_aperture_flux: Optional[np.ndarray] = None,
                            u0: Optional[float] = None,
                            f0: Optional[float] = None) -> None:
    """Plot lightcurve and optionally fit a microlensing model."""

    np.savetxt(f"{root_out}_{m:04d}.phot",
               np.vstack((t, flux, err_flux, aperture_flux or np.zeros_like(flux),
                          err_aperture_flux or np.zeros_like(flux), pixel_max_diff, pixel_max_direct)).T,
               fmt='%10.4f   %10.4f   %10.4f   %10.4f   %10.4f  %10.4f  %10.4f')

    fig, ax = plt.subplots(2, 1, figsize=(3.23, 3.07))
    ax[0].errorbar(t, flux, err_flux, fmt=".", c='b')
    imax = np.argmax(flux)
    ind_range = np.arange(max(0, imax - 10), min(len(t), imax + 11))

    if plot_aperture and aperture_flux is not None:
        ax[0].errorbar(t, aperture_flux, err_aperture_flux, fmt=".", c='c')

    if plot_ulens and u0 is not None and f0 is not None:
        try:
            params, cov = fit_ulens(t, flux, err_flux)
            tt = np.linspace(t[0], t[-1], 1001)
            flux_model = ulens_model2(tt, *params)
            ax[0].plot(tt, flux_model, 'r')
            tt_zoom = np.linspace(t[ind_range[0]], t[ind_range[-1]], 1001)
            ax[1].plot(tt_zoom, ulens_model2(tt_zoom, *params), 'r')
            model_f = ulens_model2(t, *params)
            magnified_points = np.where((1620 < t) & (t < 2700))[0]
            rms_scatter = np.nanstd(
                (flux[magnified_points] - model_f[magnified_points]) / (f0 + model_f[magnified_points]))
            rms_scatter_base = np.nanstd(flux[:67] / f0)
            np.savetxt(f"{root_out}_{m:04d}_ulens_rms.txt", np.atleast_1d(rms_scatter))
            np.savetxt(f"{root_out}_{m:04d}_base_rms.txt", np.atleast_1d(rms_scatter_base))
            np.savetxt(f"{root_out}_{m:04d}_ulens_fitparams.txt", params)
            np.savetxt(f"{root_out}_{m:04d}_ulens_fitparams_cov.txt", cov)
        except (RuntimeError, ValueError, TypeError):
            pass

    ax[0].tick_params(axis='y', which='both', direction='in', right=True)
    ax[0].tick_params(axis='x', which='both', direction='in', top=True)
    ax[0].set_xlabel('Time (min)')
    ax[0].set_ylabel('Flux')

    ax[1].errorbar(t[ind_range], flux[ind_range], err_flux[ind_range], fmt=".", c="b")
    if plot_aperture and aperture_flux is not None:
        ax[1].errorbar(t[ind_range], aperture_flux[ind_range], err_aperture_flux[ind_range], fmt=".", c="c")

    ax[1].tick_params(axis='y', which='both', direction='in', right=True)
    ax[1].tick_params(axis='x', which='both', direction='in', top=True)
    ax[1].set_xlabel('Time (min)')
    ax[1].set_ylabel('Flux')

    fig.tight_layout()
    plt.savefig(f"{root_out}_{m:04d}_lightcurve.png")
    plt.close(fig)


def phot_multiple(images: List[photometry.Image],
                  positions: np.ndarray,
                  psf_grid: GriddedPSFModel,
                  image_offset: Tuple[int, int] = (0, 0),
                  root_out: str = "var",
                  selection_threshold: float = 0.33,
                  position_convergence_size: int = 6,
                  aperture_radius: int = 5,
                  make_image_plots: bool = False,
                  plot_aperture_photometry: bool = False,
                  plot_ulens_model: bool = False,
                  make_stamps: bool = False,
                  direct_images: Optional[List[np.ndarray]] = None,
                  converge_positions: bool = True) -> None:
    """Fit PSFs to image stack at given positions."""

    print("Multiple image photometry ...")

    for m, pos in enumerate(positions):

        if photometry.position_out_of_bounds(pos, position_convergence_size, images[0].data.shape):
            continue

        print(f"position: {pos}, im_shape: {images[0].data.shape}")
        if os.path.exists(f"{root_out}_{m:04d}_lightcurve.png"):
            continue

        initial_pos = (int(pos[6]), int(pos[7]))
        try:
            x0, y0 = (initial_pos if not converge_positions else
                      optimize_initial_position(images, initial_pos, psf_grid, position_convergence_size, image_offset))
        except ValueError:
            x0, y0 = initial_pos

        flux, err_flux, base_flux, aperture_flux, err_aperture_flux, pixel_max_diff, pixel_max_direct = (
            compute_photometry(images, direct_images, (x0, y0), psf_grid, aperture_radius, image_offset)
        )

        if make_image_plots:
            plot_image_stamps(images, flux, (x0, y0), psf_grid, root_out, m, aperture_radius, image_offset)
        if make_stamps:
            save_image_stamps(images, direct_images, flux, (x0, y0), root_out, m, aperture_radius, psf_grid, image_offset)

        t = np.arange(len(images)) * 15
        plot_and_fit_lightcurve(t, flux, err_flux, root_out, m, plot_aperture_photometry, plot_ulens_model,
                                pixel_max_diff, pixel_max_direct,
                                aperture_flux=aperture_flux if plot_aperture_photometry else None,
                                err_aperture_flux=err_aperture_flux if plot_aperture_photometry else None,
                                u0=pos[3] if plot_ulens_model else None,
                                f0=10.0 ** (0.4 * (27.648 - pos[2])) if plot_ulens_model else None)


def process_image_section(config_data: dict, label: str, image_offset: (int, int) = (0, 0)) -> None:
    """Process one sub-image"""

    file_iteration_number = f"{config_data['difference_image_iterations']:02d}"

    output_dir = f"{config_data['output_dir']}{label}"

    files = [f"{output_dir}/{f}" for f in os.listdir(output_dir) if
             f"d_{file_iteration_number}_{config_data['data_root']}" in f and f.endswith(".fits")]
    files.sort()

    direct_files = [f.replace(f"d_{file_iteration_number}", f"a_00") for f in files]

    images = [photometry.Image(f) for f in files]

    direct_images = []
    for f_name in direct_files:
        with fits.open(f_name) as f:
            direct_images.append(f[0].data.T)

    # Fix saturation?
    saturation_counts = 2800
    for im, dim in zip(images, direct_images):
        im.inv_var[dim > saturation_counts] = 0.0

    positions = np.loadtxt(f"{output_dir}/positions_vars.txt")

    output_dir = f"{config_data['output_dir']}{label}/variables_injected_ar5"
    try:
        os.mkdir(output_dir)
    except FileExistsError:
        pass

    phot_multiple(images, positions, psf_grid, image_offset,
                  f"{output_dir}/variables_injected_d{file_iteration_number}",
                  position_convergence_size=4, aperture_radius=5, plot_ulens_model=True, make_image_plots=True,
                  make_stamps=True, direct_images=direct_images, converge_positions=True)


if __name__ == "__main__":

    #
    #  Check for required config fields
    #

    print(sys.argv)

    config_data = utils.read_config(f"{os.path.dirname(__file__)}/{sys.argv[1]}")

    required_fields = ["data_dir", "data_root", "output_dir", "input_xrange", "input_yrange"]
    for f in required_fields:
        if f not in config_data.keys():
            raise ValueError(f"Missing field {f} in configuration file {sys.argv[1]}.")

    if "expand_factor" not in config_data.keys():
        config_data["expand_factor"] = 1.2

    if "image_splits" not in config_data.keys():
        config_data["image_splits"] = 1

    if "difference_image_iterations" not in config_data.keys():
        config_data["difference_image_iterations"] = 5

    file_iteration_number = f"{config_data['difference_image_iterations']:02d}"

    PSF_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../PSFs'))
    PSF_file = "wfi_sca01_f146_fovp101_samp10_npsf9.fits"

    psf_grid = photometry.read_psf_grid(f"{PSF_dir}/{PSF_file}")

    #
    #   Set up image sections
    #

    section_size_x = (config_data["input_xrange"][1] - config_data["input_xrange"][0]) // config_data["image_splits"]
    section_size_y = (config_data["input_yrange"][1] - config_data["input_yrange"][0]) // config_data["image_splits"]

    x_ranges = []
    y_ranges = []
    labels = []
    for i in range(config_data["image_splits"]):
        for j in range(config_data["image_splits"]):
            x_ranges.append((config_data["input_xrange"][0] + i * section_size_x,
                             config_data["input_xrange"][0] + (i + 1) * section_size_x))
            y_ranges.append((config_data["input_yrange"][0] + j * section_size_y,
                             config_data["input_yrange"][0] + (j + 1) * section_size_y))
            labels.append(f"_{i}_{j}")

    #
    #   Process each image section
    #

    if MAX_PARALLEL_PROCESSES > 1:

        offsets = [(x[0], y[0]) for x, y in zip(x_ranges, y_ranges)]

        print('labels', labels)
        print('offsets', offsets)

        with Pool(np.min([config_data["image_splits"] ** 2, MAX_PARALLEL_PROCESSES])) as pool:
            pool.starmap(partial(process_image_section, config_data),
                         zip(labels, offsets))

    else:

        for x_range, y_range, label in zip(x_ranges, y_ranges, labels):
            process_image_section(config_data, label, image_offset=(x_range[0], y_range[0]))
