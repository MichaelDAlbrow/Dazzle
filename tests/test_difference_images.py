import sys
import os

# For parallel processing. Set this to 1 if you don't want parallel processing.
#MAX_PARALLEL_PROCESSES = 1
MAX_PARALLEL_PROCESSES = int(os.cpu_count() / 2)
# Override with the environment variable DAZZLE_PROCESSES, e.g. to limit memory use: each process holds
# one image section of every input image (roughly 50 bytes x section pixels x number of images).
MAX_PARALLEL_PROCESSES = max(1, int(os.environ.get("DAZZLE_PROCESSES", MAX_PARALLEL_PROCESSES)))

# solve_linear now spends its time inside multi-threaded BLAS. When several image sections are
# processed in parallel, give each worker process its share of the cores rather than letting every
# process start one BLAS thread per core. This must be done before numpy is imported.
_threads = str(max(1, os.cpu_count() // max(1, MAX_PARALLEL_PROCESSES)))
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, _threads)

import numpy as np
from multiprocessing import Pool
from functools import partial

#
# Uncomment for code profiling, and set MAX_PARALLEL_PROCESSES to 1
#
#import cProfile
#import pstats
#from pstats import SortKey
#import io

from context import dazzle, utils, image_io


def refine_iterations(config_data: dict) -> list[int]:
    """The iterations after which the dither offsets are refined (config "refine_offsets_after")."""
    n = int(config_data["difference_image_iterations"])
    it = config_data.get("refine_offsets_after", [k for k in (2, 4) if k < n])
    return sorted(int(k) for k in it if 0 <= int(k) < n)


def load_section(files: list[str], config_data: dict, core_xrange: tuple[int, int], core_yrange: tuple[int, int],
                 label: str) -> tuple:
    """
    Read the images for a section whose core (its tile of the detector) is core_x/yrange, with enough
    overlap with the neighbouring sections that the output range, which loses the range of the integer
    dither offsets (and one pixel more on each side for expand_factor > 1 and for offset refinement),
    still covers the whole core. Only the outer edges of the input range cannot be padded.

    The overlap is config "section_overlap" (pixels) if given, else found from the offsets: start with 8 and
    re-read with more if the dithers need it. Returns (images, offsets, input_xrange, input_yrange, safety).
    """
    full_x, full_y = config_data["input_xrange"], config_data["input_yrange"]
    margin = 1 if config_data["expand_factor"] > 1.0 else 0
    safety = 1 if refine_iterations(config_data) else 0
    fixed = config_data.get("section_overlap")
    pad = int(fixed) if fixed is not None else 8
    for attempt in range(3):
        in_x = (max(full_x[0], core_xrange[0] - pad), min(full_x[1], core_xrange[1] + pad))
        in_y = (max(full_y[0], core_yrange[0] - pad), min(full_y[1], core_yrange[1] + pad))
        images = [dazzle.Image(f, in_x, in_y, dq_bad_flags=config_data.get("dq_bad_flags")) for f in files]

        # Offset in pixels between each image and the first one
        offsets = np.zeros((len(images), 2))
        for k, im in enumerate(images):
            offsets[k, :] = im.compute_offset(images[0])

        # padding needed below and above the core on each axis
        need = max(-min(im.dx_int for im in images), -min(im.dy_int for im in images), 0) + margin + safety
        need = max(need, max(max(im.dx_int for im in images), max(im.dy_int for im in images), 0) + 1 + safety)
        short = [(core_xrange[0] - in_x[0] < need and in_x[0] > full_x[0]),
                 (in_x[1] - core_xrange[1] < need and in_x[1] < full_x[1]),
                 (core_yrange[0] - in_y[0] < need and in_y[0] > full_y[0]),
                 (in_y[1] - core_yrange[1] < need and in_y[1] < full_y[1])]
        if not any(short):
            break
        if fixed is not None:
            print(f"WARNING: {label}: section_overlap {fixed} is less than the {need} pixels the dithers need; "
                  f"pixels near the section edges will be lost")
            break
        pad = need + 2
        print(f"{label}: dithers need {need} pixels of overlap; re-reading with {pad}")
    return images, offsets, in_x, in_y, safety


def reduce_image_section(files: list[str], config_data: dict, core_xrange: tuple[int, int],
                         core_yrange: tuple[int, int], label: str) -> None:
    output_dir = f"{config_data['output_dir']}{label}"

    os.makedirs(output_dir, exist_ok=True)

    n_input_images = len(files)

    if "reference_stack_range" in config_data:
        reference_image_range = config_data["reference_stack_range"]
    else:
        reference_image_range = (0, n_input_images)

    # The images, read over the section's core plus an overlap with its neighbours, and their offsets
    images, offsets, input_xrange, input_yrange, safety = load_section(files, config_data, core_xrange,
                                                                       core_yrange, label)

    dazzle.plot_offsets(offsets, output_dir=output_dir)

    # Used by dazzle/var_photometry.py
    np.savetxt(f'{output_dir}/offsets.txt', offsets, fmt='%.6f')

    # Catalogue of the images for this section: names, times, dithers, ... and the WCS offsets
    # measured at the centre of the section. Rewritten at the end with the final offsets.
    write_section_catalogue(images, output_dir)

    expand_factor = config_data["expand_factor"]

    # With extended basis functions (expand_factor > 1) each reference pixel also uses the
    # neighbouring image pixels, so one more pixel of margin is needed on every side. (The original
    # had that margin on the upper side only, and read row/column -1 when the image with the most
    # negative integer offset also had a sub-pixel offset below 0.5 * expand_factor - 1.)
    # (safety: one more pixel on each side if the offsets are refined, as an integer offset can then change)
    margin = (1 if expand_factor > 1.0 else 0) + safety
    output_xrange = (int(-min(im.dx_int for im in images)) + margin,
                     images[0].data.shape[0] - int(max(im.dx_int for im in images)) - 1 - safety)
    output_yrange = (int(-min(im.dy_int for im in images)) + margin,
                     images[0].data.shape[1] - int(max(im.dy_int for im in images)) - 1 - safety)
    # (the core must be inside the output range, except at the outer edges of the input range)
    full_x, full_y = config_data["input_xrange"], config_data["input_yrange"]
    core_ok = ((input_xrange[0] + output_xrange[0] <= core_xrange[0] or input_xrange[0] == full_x[0])
               and (input_xrange[0] + output_xrange[1] >= core_xrange[1] or input_xrange[1] == full_x[1])
               and (input_yrange[0] + output_yrange[0] <= core_yrange[0] or input_yrange[0] == full_y[0])
               and (input_yrange[0] + output_yrange[1] >= core_yrange[1] or input_yrange[1] == full_y[1]))
    if not core_ok:
        print(f"WARNING: {label}: the output range does not cover the whole section core")

    # Section geometry, for the files written below (and for dazzle.epsf)
    geometry = {"DZSECX0": (int(input_xrange[0]), "detector x of the section's first pixel"),
                "DZSECY0": (int(input_yrange[0]), "detector y of the section's first pixel"),
                "DZXR0": (int(output_xrange[0]), "output x range (section pixels), start"),
                "DZXR1": (int(output_xrange[1]), "output x range (section pixels), end"),
                "DZYR0": (int(output_yrange[0]), "output y range (section pixels), start"),
                "DZYR1": (int(output_yrange[1]), "output y range (section pixels), end"),
                "DZCORX0": (int(core_xrange[0]), "core (own tile) x start, detector"),
                "DZCORX1": (int(core_xrange[1]), "core (own tile) x end, detector"),
                "DZCORY0": (int(core_yrange[0]), "core (own tile) y start, detector"),
                "DZCORY1": (int(core_yrange[1]), "core (own tile) y end, detector"),
                "OVERSAMP": (10, "oversampling factor"),
                "EXPANDF": (float(expand_factor), "basis-function expansion factor")}

    # Fraction of the input images with a usable pixel at each output pixel (low around saturated stars
    # and bad pixels). Used by dazzle.epsf to choose PSF stars.
    nx_out = output_xrange[1] - output_xrange[0]
    ny_out = output_yrange[1] - output_yrange[0]
    coverage = np.zeros((nx_out, ny_out), dtype=np.float32)
    for im in images:
        coverage += im.inv_var[output_xrange[0] + im.dx_int:output_xrange[1] + im.dx_int,
                               output_yrange[0] + im.dy_int:output_yrange[1] + im.dy_int] > 0
    utils.write_as_fits(f"{output_dir}/coverage.fits", coverage / len(images), dtype=np.float32,
                        supplementary_header=geometry)

    theta = None

    n_masked_pixels = 1

    extra = bool(config_data.get("write_extra_images", False))
    refine_after = refine_iterations(config_data)
    if refine_after:
        print(f"{label}: dither offsets refined after iteration(s) {[k + 1 for k in refine_after]}")

    for iteration in range(config_data["difference_image_iterations"] + 1):

        print(f"Iteration {iteration + 1} for {label}:")

        if n_masked_pixels > 0:

            # Compute the coefficients of the basis functions for each image pixel
            print(f"Computing coefficients for {label}")

            theta = dazzle.solve_linear(images, output_xrange, output_yrange,
                                        reference_image_range=reference_image_range, save=False,
                                        output_dir=output_dir, expand_factor=expand_factor, theta=theta)

            # Compute and save an oversampled image (only needed once the iterations have finished)
            write_difference_images = False
            if iteration == int(config_data["difference_image_iterations"]):
                print(f"Computing and writing oversampled image for {label}")
                z = dazzle.evaluate_bipolynomial_basis(theta, output_xrange, output_yrange, expand_factor=expand_factor)
                # The header records where the samples are: sample I is at detector
                # x = DZSECX0 + DZXR0 - 0.5 + I / OVERSAMP (reference-image frame), likewise y.
                utils.write_as_fits(f"{output_dir}/oversampled_{iteration:02d}.fits", z, dtype=np.float32,
                                    supplementary_header=geometry)
                del z
                write_difference_images = True

            # Difference images
            print(f"Making difference images for {label}")
            dazzle.make_difference_images(images, theta, output_xrange, output_yrange, output_dir=output_dir,
                                          iteration=iteration, expand_factor=expand_factor, write_debug_images=False,
                                          write_difference_images=write_difference_images,
                                          # (diagnostics nothing reads: section copies of the input images
                                          # a_/m_, outlier masks vm_ and normalised residuals e_)
                                          write_direct_images=extra and iteration == 0,
                                          write_residual_images=extra)

            if iteration in refine_after:
                # Refine the dither offsets against the current reference (with the outliers masked
                # in earlier iterations); the next iteration rebuilds the whole reference with them.
                delta = dazzle.refine_offsets(images)
                rms = np.sqrt(np.mean(np.sum(delta ** 2, axis=1)))
                print(f"Refined offsets for {label}: rms change {rms:.4f} px, max {np.abs(delta).max():.4f} px")
                n_masked_pixels = 1
            elif iteration > 0:
                # Mask high residual pixels
                print(f"Masking high residual pixels for {label}")
                mask_threshold = 4
                n_masked_pixels = dazzle.mask_difference_image_residuals(images, threshold=mask_threshold,
                                                                         output_dir=output_dir, iteration=iteration)

    write_section_catalogue(images, output_dir)


def write_section_catalogue(images: list, output_dir: str) -> None:
    """FITS table output_dir/image_catalogue.fits: one row per image, in processing (time) order, with the
    image metadata and its offset from the reference image: wcs_dx, wcs_dy from the WCS, and the offset in
    use (dx_int + dx_sub, which differs from wcs_dx only if refine_offsets has been run)."""
    image_io.write_image_catalogue(
        f"{output_dir}/image_catalogue.fits", [im.meta for im in images],
        extra_columns=dict(
            wcs_dx=[im.wcs_offset[0] for im in images], wcs_dy=[im.wcs_offset[1] for im in images],
            dx_int=[im.dx_int for im in images], dy_int=[im.dy_int for im in images],
            dx_sub=[im.dx_subpix for im in images], dy_sub=[im.dy_subpix for im in images],
            n_bad_pixels=[int(np.count_nonzero(im.inv_var == 0)) for im in images]))


if __name__ == "__main__":

    #
    # Uncomment for code profiling
    #
    #pr = cProfile.Profile()
    #pr.enable()

    #
    #  Configuration
    #

    print(sys.argv)

    config_data = utils.read_config(utils.find_config(sys.argv[1], __file__))

    # (read_config checks for the required fields)

    if "expand_factor" not in config_data.keys():
        config_data["expand_factor"] = 1.2

    if "image_splits" not in config_data.keys():
        config_data["image_splits"] = 1

    if "difference_image_iterations" not in config_data.keys():
        config_data["difference_image_iterations"] = 5

    #
    #  Set up data
    #

    # From the file named by "image_list" (in the order listed) if the configuration gives one,
    # otherwise every .fits file in "data_dir" whose name contains "data_root", sorted by name.
    files = utils.input_image_files(config_data)

    print(f"{len(files)} input images" + (f" from {config_data['image_list']}" if "image_list" in config_data else "") + ":")
    for f in files:
        print(f"  {f}")

    # Catalogue of all the input images (names, times, filters, visits, dither patterns, ...), written
    # before any processing so that it can be checked. Only metadata is read here.
    metas = [image_io.read_image_metadata(f) for f in files]
    catalogue = image_io.write_image_catalogue(f"{config_data['output_dir']}/image_catalogue.fits", metas)
    print(f"Image catalogue written to {config_data['output_dir']}/image_catalogue.fits")
    for key in ("filter", "detector"):
        values = sorted(set(catalogue[key]) - {""})
        if len(values) > 1:
            print(f"WARNING: the images have more than one {key}: {values}. Dazzle assumes one {key} per run.")
    warning = image_io.check_time_order(metas)
    if warning:
        print(f"WARNING: {warning}")
    if np.all(np.isfinite(catalogue["mjd_mid"])):
        span = (catalogue["mjd_mid"][-1] - catalogue["mjd_mid"][0]) * 24
        print(f"Times: MJD {catalogue['mjd_mid'][0]:.5f} to {catalogue['mjd_mid'][-1]:.5f} ({span:.2f} hours)")
    else:
        print("No exposure times found in the image headers.")

    #
    #   Set up image sections
    #

    # Each section is processed over its tile (core) of the input range plus an overlap with its neighbours
    # (see load_section), so that no pixels are lost at the joins.
    section_size_x = (config_data["input_xrange"][1] - config_data["input_xrange"][0]) // config_data["image_splits"]
    section_size_y = (config_data["input_yrange"][1] - config_data["input_yrange"][0]) // config_data["image_splits"]

    x_ranges = []
    y_ranges = []
    labels = []
    for i in range(config_data["image_splits"]):
        for j in range(config_data["image_splits"]):
            # (the last tile on each axis takes any remainder)
            last = config_data["image_splits"] - 1
            x_ranges.append((config_data["input_xrange"][0] + i * section_size_x,
                             config_data["input_xrange"][1] if i == last else
                             config_data["input_xrange"][0] + (i + 1) * section_size_x))
            y_ranges.append((config_data["input_yrange"][0] + j * section_size_y,
                             config_data["input_yrange"][1] if j == last else
                             config_data["input_yrange"][0] + (j + 1) * section_size_y))
            labels.append(f"_{i}_{j}")

    #
    #   Process each image section
    #

    if MAX_PARALLEL_PROCESSES > 1:

        with Pool(MAX_PARALLEL_PROCESSES) as pool:
            pool.starmap(partial(reduce_image_section, files, config_data),
                         zip(x_ranges, y_ranges, labels))

    else:

        for x_range, y_range, label in zip(x_ranges, y_ranges, labels):
            reduce_image_section(files, config_data, x_range, y_range, label)

    #
    # Uncomment for code profiling
    #
    # pr.disable()
    #
    # s = io.StringIO()
    # sortby = SortKey.CUMULATIVE
    # ps = pstats.Stats(pr, stream=s).sort_stats(sortby)
    # ps.print_stats()
    # print(s.getvalue())
