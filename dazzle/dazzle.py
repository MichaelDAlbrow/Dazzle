#
#  Dazzle
#
#   Construct an oversampled representation of an image from dithered undersampled images
#   using forward modelling.
#
#   This is an optimised refactoring of the original module. The public function names and
#   signatures are unchanged, so the scripts in tests/ run as before. See review/review.tex
#   for a description of what changed and why. In short:
#
#     * solve_linear        : per-pixel Python loop  ->  chunked, batched BLAS/LAPACK
#                             (one GEMM builds every pixel's normal matrix), no (nx, ny, 6n) arrays.
#     * evaluate_bipolynomial_basis, make_difference_images : loops/einsum -> tensordot / GEMM.
#     * design/data/inverse-variance stacking logic defined once (_stack_rows).
#     * bug fixes: grad_legendre order 5, chain-rule factor 1/f in dR/dx, refine_offsets not
#       forcing a rebuild, refine_offsets ignoring the outlier mask, x_range/y_range swap in Image.
#

import os
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from scipy.ndimage import minimum_filter, binary_dilation

from .utils import write_as_fits, output_name
from . import image_io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

__author__ = "Michael Albrow"

POLY_ORDER = 5  # i.e. 5 coefficients

# Number of reference-grid pixels whose normal equations are assembled and solved in one batch.
# Peak extra memory is about CHUNK_PIXELS * (n_rows + 2 * POLY_ORDER**4) * 8 bytes, i.e. ~30 MB
# for the default with 192 images.
CHUNK_PIXELS = 2048

# Data type used for image products written to disk. The input Roman L2 images are float32, so
# nothing is lost; set to np.float64 to reproduce the file format of the original code.
OUTPUT_DTYPE = np.float32

# In-memory type of the image arrays (data, sigma, inverse variance, model, difference).
# float32 is what the original code used implicitly (it kept the FITS arrays as they were read);
# all linear algebra is done in float64 regardless.
IMAGE_DTYPE = np.float32


class Image:

    def __init__(self, f_name: str, x_range: tuple = None, y_range: tuple = None, debug: bool = False,
                 mask_negative: bool = True, dq_bad_flags=None) -> None:
        """
        One input image (FITS simulation or Roman WFI Level-2 ASDF), or a section of it.

        Arrays are stored transposed with respect to the FITS/numpy convention, i.e. indexed [x, y].

        x_range and y_range select detector x (FITS NAXIS1, the second numpy axis) and detector y.

        mask_negative reproduces the original behaviour of giving zero weight to negative pixels.
        Note that this truncates the noise distribution wherever the background is within a few
        sigma of zero, and so biases the reference image upwards there.

        dq_bad_flags: for ASDF input, the Roman DQ flags (names or bits) that make a pixel unusable;
        default image_io.DEFAULT_DQ_BAD_FLAGS.

        self.meta holds the image's metadata: name, file, format, mjd_start / mjd_mid / mjd_end (UTC),
        exptime, filter, detector, visit and dither identifiers, ... (see image_io).
        """

        if f_name is None:
            raise ValueError("File name must be provided")

        self.f_name = f_name

        if debug:
            print(f"Reading {f_name}")

        r = image_io.read_input_image(f_name, x_range, y_range, dq_bad_flags=dq_bad_flags, dtype=IMAGE_DTYPE)
        x_range, y_range = r["x_range"], r["y_range"]
        self.wcs = r["wcs"]
        self.meta = r["meta"]
        self.format = self.meta["format"]
        self.detector_shape = r["shape"]  # (ny, nx) of the whole detector

        # C-contiguous copies indexed [x, y]
        self.data = np.ascontiguousarray(r["data"].T)
        self.sigma = np.ascontiguousarray(r["sigma"].T)
        del r

        self.mask = np.ones(self.data.shape, dtype=bool)
        if mask_negative:
            self.mask[self.data < 0] = 0
        self.vmask = np.ones(self.data.shape, dtype=bool)

        with np.errstate(divide="ignore", invalid="ignore"):
            self.inv_var = (self.mask / self.sigma ** 2).astype(IMAGE_DTYPE)
        # NaN or infinite sigma (saturated / bad pixels), zero sigma, and non-finite data get zero weight
        bad = ~np.isfinite(self.inv_var) | ~np.isfinite(self.data)
        self.inv_var[bad] = 0.0
        self.data[~np.isfinite(self.data)] = 0.0

        self.x_range = x_range
        self.y_range = y_range
        self.x = np.arange(x_range[0], x_range[1])
        self.y = np.arange(y_range[0], y_range[1])

        self.model = None
        self.noise = None
        self.vmask_delta = None
        self.difference = None
        self.dRdx = None
        self.dRdy = None

        self.dy_subpix = None
        self.dx_subpix = None
        self.dy_int = None
        self.dx_int = None

    @property
    def mjd(self) -> float:
        """Mid-exposure time (MJD, UTC); NaN if unknown."""
        return self.meta.get("mjd_mid", np.nan)

    def compute_offset(self, ref_im: 'Image', at: tuple = None, debug: bool = False) -> np.ndarray:
        """
        Compute the integer and subpixel offsets from the reference image using the WCS:
        a source at pixel p of the reference image is at p + (dx, dy) in this image.

        The offset is evaluated at detector pixel `at` (0-based x, y), by default the centre of this
        image's section. With real optics the offset between two dithered images varies slightly across
        the detector, so evaluating it where the section is gives the best single translation for it.
        (The original evaluated it at pixel (1, 1), which is equivalent for translation-only WCSs.)
        """

        if at is None:
            at = (0.5 * (self.x_range[0] + self.x_range[1] - 1), 0.5 * (self.y_range[0] + self.y_range[1] - 1))
        x1, y1 = float(at[0]), float(at[1])
        ra, dec = image_io.pixel_to_sky(self.wcs, x1, y1)
        x2, y2 = image_io.sky_to_pixel(ref_im.wcs, ra, dec)
        if not (np.isfinite(x2) and np.isfinite(y2)):
            raise ValueError(f"Could not map pixel ({x1}, {y1}) of {self.f_name} onto {ref_im.f_name} with the WCS.")
        dx = x1 - x2
        dy = y1 - y2

        self.dx_int = int(np.rint(dx))
        self.dy_int = int(np.rint(dy))
        self.dx_subpix = (dx - self.dx_int)
        self.dy_subpix = (dy - self.dy_int)
        self.wcs_offset = (dx, dy)

        if debug:
            print(self.f_name, dx, dy)

        return np.array([dx, dy])


def basis_function(x: float | np.ndarray, order: int) -> float | np.ndarray:
    return legendre(x, order)


def grad_basis_function(x: np.ndarray, order: int) -> float | np.ndarray:
    return grad_legendre(x, order)


def legendre(x: float | np.ndarray, order: int) -> float | np.ndarray:
    """
    Shifted legendre functions of given order evaluated at x.
   """

    x = x + 0.5

    match order:
        case 0:
            return x * 0.0 + 1.0
        case 1:
            return 2.0 * x - 1.0
        case 2:
            return 6.0 * x ** 2 - 6.0 * x + 1.0
        case 3:
            return 20.0 * x ** 3 - 30.0 * x ** 2 + 12.0 * x - 1.0
        case 4:
            return 70.0 * x ** 4 - 140.0 * x ** 3 + 90.0 * x ** 2 - 20.0 * x + 1.0
        case 5:
            return 252.0 * x ** 5 - 630.0 * x ** 4 + 560.0 * x ** 3 - 210.0 * x ** 2 + 30.0 * x - 1.0

    raise ValueError("Order must be an integer between 0 and 5.")


def grad_legendre(x: float | np.ndarray, order: int) -> float | np.ndarray:
    """
    Gradient of shifted legendre functions of given order evaluated at x.
    """

    x = x + 0.5

    match order:
        case 0:
            return x * 0.0
        case 1:
            return x * 0.0 + 2.0
        case 2:
            return 12.0 * x - 6.0
        case 3:
            return 60.0 * x ** 2 - 60.0 * x + 12.0
        case 4:
            return 280.0 * x ** 3 - 420.0 * x ** 2 + 180.0 * x - 20.0
        case 5:
            # The original had -4200 * x here (unused while POLY_ORDER <= 5).
            return 1260.0 * x ** 4 - 2520.0 * x ** 3 + 1680.0 * x ** 2 - 420.0 * x + 30.0

    raise ValueError("Order must be an integer between 0 and 5.")


def omoms(x: float | np.ndarray, order: int) -> float | np.ndarray:
    """Cubic O-MOMS polynomials of given order evaluated at x."""

    x = 3 * x + 0.5

    match order:
        case 0:
            return 4.0 / 21.0 + (-11.0 / 21.0 + (0.5 - x / 6.0) * x) * x
        case 1:
            return 13.0 / 21.0 + (1.0 / 14.0 + (-1.0 + x / 2.0) * x) * x
        case 2:
            return 4.0 / 21.0 + (3.0 / 7.0 + (0.5 - x / 2.0) * x) * x
        case 3:
            return (1.0 / 42.0 + x * x / 6.0) * x

    raise ValueError("Order must be an integer between 0 and 3.")


def grad_omoms(x: float | np.ndarray, order: int) -> float | np.ndarray:
    """Derivatives of cubic O-MOMS polynomials of given order evaluated at x."""

    x = 3 * x + 0.5

    match order:
        case 0:
            return -11.0 / 21.0 + (1.0 - x / 2.0) * x
        case 1:
            return 1.0 / 14.0 + (-2.0 + 1.5 * x) * x
        case 2:
            return 3.0 / 7.0 + (1.0 - 1.5 * x) * x
        case 3:
            return 1.0 / 42.0 + x * x / 2.0

    raise ValueError("Order must be an integer between 0 and 3.")


def _basis_matrix(x: float | np.ndarray, grad: bool = False) -> np.ndarray:
    """Basis functions (or their derivatives) of orders 0..POLY_ORDER-1 at x. Shape (len(x), POLY_ORDER)."""

    x = np.atleast_1d(np.asarray(x, dtype=float))
    fn = grad_basis_function if grad else basis_function
    return np.stack([fn(x, order) * np.ones_like(x) for order in range(POLY_ORDER)], axis=-1)


def _stack_rows(images: list[Image], expand_factor: float = 1.0, include_diagonal: bool = False) -> tuple:
    """
    Enumerate the measurements ("rows") that constrain a single reference-grid pixel.

    Every image contributes the pixel that the reference pixel maps onto. If the basis functions are
    extended beyond the pixel boundary (expand_factor > 1), an image also contributes a neighbouring
    pixel whenever that neighbour's sample point falls inside the extended domain.

    This is the single definition of the logic that the original code repeated in design_matrix,
    data_matrix and inverse_variance_matrix. The row order is the same as in the original.

    Returns (k, sx, sy, ux, uy):
        k       index into images
        sx, sy  integer pixel shift (0 or +/-1) of the contributing image pixel
        ux, uy  sub-pixel coordinate of that sample relative to the reference pixel centre
    """

    lo = 0.5 * expand_factor - 1.0
    hi = -lo

    k_idx, sx, sy, ux, uy = [], [], [], [], []

    def add(k, i, j, u, v):
        k_idx.append(k)
        sx.append(i)
        sy.append(j)
        ux.append(u)
        uy.append(v)

    for k, im in enumerate(images):
        dx, dy = im.dx_subpix, im.dy_subpix
        add(k, 0, 0, dx, dy)
        if dx < lo:
            add(k, -1, 0, dx + 1.0, dy)
        if dx > hi:
            add(k, 1, 0, dx - 1.0, dy)
        if dy < lo:
            add(k, 0, -1, dx, dy + 1.0)
        if dy > hi:
            add(k, 0, 1, dx, dy - 1.0)
        if include_diagonal:
            # Samples in the corners of the extended domain (omitted by the original algorithm).
            for i, cx in ((-1, dx < lo), (1, dx > hi)):
                for j, cy in ((-1, dy < lo), (1, dy > hi)):
                    if cx and cy:
                        add(k, i, j, dx - i, dy - j)

    return (np.array(k_idx, dtype=int), np.array(sx, dtype=int), np.array(sy, dtype=int),
            np.array(ux, dtype=float), np.array(uy, dtype=float))


def _design_from_coords(ux: np.ndarray, uy: np.ndarray, expand_factor: float) -> np.ndarray:
    xp = _basis_matrix(ux / expand_factor)
    yp = _basis_matrix(uy / expand_factor)
    return (xp[:, :, None] * yp[:, None, :]).reshape(len(ux), POLY_ORDER ** 2)


def data_matrix(images: list[Image], xrange: (int, int), yrange: (int, int), expand_factor: float = 1.0) -> np.ndarray:
    """Compute the vector of all image data values for pixels i, j.
    Retained for compatibility; solve_linear no longer builds this (large) array."""

    k_idx, sx, sy, _, _ = _stack_rows(images, expand_factor)
    nx = xrange[1] - xrange[0]
    ny = yrange[1] - yrange[0]
    z = np.empty((nx, ny, len(k_idx)))
    for r, (k, i, j) in enumerate(zip(k_idx, sx, sy)):
        im = images[k]
        i0 = im.dx_int + xrange[0] + i
        j0 = im.dy_int + yrange[0] + j
        z[:, :, r] = im.data[i0:i0 + nx, j0:j0 + ny]
    return z


def inverse_variance_matrix(images: list[Image], xrange: (int, int), yrange: (int, int),
                            expand_factor: float = 1.0) -> np.ndarray:
    """Compute the inverse variance vector for all image pixels.
    Retained for compatibility; solve_linear no longer builds this (large) array."""

    k_idx, sx, sy, _, _ = _stack_rows(images, expand_factor)
    nx = xrange[1] - xrange[0]
    ny = yrange[1] - yrange[0]
    c = np.empty((nx, ny, len(k_idx)))
    for r, (k, i, j) in enumerate(zip(k_idx, sx, sy)):
        im = images[k]
        i0 = im.dx_int + xrange[0] + i
        j0 = im.dy_int + yrange[0] + j
        c[:, :, r] = im.inv_var[i0:i0 + nx, j0:j0 + ny] * im.vmask[i0:i0 + nx, j0:j0 + ny]
    return c


def design_matrix(images: list[Image], expand_factor: float = 1.0) -> np.ndarray:
    """Compute the design matrix for bi-poly basis functions, given a list of images with
    pixel offsets from a reference."""

    _, _, _, ux, uy = _stack_rows(images, expand_factor)
    return _design_from_coords(ux, uy, expand_factor)


def _check_ranges(images: list[Image], xrange: tuple, yrange: tuple, k_idx, sx, sy) -> None:
    """Make sure every pixel that will be read lies inside its image (the original silently
    wrapped to the far edge, or failed with a broadcasting error, when it did not)."""

    for k, i, j in zip(k_idx, sx, sy):
        im = images[k]
        if (im.dx_int + xrange[0] + i < 0 or im.dx_int + xrange[1] + i > im.data.shape[0] or
                im.dy_int + yrange[0] + j < 0 or im.dy_int + yrange[1] + j > im.data.shape[1]):
            raise ValueError(
                f"Output range x={tuple(xrange)}, y={tuple(yrange)} reaches outside image {im.f_name} "
                f"(integer offset {im.dx_int}, {im.dy_int}, neighbour shift {i}, {j}). "
                "Shrink the output range by one pixel on that side.")


def solve_linear(images: list[Image], xrange: tuple, yrange: tuple, reference_image_range: tuple = None,
                 expand_factor: float = 1.0, save: bool = True, output_dir: str = "tests",
                 output_file: str = "coefficients.fits", theta: np.ndarray = None,
                 include_diagonal: bool = False, chunk_pixels: int = None, min_rows: int = None) -> np.ndarray:
    """
    For each pixel, set up and solve the system of linear equations to compute the basis coefficients.

    The normal equations for pixel p are  (X^T W_p X) theta_p = X^T W_p z_p  with X common to all pixels.
    Because X is common,
        vec(X^T W_p X) = W[p, :] @ Q,      Q[r, :] = unique entries of outer(X[r], X[r]),
    so the normal matrices of a whole batch of pixels are a single matrix product, and the batch is
    then solved with one LAPACK call. Results agree with the per-pixel loop to rounding error.

    If theta is given, only pixels whose outlier mask changed (or whose neighbours' did) since the
    last call are re-solved, and theta is updated in place.

    min_rows : a pixel is only solved if at least this many measurements have non-zero weight
        (default POLY_ORDER**2, the number of coefficients, as in the original). Pixels with few
        valid measurements, i.e. those beside saturated stars, have normal matrices with condition
        numbers of 1e10 or more and coefficients that are essentially noise; a value of 2 to 3 times
        POLY_ORDER**2 leaves those pixels at zero (or at their previous value) instead.

    include_diagonal : also use the diagonal-neighbour samples that fall inside the extended
        basis-function domain (see _stack_rows).
    """

    if reference_image_range is not None:
        ref_images = images[reference_image_range[0]:reference_image_range[1]]
    else:
        ref_images = images

    nx = xrange[1] - xrange[0]
    ny = yrange[1] - yrange[0]
    P2 = POLY_ORDER ** 2

    k_idx, sx, sy, ux, uy = _stack_rows(ref_images, expand_factor, include_diagonal)
    _check_ranges(ref_images, xrange, yrange, k_idx, sx, sy)
    X = _design_from_coords(ux, uy, expand_factor)
    n_rows = X.shape[0]

    # Unique (upper-triangle) products of the design-matrix columns, and the map back to a full matrix
    iu, ju = np.triu_indices(P2)
    Q = np.ascontiguousarray(X[:, iu] * X[:, ju])
    full_map = np.empty((P2, P2), dtype=int)
    full_map[iu, ju] = np.arange(len(iu))
    full_map[ju, iu] = np.arange(len(iu))
    full_map = full_map.ravel()

    #
    # Which pixels need to be (re)computed?
    #
    if theta is None or any(im.vmask_delta is None for im in ref_images):
        compute_mask = np.ones((nx, ny), dtype=bool)
        if theta is None:
            theta = np.zeros((nx, ny, POLY_ORDER, POLY_ORDER))
    else:
        # A reference pixel depends on the image pixel it maps onto and (for expand_factor > 1)
        # on that pixel's four neighbours.
        compute_mask = np.zeros((nx, ny), dtype=bool)
        for im in ref_images:
            if not im.vmask_delta.any():
                continue
            changed = binary_dilation(im.vmask_delta) if expand_factor > 1.0 else im.vmask_delta
            i0 = im.dx_int + xrange[0]
            j0 = im.dy_int + yrange[0]
            compute_mask |= changed[i0:i0 + nx, j0:j0 + ny]

    result = theta
    result_flat = result.reshape(nx * ny, P2)  # view

    pix = np.flatnonzero(compute_mask)

    if len(pix) > 0:

        # Per-image weights (inverse variance times outlier mask) and data, as flat views.
        # All images must have the same shape for the flat-index arithmetic below.
        shape = ref_images[0].data.shape
        if any(im.data.shape != shape for im in ref_images):
            raise ValueError("All images must have the same shape.")
        w_flat = [np.ravel(im.inv_var * im.vmask) for im in ref_images]
        d_flat = [np.ravel(im.data) for im in ref_images]

        # Flat-index offset of each row's source pixel relative to the reference pixel
        row_offset = np.array([(ref_images[k].dx_int + xrange[0] + i) * shape[1] +
                               (ref_images[k].dy_int + yrange[0] + j) for k, i, j in zip(k_idx, sx, sy)])

        if chunk_pixels is None:
            chunk_pixels = CHUNK_PIXELS

        W = np.empty((n_rows, chunk_pixels))
        WZ = np.empty((n_rows, chunk_pixels))
        cast = dict(mode="clip") if w_flat[0].dtype == W.dtype else None

        for start in range(0, len(pix), chunk_pixels):

            p = pix[start:start + chunk_pixels]
            n = len(p)
            base = (p // ny) * shape[1] + (p % ny)

            Wc = W[:, :n]
            WZc = WZ[:, :n]
            for r in range(n_rows):
                idx = base + row_offset[r]
                if cast is not None:
                    np.take(w_flat[k_idx[r]], idx, out=Wc[r], **cast)
                    np.take(d_flat[k_idx[r]], idx, out=WZc[r], **cast)
                else:
                    Wc[r] = w_flat[k_idx[r]][idx]
                    WZc[r] = d_flat[k_idx[r]][idx]
            WZc *= Wc

            # Pixels with fewer contributing measurements than coefficients are left untouched
            solvable = np.count_nonzero(Wc, axis=0) >= (P2 if min_rows is None else max(P2, min_rows))
            if not solvable.all():
                Wc = Wc[:, solvable]
                WZc = WZc[:, solvable]
                p = p[solvable]
                if len(p) == 0:
                    continue

            # np.take returns a C-contiguous array (plain fancy indexing does not, which makes the
            # LAPACK gufunc below more than twice as slow)
            A = np.take(Wc.T @ Q, full_map, axis=1).reshape(len(p), P2, P2)
            b = WZc.T @ X

            try:
                result_flat[p] = np.linalg.solve(A, b[:, :, None])[:, :, 0]
            except np.linalg.LinAlgError:
                # At least one singular system in the batch: fall back to solving one at a time.
                for q in range(len(p)):
                    try:
                        result_flat[p[q]] = np.linalg.solve(A[q], b[q])
                    except np.linalg.LinAlgError:
                        continue

    if save:
        write_as_fits(f"{output_dir}/{output_file}", result)

    return result


def evaluate_bipolynomial_basis(theta, xrange: tuple, yrange: tuple, oversample_ratio=10,
                                expand_factor: float = 1.0) -> np.ndarray:
    """Evaluate the bi-polynomial basis function with coefficients theta over xrange, yrange."""

    nx = xrange[1] - xrange[0]
    ny = yrange[1] - yrange[0]

    u = np.linspace(0.5, -0.5, oversample_ratio + 1)[:-1] / expand_factor
    bp = _basis_matrix(u)  # (oversample_ratio, POLY_ORDER)

    # z[i, s, j, r] = sum_ml theta[i, j, m, l] bp[s, m] bp[r, l]
    z = np.tensordot(theta, bp, axes=([3], [1]))  # (nx, ny, m, r)
    z = np.tensordot(z, bp, axes=([2], [1]))  # (nx, ny, r, s)
    z = z.transpose(0, 3, 1, 2)

    return np.ascontiguousarray(z).reshape(nx * oversample_ratio, ny * oversample_ratio)


def make_difference_images(images: list[Image], theta: np.ndarray, xrange: tuple, yrange: tuple,
                           output_dir: str = "Results", iteration: int = 0, expand_factor: float = 1.0,
                           write_debug_images: bool = False, write_difference_images: bool = True,
                           write_direct_images: bool = False, write_residual_images: bool = False) -> None:
    """
    Construct and save difference images.

    im.dRdx and im.dRdy are the derivatives of the model with respect to the image's sub-pixel
    offset (dx_subpix, dy_subpix), in units of flux per pixel. (The original omitted the factor
    1 / expand_factor from the chain rule, so refine_offsets under-corrected by that factor.)
    """

    os.makedirs(output_dir, exist_ok=True)

    nx = xrange[1] - xrange[0]
    ny = yrange[1] - yrange[0]
    theta_flat = np.ascontiguousarray(theta).reshape(nx * ny, POLY_ORDER ** 2)

    for im in images:

        xp = _basis_matrix(im.dx_subpix / expand_factor)[0]
        yp = _basis_matrix(im.dy_subpix / expand_factor)[0]
        xp_grad = _basis_matrix(im.dx_subpix / expand_factor, grad=True)[0] / expand_factor
        yp_grad = _basis_matrix(im.dy_subpix / expand_factor, grad=True)[0] / expand_factor

        # Columns: model, d(model)/dx, d(model)/dy.  One matrix product for all three.
        B = np.stack([np.outer(xp, yp).ravel(), np.outer(xp_grad, yp).ravel(), np.outer(xp, yp_grad).ravel()], axis=1)
        M = (theta_flat @ B).reshape(nx, ny, 3)

        section = (slice(xrange[0] + im.dx_int, xrange[1] + im.dx_int),
                   slice(yrange[0] + im.dy_int, yrange[1] + im.dy_int))

        im.model = np.zeros_like(im.data)
        im.dRdx = np.zeros_like(im.data)
        im.dRdy = np.zeros_like(im.data)

        im.model[section] = M[:, :, 0]
        im.dRdx[section] = M[:, :, 1]
        im.dRdy[section] = M[:, :, 2]

        # Update mask to include edge pixels
        im.mask[:xrange[0] + 2, :] = 0
        im.mask[xrange[1] - 3:, :] = 0
        im.mask[:, :yrange[0] + 2] = 0
        im.mask[:, yrange[1] - 3:] = 0

        # difference image
        r = im.data - im.model
        r[np.isnan(r)] = 0.0
        im.difference = r

        base = output_name(im.f_name)  # always .fits

        if write_difference_images or write_debug_images:
            write_as_fits(f"{output_dir}/d_{iteration:02d}_{base}", im.difference,
                          supplementary_data={"INV_VAR": im.inv_var},
                          supplementary_header={"DX_INT": im.dx_int, "DY_INT": im.dy_int,
                                                "DX_SUB": im.dx_subpix, "DY_SUB": im.dy_subpix,
                                                **image_io.header_cards(getattr(im, "meta", {}))},
                          dtype=OUTPUT_DTYPE)
        # Diagnostics, not read by any Dazzle script: the outlier mask (vm_) and the residuals in units of
        # their uncertainty (e_)
        if (write_difference_images and write_residual_images) or write_debug_images:
            write_as_fits(f"{output_dir}/vm_{iteration:02d}_{base}", im.vmask, dtype=np.uint8)
            with np.errstate(divide="ignore", invalid="ignore"):
                r = im.mask * r / im.sigma
            r[~np.isfinite(r)] = 0.0
            write_as_fits(f"{output_dir}/e_{iteration:02d}_{base}", r, dtype=OUTPUT_DTYPE)

        if iteration == 0 and write_direct_images:
            write_as_fits(f"{output_dir}/a_{iteration:02d}_{base}", im.data, dtype=OUTPUT_DTYPE)
            write_as_fits(f"{output_dir}/m_{iteration:02d}_{base}", im.mask, dtype=np.uint8)

        if write_debug_images:
            write_as_fits(f"{output_dir}/z_{iteration:02d}_{base}", im.model, dtype=OUTPUT_DTYPE)
            write_as_fits(f"{output_dir}/r_{iteration:02d}_{base}", r, dtype=OUTPUT_DTYPE)
            write_as_fits(f"{output_dir}/m_{iteration:02d}_{base}", im.mask, dtype=np.uint8)


def mask_difference_image_residuals(images: list[Image], threshold: float = 3.0, iteration: int = 0,
                                    mask_only_positive: bool = True, output_dir: str = "Results") -> int:
    """Create a mask to flag high difference image residuals."""

    new_pixels_masked = 0

    for im in images:

        last_vmask = np.ones(im.data.shape, dtype=bool) if im.vmask is None else im.vmask

        # Comparisons with NaN sigma are False, i.e. such pixels stay unmasked here
        # (they already have zero inverse variance).
        with np.errstate(invalid="ignore"):
            if mask_only_positive:
                im.vmask = ~(im.difference > threshold * im.sigma)
            else:
                im.vmask = ~(np.abs(im.difference) > threshold * im.sigma)

        im.vmask_delta = np.logical_xor(im.vmask, last_vmask)

        new_pixels_masked += int(np.count_nonzero(im.vmask_delta))

    print(f"{new_pixels_masked} new pixels masked or unmasked for iteration {iteration:02d}.")

    return new_pixels_masked


def refine_offsets(images: list[Image], use_vmask: bool = True, keep_mean: bool = True,
                   max_step: float = 0.5) -> np.ndarray:
    """
    Computes changes to the offsets defined for each image from the astrometric reference.

    Returns the array of (beta, gamma) of Eq. 15 of the paper *as subtracted from* the stored
    offsets, i.e. on return im.dx_subpix has been decreased by delta_xy[k, 0].

    Differences from the original:
      * pixels flagged as outliers (cosmic rays, variables) are excluded (use_vmask);
      * im.vmask_delta is set to None, which makes the next solve_linear call rebuild the whole
        reference image (the original set an all-False array, which rebuilt nothing);
      * an image with no usable gradient information is skipped instead of raising LinAlgError;
      * keep_mean: the mean correction over the images is removed, so that the frame of the reference
        image stays the one given by the WCS (a common shift of all the images is degenerate with a shift
        of the reference, and would otherwise move the output grid);
      * corrections larger than max_step pixels (from images with little signal) are not applied.
    """

    delta_xy = np.full((len(images), 2), np.nan)

    A = np.zeros((2, 2))
    b = np.zeros(2)

    for k, im in enumerate(images):

        # im.inv_var is already set to zero for saturated pixels.
        # For this function we don't want to count adjacent pixels.

        w = im.inv_var * im.vmask if use_vmask else im.inv_var
        iv = minimum_filter(w, size=5, mode="constant", cval=0.0)

        gx = im.dRdx * iv
        gy = im.dRdy * iv

        A[0, 0] = np.vdot(gx, im.dRdx)
        A[0, 1] = np.vdot(gx, im.dRdy)
        A[1, 1] = np.vdot(gy, im.dRdy)
        A[1, 0] = A[0, 1]

        b[0] = -np.vdot(gx, im.difference)
        b[1] = -np.vdot(gy, im.difference)

        try:
            delta_xy[k, :] = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            continue

    good = np.all(np.isfinite(delta_xy), axis=1) & np.all(np.abs(delta_xy) <= max_step, axis=1)
    if keep_mean and good.any():
        delta_xy -= np.mean(delta_xy[good], axis=0)
    delta_xy[~good] = 0.0

    for k, im in enumerate(images):

        if not good[k]:
            continue

        im.dx_subpix -= delta_xy[k, 0]
        im.dy_subpix -= delta_xy[k, 1]

        if im.dx_subpix < -0.5:
            im.dx_int -= 1
            im.dx_subpix += 1.0
        if im.dx_subpix > 0.5:
            im.dx_int += 1
            im.dx_subpix -= 1.0
        if im.dy_subpix < -0.5:
            im.dy_int -= 1
            im.dy_subpix += 1.0
        if im.dy_subpix > 0.5:
            im.dy_int += 1
            im.dy_subpix -= 1.0

        # Force a new oversampled construction for the whole image
        im.vmask_delta = None

    return delta_xy


def plot_offsets(offsets: np.ndarray, output_dir: str) -> None:
    """Plot the offsets."""

    fig, ax = plt.subplots(2, 2, figsize=(11, 11))

    ax[0, 0].scatter(offsets[:, 0], offsets[:, 1], marker="o", s=5)
    ax[0, 0].set_xlabel("dx")
    ax[0, 0].set_ylabel("dy")

    ax[0, 1].scatter(offsets[:, 0] - np.rint(offsets[:, 0]), offsets[:, 1] - np.rint(offsets[:, 1]), marker="o", s=5)
    ax[0, 1].set_xlabel("dx")
    ax[0, 1].set_ylabel("dy")

    ax[1, 0].hist(np.rint(offsets[:, 0]), bins=np.linspace(-3.5, 3.5, 8))
    ax[1, 0].set_xlabel("dx")
    ax[1, 0].set_ylabel("N")

    ax[1, 1].hist(np.rint(offsets[:, 1]), bins=np.linspace(-3.5, 3.5, 8))
    ax[1, 1].set_xlabel("dy")
    ax[1, 1].set_ylabel("N")

    plt.savefig(f"{output_dir}/offsets.png")
    plt.close(fig)


if __name__ == '__main__':
    pass
