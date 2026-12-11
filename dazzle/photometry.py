#
#  Dazzle photometry module
#
#  PSF-fitting photometry on stacks of difference images.
#
#  The original functions (fit_psf, chi2_fit, chi2_fit_stack, optimize_position,
#  optimize_position_stack, ...) are all still here with the same signatures. What is new:
#
#    * StarPSF        - evaluates the gridded PSF for every image of a stack in one vectorised call.
#    * StackFitter    - holds cut-outs of the stack around one star and evaluates the total chi^2 of
#                       Eq. 20 of the paper without a Python loop over images.
#    * photometry_stack - the per-image fluxes and uncertainties for a star (the inner loop of
#                       tests/test_photometry.py), vectorised.
#
#  chi2_fit_stack and optimize_position_stack now use StackFitter, and return the same values as the
#  original implementation (to ~1e-6 relative in chi^2; see benchmarks/test_photometry_equivalence.py).
#
#  Changes of behaviour (see review/review.tex):
#    * fit_psf returns the correct 1-sigma uncertainty, 1/sqrt(sum P^2/sigma^2). The original (and
#      Eq. 19 of the paper) has an extra factor sqrt(sum P^2) ~ 0.4.
#    * fit_psf_base uses sum(1/sigma^2) rather than 1 in the normal matrix.
#

import numpy as np
from astropy.io import fits
from scipy.ndimage import spline_filter
from scipy.optimize import minimize

try:  # photutils is only needed to read the PSF grid
    from photutils.psf import GriddedPSFModel
except ImportError:  # pragma: no cover
    GriddedPSFModel = None

__author__ = "Michael Albrow"

# Orientation of the PSF model relative to the Dazzle [x, y] arrays.
#   True  : the original convention. The model's x axis is fed Dazzle's y coordinate (and the
#           detector position used to interpolate the grid is swapped in the same way).
#   False : model x = Dazzle x = FITS NAXIS1.
# See review/review.tex, and run benchmarks/check_psf_orientation.py on real difference images to
# find out which one is right for your data.
SWAP_PSF_AXES = True

# The original code built its circular aperture mask on arrays laid out [y, x] and applied it to a
# stamp laid out [x, y], so that the aperture was centred on the star's position with the x and y
# sub-pixel phases interchanged (up to ~0.7 pixel from the star). Set this to True to reproduce
# that behaviour, e.g. for regression tests against the original code.
LEGACY_APERTURE_MASK = False


class Image:

    def __init__(self, f_name: str) -> None:

        # We assume that difference images have been saved with an extension containing the inverse variance,
        # and header fields specifying the integer and subpixel offsets from a reference point.

        if f_name is None:
            raise ValueError("File name must be provided")

        self.f_name = f_name

        try:

            with fits.open(f_name) as f:

                self.header = f[0].header
                # native byte order, C-contiguous, indexed [x, y]
                self.data = np.ascontiguousarray(f[0].data.T, dtype=f[0].data.dtype.newbyteorder("="))
                self.inv_var = np.ascontiguousarray(f[1].data.T, dtype=f[1].data.dtype.newbyteorder("="))

                # Exposure mid-time (MJD, UTC) and source image, written by make_difference_images
                # from the input image's metadata (NaN / "" for older files and FITS inputs without times)
                self.mjd = float(f[0].header.get('MJD-MID', np.nan))
                self.source_file = f[0].header.get('SRCFILE', '')

                self.dx_sub = f[0].header['DX_SUB']
                self.dy_sub = f[0].header['DY_SUB']
                self.dx_int = f[0].header['DX_INT']
                self.dy_int = f[0].header['DY_INT']

        except OSError as e:

            print("OS error when reading file", f_name)
            raise e


def mask_outside_output(images: list, xrange: tuple, yrange: tuple) -> None:
    """
    Give zero weight to the pixels of each difference image outside the section's output range (shifted
    by the image's integer offset). There the reference image is not defined and the difference image
    holds the raw data, which must not enter the photometry of stars near the section edges.
    """
    for im in images:
        keep = np.zeros(im.inv_var.shape, dtype=bool)
        keep[max(0, xrange[0] + im.dx_int):max(0, xrange[1] + im.dx_int),
             max(0, yrange[0] + im.dy_int):max(0, yrange[1] + im.dy_int)] = True
        im.inv_var = np.where(keep, im.inv_var, 0).astype(im.inv_var.dtype)


def read_psf_grid(f_name: str) -> 'GriddedPSFModel':
    """Read PSF grid created by WebbPSF."""

    try:
        from photutils.psf import webbpsf_reader
        return webbpsf_reader(f_name)
    except ImportError:  # newer photutils
        return GriddedPSFModel.read(f_name, format="webbpsf")


def psf_axes_swapped(f_name: str) -> bool:
    """
    The SWAP_PSF_AXES setting appropriate for a PSF grid file: False for an empirical ePSF made by
    dazzle.epsf (header DZORIENT = 'DIRECT', planes stored [detector y, detector x]), True otherwise
    (the convention of the original code for WebbPSF grids).
    """
    with fits.open(f_name) as f:
        return str(f[0].header.get("DZORIENT", "")).upper() != "DIRECT"


def fit_psf(psf: np.ndarray, im: np.ndarray, inv_var: np.ndarray) -> tuple[float, float]:
    """
    Optimal fit of psf to im.

    Returns the flux F that minimises sum (im - F psf)^2 inv_var, and its standard deviation
    1 / sqrt(sum psf^2 inv_var).
    """

    psf2 = np.sum(psf ** 2 * inv_var)
    flux = np.sum(psf * im * inv_var) / psf2
    err_flux = np.sqrt(1.0 / psf2)

    return flux, err_flux


def fit_psf_base(psf: np.ndarray, im: np.ndarray, inv_var: np.ndarray) -> (float, float, float):
    """Optimal fit of psf plus a constant to im. Returns flux, its standard deviation, and the constant."""

    A = np.array([[np.sum(inv_var), np.sum(psf * inv_var)], [np.sum(psf * inv_var), np.sum(psf ** 2 * inv_var)]])
    b = np.array([np.sum(im * inv_var), np.sum(psf * im * inv_var)])

    try:
        c = np.linalg.solve(A, b)
        cov = np.linalg.inv(A)
    except np.linalg.LinAlgError:
        return np.nan, np.nan, np.nan

    return c[1], np.sqrt(cov[1, 1]), c[0]


def chi2_fit(pos: tuple[float, float], im: np.ndarray, inv_var: np.ndarray, psf_grid: 'GriddedPSFModel',
             xx: np.ndarray, yy: np.ndarray, image_offset: (int, int) = (0, 0), fit_radius: int = 2) -> float:
    """Evaluate PSF from grid at pos and return chi^2 for optimal fit to im. (Single image; unchanged.)"""

    z = psf_grid.evaluate(yy, xx, 1.0, pos[1] + image_offset[1], pos[0] + image_offset[0]).T

    # xx and yy are laid out [y, x] (numpy.meshgrid default) whereas z, im and inv_var are [x, y]
    r2 = (xx - pos[0] - image_offset[0]) ** 2 + (yy - pos[1] - image_offset[1]) ** 2
    z[(r2 if LEGACY_APERTURE_MASK else r2.T) > fit_radius ** 2] = 0.0

    flux, err_flux = fit_psf(z, im, inv_var)

    return np.sum((im - flux * z) ** 2 * inv_var)


# ---------------------------------------------------------------------------------------------
#  Vectorised PSF evaluation
# ---------------------------------------------------------------------------------------------

def _grid_weights(psf_grid, x_0: float, y_0: float) -> tuple[np.ndarray, np.ndarray]:
    """Indices and bilinear weights of the four grid PSFs that bound model position (x_0, y_0).
    Positions outside the grid are clamped, as in photutils."""

    xy = np.asarray(psf_grid.grid_xypos, dtype=float)
    if len(xy) == 1:
        return np.array([0]), np.array([1.0])
    xg = np.unique(xy[:, 0])
    yg = np.unique(xy[:, 1])
    if len(xg) < 2 or len(yg) < 2 or len(xg) * len(yg) != len(xy):
        raise ValueError("The PSF grid must be a regular rectangular grid.")
    i = int(np.clip(np.searchsorted(xg, x_0, side="right") - 1, 0, len(xg) - 2))
    j = int(np.clip(np.searchsorted(yg, y_0, side="right") - 1, 0, len(yg) - 2))
    x0, x1, y0, y1 = xg[i], xg[i + 1], yg[j], yg[j + 1]
    x = min(max(x_0, x0), x1)
    y = min(max(y_0, y0), y1)
    norm = (x1 - x0) * (y1 - y0)
    corners = [(x0, y0, (x1 - x) * (y1 - y)), (x1, y0, (x - x0) * (y1 - y)),
               (x0, y1, (x1 - x) * (y - y0)), (x1, y1, (x - x0) * (y - y0))]
    idx = np.array([int(np.flatnonzero((xy[:, 0] == cx) & (xy[:, 1] == cy))[0]) for cx, cy, _ in corners])
    w = np.array([cw for _, _, cw in corners]) / norm
    return idx, w


def _cubic_bspline_weights(f: np.ndarray) -> np.ndarray:
    """Uniform cubic B-spline weights for fractional position f. Returns shape f.shape + (4,)."""

    f2 = f * f
    f3 = f2 * f
    return np.stack([(1.0 - 3.0 * f + 3.0 * f2 - f3) / 6.0,
                     (4.0 - 6.0 * f2 + 3.0 * f3) / 6.0,
                     (1.0 + 3.0 * f + 3.0 * f2 - 3.0 * f3) / 6.0,
                     f3 / 6.0], axis=-1)


class StarPSF:
    """
    The gridded PSF model, specialised to one star so that it can be evaluated for every image of
    a stack in one call.

    The bilinear interpolation between grid PSFs is done once, at the star's nominal detector
    position (the original re-interpolated for every image; dithers of a few pixels change the
    weights by ~0.1%, and the model by ~1e-5). The interpolated PSF is then represented by cubic
    B-spline coefficients on its own (oversampled) pixel grid, exactly as the RectBivariateSpline
    used by photutils, apart from boundary conditions that are irrelevant away from the PSF edge.
    """

    def __init__(self, psf_grid, x_det: float, y_det: float, half_width: float = 12.0,
                 swap_axes: bool = None) -> None:
        """
        x_det, y_det : detector position of the star in Dazzle's [x, y] convention, including any
                       section offset.
        half_width   : largest |offset| from the star centre, in detector pixels, at which the model
                       will be evaluated.
        """

        self.swap_axes = SWAP_PSF_AXES if swap_axes is None else swap_axes

        data = psf_grid.data
        osamp = np.atleast_1d(psf_grid.oversampling)
        os_y, os_x = (osamp[0], osamp[0]) if len(osamp) == 1 else (osamp[0], osamp[1])

        # Model (photutils) coordinates of the star
        mx, my = (y_det, x_det) if self.swap_axes else (x_det, y_det)
        idx, w = _grid_weights(psf_grid, mx, my)
        self.grid_idx, self.grid_weights = idx, w

        ny, nx = data.shape[1:]
        oy, ox = (ny - 1) / 2.0, (nx - 1) / 2.0
        margin = 24  # oversampled pixels; the influence of the boundary condition decays as 0.27^n
        hy = int(np.ceil(half_width * os_y)) + margin
        hx = int(np.ceil(half_width * os_x)) + margin
        y0, y1 = max(0, int(np.floor(oy)) - hy), min(ny, int(np.ceil(oy)) + hy + 1)
        x0, x1 = max(0, int(np.floor(ox)) - hx), min(nx, int(np.ceil(ox)) + hx + 1)

        blended = np.zeros((y1 - y0, x1 - x0))
        for g, wg in zip(idx, w):
            if wg != 0.0:
                blended += wg * data[g, y0:y1, x0:x1]

        # c[model y, model x]
        self._c = spline_filter(blended, order=3, mode="mirror", output=np.float64)
        self._origin = (oy - y0, ox - x0)
        self._os = (float(os_y), float(os_x))
        self._limit = (blended.shape[0] - 4, blended.shape[1] - 4)

    def _axis(self, d: np.ndarray, axis: int):
        """Oversampled index and B-spline weights along one model axis for detector offsets d."""
        t = self._os[axis] * d + self._origin[axis]
        i = np.floor(t).astype(np.intp)
        wts = _cubic_bspline_weights(t - i)
        i -= 1
        if i.min() < 0 or i.max() > self._limit[axis]:
            raise ValueError("PSF evaluated outside the range prepared for this star; increase half_width.")
        return i, wts

    def stamps(self, dx: np.ndarray, dy: np.ndarray) -> np.ndarray:
        """
        Evaluate the PSF on tensor-product stamps.

        dx : (K, n) offsets (pixel x - star x) for each of K images
        dy : (K, m) offsets (pixel y - star y)

        Returns z with shape (K, n, m): z[k, i, j] = PSF at offset (dx[k, i], dy[k, j]).
        """

        if self.swap_axes:
            # model x <- Dazzle y, model y <- Dazzle x ; c is indexed [model y, model x]
            ia, wa = self._axis(dx, 0)
            ib, wb = self._axis(dy, 1)
        else:
            # model x <- Dazzle x ; use c transposed, i.e. indexed [model x, model y]
            ia, wa = self._axis(dx, 1)
            ib, wb = self._axis(dy, 0)
        c = self._c if self.swap_axes else self._c.T

        off = np.arange(4)
        ia = ia[:, :, None] + off  # (K, n, 4)
        ib = ib[:, :, None] + off  # (K, m, 4)
        block = c[ia[:, :, :, None, None], ib[:, None, None, :, :]]  # (K, n, 4, m, 4)
        return np.einsum("kia,kjb,kiajb->kij", wa, wb, block, optimize=True)


# ---------------------------------------------------------------------------------------------
#  Vectorised photometry on an image stack
# ---------------------------------------------------------------------------------------------

class StackFitter:
    """
    Cut-outs of a stack of difference images around one star, and the total chi^2 of the PSF fit
    as a function of the star's reference-frame position.

    chi2(pos) reproduces the original chi2_fit_stack:
      for each image, the stamp is the (2 rad + 1)^2 pixels centred on the pixel nearest the star,
      the PSF is set to zero beyond fit_radius of the star, the flux is the optimal linear estimate,
      and chi^2 is summed over the whole stamp.
    """

    def __init__(self, images: list[Image], psf_grid, ref_pos: tuple[float, float], rad: int,
                 image_offset: (int, int) = (0, 0), fit_radius: float = 2, pad: int = 4,
                 swap_axes: bool = None, legacy_mask: bool = None) -> None:

        self.images = images
        self.psf_grid = psf_grid
        self.rad = int(rad)
        self.fit_radius = fit_radius
        self.image_offset = image_offset
        self.pad = int(pad)
        self.swap_axes = swap_axes
        self.legacy_mask = LEGACY_APERTURE_MASK if legacy_mask is None else legacy_mask
        # Images that contribute to delta_chi2 (all by default); see fit_star
        self.position_epochs = np.ones(len(images), dtype=bool)

        self.dx = np.array([im.dx_int + im.dx_sub for im in images], dtype=float)
        self.dy = np.array([im.dy_int + im.dy_sub for im in images], dtype=float)
        self.shape = images[0].data.shape
        self._offs = np.arange(-self.rad, self.rad + 1)
        self._k = np.arange(len(images))[:, None, None]

        self._cut(ref_pos)

    def _cut(self, ref_pos) -> None:
        """(Re)build the cut-outs and the local PSF around ref_pos."""

        h = self.rad + self.pad
        m = 2 * h + 1
        K = len(self.images)
        self._cx = np.rint(ref_pos[0] + self.dx).astype(int)
        self._cy = np.rint(ref_pos[1] + self.dy).astype(int)
        self._D = np.zeros((K, m, m))
        self._W = np.zeros((K, m, m))
        # in_bounds[k] is False if any part of the cut-out falls off image k
        self._full = np.zeros(K, dtype=bool)
        for k, im in enumerate(self.images):
            a0, a1 = self._cx[k] - h, self._cx[k] + h + 1
            b0, b1 = self._cy[k] - h, self._cy[k] + h + 1
            sa0, sa1 = max(a0, 0), min(a1, im.data.shape[0])
            sb0, sb1 = max(b0, 0), min(b1, im.data.shape[1])
            if sa0 >= sa1 or sb0 >= sb1:
                continue
            self._D[k, sa0 - a0:sa1 - a0, sb0 - b0:sb1 - b0] = im.data[sa0:sa1, sb0:sb1]
            self._W[k, sa0 - a0:sa1 - a0, sb0 - b0:sb1 - b0] = im.inv_var[sa0:sa1, sb0:sb1]
            self._full[k] = (sa0 == a0) and (sa1 == a1) and (sb0 == b0) and (sb1 == b1)
        self._psf = StarPSF(self.psf_grid, ref_pos[0] + np.mean(self.dx) + self.image_offset[0],
                            ref_pos[1] + np.mean(self.dy) + self.image_offset[1],
                            half_width=self.rad + 1.0, swap_axes=self.swap_axes)
        self._psf_pos = (float(ref_pos[0]), float(ref_pos[1]))

    def stamps(self, pos, rad: int = None, fit_radius: float = None):
        """
        Data, inverse variance and PSF stamps for a star at reference position pos.

        Returns (d, w, z, xg, yg, in_bounds):
            d, w, z   arrays (K, n, n) indexed [image, x, y]; z is zero beyond fit_radius
            xg, yg    integer pixel nearest the star in each image
            in_bounds True where the stamp lies wholly inside the image
        """

        rad = self.rad if rad is None else int(rad)
        fit_radius = self.fit_radius if fit_radius is None else fit_radius
        if rad > self.rad:
            raise ValueError("rad exceeds the radius this StackFitter was built with.")
        offs = np.arange(-rad, rad + 1)

        xpos = pos[0] + self.dx
        ypos = pos[1] + self.dy
        xg = np.rint(xpos).astype(int)
        yg = np.rint(ypos).astype(int)

        h = self.rad + self.pad
        ox = xg - self._cx
        oy = yg - self._cy
        if (np.abs(ox).max() > self.pad or np.abs(oy).max() > self.pad or
                abs(pos[0] - self._psf_pos[0]) > 8.0 or abs(pos[1] - self._psf_pos[1]) > 8.0):
            self._cut(pos)
            ox = xg - self._cx
            oy = yg - self._cy

        ix = (ox + h)[:, None] + offs  # (K, n)
        iy = (oy + h)[:, None] + offs
        self._last_index = (ix, iy)
        d = self._D[self._k, ix[:, :, None], iy[:, None, :]]
        w = self._W[self._k, ix[:, :, None], iy[:, None, :]]

        ddx = (xg - xpos)[:, None] + offs  # pixel - star, (K, n)
        ddy = (yg - ypos)[:, None] + offs
        z = self._psf.stamps(ddx, ddy)
        if self.legacy_mask:
            z[ddx[:, None, :] ** 2 + ddy[:, :, None] ** 2 > fit_radius ** 2] = 0.0
        else:
            z[ddx[:, :, None] ** 2 + ddy[:, None, :] ** 2 > fit_radius ** 2] = 0.0

        in_bounds = ((xg - rad >= 0) & (xg + rad < self.shape[0]) & (yg - rad >= 0) & (yg + rad < self.shape[1]))

        return d, w, z, xg, yg, in_bounds

    def chi2_per_image(self, pos) -> tuple[np.ndarray, np.ndarray]:
        d, w, z, _, _, in_bounds = self.stamps(pos)
        with np.errstate(divide="ignore", invalid="ignore"):
            flux = np.sum(z * d * w, axis=(1, 2)) / np.sum(z * z * w, axis=(1, 2))
            chi2 = np.sum((d - flux[:, None, None] * z) ** 2 * w, axis=(1, 2))
        return chi2, in_bounds

    def chi2(self, pos) -> float:
        """Total chi^2 over all images (as the original chi2_fit_stack)."""
        chi2, _ = self.chi2_per_image(pos)
        return float(np.sum(chi2))

    def chi2_interior(self, pos) -> float:
        """Total chi^2 over the images whose stamps are strictly inside the image
        (the criterion of the grid search in the original optimize_position_stack)."""
        chi2, _ = self.chi2_per_image(pos)
        xg = np.rint(pos[0] + self.dx).astype(int)
        yg = np.rint(pos[1] + self.dy).astype(int)
        ok = ((xg - self.rad > 0) & (yg - self.rad > 0) &
              (xg + self.rad < self.shape[0] - 1) & (yg + self.rad < self.shape[1] - 1))
        return float(np.sum(chi2[ok]))


    # -- everything below is new functionality rather than a re-implementation of the original --

    def delta_chi2(self, pos) -> float:
        """
        Minus the reduction in chi^2 achieved by the PSF model at pos, summed over images:
            - sum_k (sum P D / sigma^2)^2 / (sum P^2 / sigma^2).

        Minimising this is the same as minimising chi^2 over a *fixed* set of pixels (any set that
        contains the PSF footprint at every trial position), so unlike chi2() it does not change
        discontinuously when the stamp jumps by a pixel, and it is unaffected by cosmic rays and
        neighbour residuals that lie in the stamp but outside the PSF footprint.
        """
        d, w, z, _, _, in_bounds = self.stamps(pos)
        s_zd = np.sum(z * d * w, axis=(1, 2))
        s_zz = np.sum(z * z * w, axis=(1, 2))
        ok = in_bounds & (s_zz > 0) & self.position_epochs
        return -float(np.sum(s_zd[ok] ** 2 / s_zz[ok]))

    def clip_outliers(self, pos, clip: float = 5.0, min_fraction: float = 0.2, passes: int = 2) -> int:
        """
        Give zero weight to pixels inside the PSF footprint that are inconsistent with the PSF fit
        at pos (cosmic rays, hot pixels). In each pass the single worst pixel of each image is
        rejected if its residual exceeds clip sigma *and* min_fraction of the fitted model's peak;
        the second condition stops PSF-model errors on very bright, high signal-to-noise epochs from
        being mistaken for outliers. Returns the number of pixels rejected. The rejection applies to
        all later calls on this object, including photometry_stack(..., fitter=self).
        """
        n_clipped = 0
        for _ in range(passes):
            d, w, z, _, _, _ = self.stamps(pos)
            ix, iy = self._last_index
            s_zz = np.sum(z * z * w, axis=(1, 2))
            with np.errstate(divide="ignore", invalid="ignore"):
                flux = np.where(s_zz > 0, np.sum(z * d * w, axis=(1, 2)) / s_zz, 0.0)
            resid = d - flux[:, None, None] * z
            signif = np.abs(resid) * np.sqrt(w) * (z != 0)
            K, n, m = signif.shape
            worst = signif.reshape(K, -1).argmax(axis=1)
            wi, wj = worst // m, worst % m
            kk = np.arange(K)
            peak_model = np.abs(flux) * z.reshape(K, -1).max(axis=1)
            bad = (signif[kk, wi, wj] > clip) & (np.abs(resid[kk, wi, wj]) > min_fraction * peak_model)
            if not bad.any():
                break
            self._W[kk[bad], ix[kk[bad], wi[bad]], iy[kk[bad], wj[bad]]] = 0.0
            n_clipped += int(bad.sum())
        return n_clipped


def chi2_fit_stack(ref_pos: tuple[float, float], images: list[Image], psf_grid: 'GriddedPSFModel', rad: int,
                   image_offset: (int, int) = (0, 0), fitter: StackFitter = None) -> float:
    """Return total chi^2 of fitting PSF from grid at pos to images."""

    if fitter is None:
        fitter = StackFitter(images, psf_grid, ref_pos, rad, image_offset)
    return fitter.chi2(ref_pos)


def position_out_of_bounds(position: np.ndarray, radius: int, im_size: tuple[int, int], tolerance: int = 5) -> bool:
    """Return True if position is out of bounds."""

    test_radius = radius + tolerance
    if test_radius < position[0] < im_size[0] - test_radius and test_radius < position[1] < im_size[1] - test_radius:
        return False

    return True


def optimize_position(im: np.ndarray, inv_var: np.ndarray, psf_grid: 'GriddedPSFModel', xx: np.ndarray, yy: np.ndarray,
                      pos: tuple[float, float], image_offset: (int, int) = (0, 0),
                      verbose: bool = True) -> tuple[float, float]:
    """Optimize star position for PSF fit to single image."""

    x0 = pos[0]
    y0 = pos[1]

    #
    # Initial grid search
    #
    chi2min = np.inf
    x1, y1 = x0, y0
    for dx in np.linspace(-0.5, 0.5, 11):
        for dy in np.linspace(-0.5, 0.5, 11):
            pos = np.array([x0 + dx, y0 + dy])
            chi2 = chi2_fit(pos, im, inv_var, psf_grid, xx, yy, image_offset)
            if chi2 < chi2min:
                chi2min = chi2
                x1 = x0 + dx
                y1 = y0 + dy

    if verbose:
        print(f"Grid min chi2 of {chi2min} at {x1}, {y1}.")

    initial_pos = np.array([x1, y1])

    result = minimize(chi2_fit, initial_pos, args=(im, inv_var, psf_grid, xx, yy, image_offset),
                      method='Nelder-Mead', tol=1.0e-8)

    if verbose:
        print(result)

    return result.x


def optimize_position_stack(images: list[Image], ref_pos: tuple[int, int], psf_grid: 'GriddedPSFModel', rad: int = 5,
                            image_offset: (int, int) = (0, 0), verbose: bool = True,
                            return_fitter: bool = False):
    """
    Optimise the reference-frame position of a star by minimising the total chi^2 of PSF fits to
    the stack of difference images (coarse grid search, then Nelder-Mead).

    Same algorithm and results as the original, with the chi^2 evaluated by StackFitter.
    """

    x0 = ref_pos[0]
    y0 = ref_pos[1]

    fitter = StackFitter(images, psf_grid, (x0, y0), rad, image_offset)

    #
    # Initial grid search
    #
    x1 = x0
    y1 = y0

    chi2_min = 1.e20

    for dx in np.linspace(-2, 2, 5):
        for dy in np.linspace(-2, 2, 5):

            chi2 = fitter.chi2_interior((x0 + dx, y0 + dy))

            if chi2 < chi2_min:
                chi2_min = chi2
                x1 = x0 + dx
                y1 = y0 + dy

    if verbose:
        print(f"Grid min chi2 of {chi2_min} at ({x1}, {y1}).")

    initial_ref_pos = np.array([x1, y1], dtype=float)

    if position_out_of_bounds(initial_ref_pos, rad, images[0].data.shape):
        raise ValueError("Position out of bounds")

    initial_simplex = np.zeros((3, 2))
    initial_simplex[0, :] = initial_ref_pos
    initial_simplex[1, :] = initial_ref_pos + np.array([0.05, 0.05])
    initial_simplex[2, :] = initial_ref_pos + np.array([0.02, -0.02])

    result = minimize(fitter.chi2, initial_ref_pos, method='Nelder-Mead',
                      options={'initial_simplex': initial_simplex})

    if verbose:
        print(result)
        print(f"Converged min chi2 of {result.fun} at ({result.x[0]:.3f}, {result.x[-1]:.3f}).")

    if return_fitter:
        return result.x, fitter

    return result.x


def photometry_stack(images: list[Image], psf_grid, ref_pos: tuple[float, float], aperture_radius: int = 5,
                     image_offset: (int, int) = (0, 0), normalize: str = "stamp",
                     fitter: StackFitter = None, fit_radius: float = None) -> dict:
    """
    PSF-fitting photometry of one star on every image of a stack (Eq. 18 of the paper), vectorised.

    normalize:
      "stamp" : as the original script - the PSF, truncated at aperture_radius, is renormalised to
                unit sum on every image. The truncated sum depends on where the star falls relative
                to the pixel grid, so this multiplies each flux by a dither-dependent factor
                (rms 0.9% for aperture_radius = 3 with the W146 PSF; 0.06% for 8).
      "none"  : the PSF model is used on its own normalisation, so the fluxes of all images are
                on one scale (that of the PSF grid). Recommended.

    Returns a dict of arrays over images:
        flux, err_flux   optimal flux and its standard deviation, 1 / sqrt(sum P^2 / sigma^2)
        err_flux_original  the value returned by the original fit_psf (Eq. 19 of the paper)
        chi2, n_pix      chi^2 of the fit and number of pixels with non-zero weight and model
        aperture_flux    sum of the difference image over the stamp
        valid            False where the central pixel has (near) zero weight or the stamp leaves the image
    """

    if fitter is None or fitter.rad < aperture_radius:
        fitter = StackFitter(images, psf_grid, ref_pos, aperture_radius, image_offset)

    d, w, z, xg, yg, in_bounds = fitter.stamps(ref_pos, rad=aperture_radius,
                                               fit_radius=aperture_radius if fit_radius is None else fit_radius)

    if normalize == "stamp":
        z = z / np.sum(z, axis=(1, 2), keepdims=True)
    elif normalize != "none":
        raise ValueError("normalize must be 'stamp' or 'none'")

    with np.errstate(divide="ignore", invalid="ignore"):
        s_zz = np.sum(z * z * w, axis=(1, 2))
        flux = np.sum(z * d * w, axis=(1, 2)) / s_zz
        err = np.sqrt(1.0 / s_zz)
        err_orig = np.sqrt(np.sum(z * z, axis=(1, 2)) / s_zz)
        chi2 = np.sum((d - flux[:, None, None] * z) ** 2 * w, axis=(1, 2))

    # As in the original script, a measurement is rejected if the pixel nearest the star has no
    # weight. Here that is tested on the image itself, so that a central pixel rejected by
    # StackFitter.clip_outliers does not invalidate the epoch.
    centre_w = np.array([im.inv_var[i, j] if ok else 0.0 for im, i, j, ok in zip(images, xg, yg, in_bounds)])
    valid = in_bounds & (centre_w >= 1e-6) & np.isfinite(flux)
    flux = np.where(valid, flux, np.nan)

    return dict(flux=flux, err_flux=err, err_flux_original=err_orig, chi2=chi2,
                n_pix=np.count_nonzero((w > 0) & (z != 0), axis=(1, 2)),
                aperture_flux=np.sum(d, axis=(1, 2)), valid=valid, psf=z, data=d, inv_var=w, xgrid=xg, ygrid=yg)


def fit_star(images: list[Image], psf_grid, ref_pos: tuple[float, float], rad: int = 5, fit_radius: float = 3.0,
             image_offset: (int, int) = (0, 0), search: float = 2, clip: float = 5.0, clip_iterations: int = 2,
             swap_axes: bool = None, epochs=None) -> dict:
    """
    Recommended replacement for optimize_position_stack + the photometry loop of the test script.

      1. Coarse search over +/- search pixels and Nelder-Mead refinement of the position, using
         StackFitter.delta_chi2 (a smooth objective that only involves pixels under the PSF).
      2. Rejection of outlying pixels under the PSF (clip sigma), then re-optimisation; repeated
         clip_iterations times. Set clip=None to disable.
      3. Photometry of every image with the PSF on its own normalisation (no per-image
         renormalisation of the truncated PSF), within fit_radius of the star.

    epochs : indices (or a boolean mask) of the images used to determine the position. The objective
        rewards flux of either sign in every image, so if all images are used a faint transient
        loses out to the persistent difference-image residuals of any bright star within the
        search radius. Restricting the position fit to the images around the detected peak (e.g.
        peak +/- 2 sigma_t from the detection stage) avoids this. Photometry is still returned
        for every image.

    Returns the dict of photometry_stack plus "position", "n_clipped" and "objective".
    """

    fitter = StackFitter(images, psf_grid, ref_pos, rad, image_offset, fit_radius=fit_radius, swap_axes=swap_axes,
                         legacy_mask=False)
    if epochs is not None:
        sel = np.zeros(len(images), dtype=bool)
        sel[np.asarray(epochs)] = True
        fitter.position_epochs = sel

    x0, y0 = float(ref_pos[0]), float(ref_pos[1])

    def refine(start, coarse):
        best, best_val = start, fitter.delta_chi2(start)
        if coarse:
            for dx in np.arange(-search, search + 0.25, 0.5):
                for dy in np.arange(-search, search + 0.25, 0.5):
                    val = fitter.delta_chi2((start[0] + dx, start[1] + dy))
                    if val < best_val:
                        best, best_val = (start[0] + dx, start[1] + dy), val
        simplex = np.array([best, (best[0] + 0.1, best[1] + 0.05), (best[0] - 0.05, best[1] + 0.1)])
        res = minimize(fitter.delta_chi2, np.array(best), method="Nelder-Mead",
                       options={"initial_simplex": simplex, "xatol": 1e-4, "fatol": 1e-6 * abs(best_val) + 1e-12})
        return res.x, res.fun

    pos, val = refine((x0, y0), coarse=True)
    n_clipped = 0
    if clip is not None:
        for _ in range(clip_iterations):
            n = fitter.clip_outliers(pos, clip=clip)
            n_clipped += n
            if n == 0:
                break
            pos, val = refine((x0, y0), coarse=True)

    result = photometry_stack(images, psf_grid, pos, aperture_radius=rad, image_offset=image_offset,
                              normalize="none", fitter=fitter, fit_radius=fit_radius)

    result["position"] = np.array(pos)
    result["n_clipped"] = n_clipped
    result["objective"] = val
    return result


if __name__ == '__main__':

    pass
