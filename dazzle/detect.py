#
#  Dazzle detect module
#
#  Optimised refactoring. detect_variables_from_difference_image_stack returns the same peaks as
#  the original, but
#    * the 3-D Gaussian convolution is done as three 1-D convolutions (it is separable), and the
#      two spatial passes are shared between all temporal kernel widths;
#    * the masks are built with separable / morphological filters;
#    * no full-size float64 edge mask or boolean temporaries are allocated.
#
#  detect_variables_matched_filter is an optional, noise-weighted version of the same search whose
#  threshold is in units of sigma.
#

import numpy as np
from astropy.table import QTable
from astropy.io import fits

from scipy.ndimage import convolve1d, maximum_filter, binary_dilation, uniform_filter1d

from .utils import write_as_fits

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def detect_stars(im: np.ndarray | str, threshold: float = 100.0) -> QTable:
    """Detect stars on image im.
    We assume this is an oversampled image with PSF FWHM of ~ 10 pixels.
    A future improvement would be to use photutils.detection.StarFinder with a PSF from WebbPSF.
    """

    from photutils.detection import DAOStarFinder

    if isinstance(im, str):
        with fits.open(im) as f:
            im = f[0].data

    finder = DAOStarFinder(fwhm=10.0, threshold=threshold)
    sources = finder(im - np.min(im))

    return sources


def romanisim_artifacts_mask(im: np.ndarray, outfile=None, threshold: float = 100, length: int = 20) -> np.ndarray:
    """Detect and mask the square residuals left around saturated stars by RomainISIM/WebbPSF.

    The original convolved with a 3 x 20 kernel (rows -1, 2, -1) and with its transpose. That kernel
    is the outer product of [-1, 2, -1] and a boxcar, so each is done here as two 1-D convolutions.
    """

    edge = np.array([-1.0, 2.0, -1.0])

    bad = np.zeros(im.shape, dtype=bool)
    for a, b in ((0, 1), (1, 0)):
        # running sum of `length` pixels (same centring as a convolution with np.ones(length))
        c_im = uniform_filter1d(convolve1d(im, edge, axis=a, mode='constant'), length, axis=b, mode='constant',
                                 origin=-1 if length % 2 == 0 else 0)
        bad |= np.abs(c_im) > threshold / length

    if bad.any():
        bad = binary_dilation(bad)
    mask = (~bad).astype(im.dtype if np.issubdtype(im.dtype, np.floating) else float)
    if outfile is not None:
        write_as_fits(outfile, mask)
    return mask


def _gaussian_kernel(sigma: float, truncate: float = None) -> np.ndarray:
    """Normalised 1-D Gaussian kernel. By default it extends to +/- ceil(sigma) samples, as in the
    original code (i.e. it is cut off at about one sigma). truncate sets the half-width in sigma."""

    half = int(np.ceil(sigma)) if truncate is None else int(np.ceil(truncate * sigma))
    x = np.arange(-half, half + 1)
    k = np.exp(-x ** 2 / (2.0 * sigma ** 2))
    return k / k.sum()


def _build_stack(images: list, dtype, saturation_inv_var: float = 0.01, mask_artifacts: bool = True,
                 weights: bool = False, artifact_threshold: float = 100):
    """Stack the difference images on a common grid (remove the integer-pixel dithers), with pixels
    near saturated pixels and RomanISIM artifacts set to zero."""

    dx_images = [im.dx_int for im in images]
    dy_images = [im.dy_int for im in images]
    dx_min, dx_max = int(np.min(dx_images)), int(np.max(dx_images))
    dy_min, dy_max = int(np.min(dy_images)), int(np.max(dy_images))

    shape = images[0].data.shape
    stack = np.zeros((len(images), shape[0] + dx_max - dx_min, shape[1] + dy_max - dy_min), dtype=dtype)
    wstack = np.zeros_like(stack) if weights else None

    for i, im in enumerate(images):

        # Mask near saturated pixels
        saturated = im.inv_var < saturation_inv_var
        if saturated.any():
            # grow by two pixels in each direction (5 x 5 box)
            saturated = maximum_filter(saturated.view(np.uint8), size=5, mode='constant').view(bool)
        good = ~saturated

        # Also mask square artifacts left by RomanISIM
        if mask_artifacts:
            good &= romanisim_artifacts_mask(im.data * im.inv_var, threshold=artifact_threshold) > 0

        x0 = -im.dx_int + dx_max
        y0 = -im.dy_int + dy_max

        stack[i, x0:x0 + shape[0], y0:y0 + shape[1]] = im.data * good
        if weights:
            wstack[i, x0:x0 + shape[0], y0:y0 + shape[1]] = im.inv_var * good

    return stack, wstack, (dx_min, dx_max, dy_min, dy_max)


def _valid_region(stack_shape: tuple, limits: tuple, border: int = 10, t_border: int = 2) -> tuple:
    """Slices of the stack inside which detections are accepted (the complement of the original edge mask)."""

    dx_min, dx_max, dy_min, dy_max = limits
    nt, nx, ny = stack_shape
    return (slice(t_border, nt - t_border),
            slice(dx_max + border, nx + dx_min - border),
            slice(dy_max + border, ny + dy_min - border))


def _peaks(conv: np.ndarray, threshold: float, footprint: tuple, region: tuple,
           max_direct: int = 20000) -> np.ndarray:
    """Local maxima of conv above threshold inside region. Returns rows (t, x, y, value)."""

    candidates = np.zeros(conv.shape, dtype=bool)
    candidates[region] = conv[region] > threshold
    loc = np.nonzero(candidates)
    n = len(loc[0])
    if n == 0:
        return np.zeros((0, 4))

    if n <= max_direct:
        # Few candidates: test each against its own neighbourhood. The window of scipy's
        # maximum_filter for size s covers [i - s // 2, i + s - s // 2 - 1].
        lo = [s // 2 for s in footprint]
        hi = [s - s // 2 for s in footprint]
        values = conv[loc]
        keep = np.zeros(n, dtype=bool)
        for m in range(n):
            box = tuple(slice(max(0, loc[d][m] - lo[d]), loc[d][m] + hi[d]) for d in range(3))
            keep[m] = conv[box].max() == values[m]
        loc = tuple(l[keep] for l in loc)
    else:
        is_max = maximum_filter(conv, size=footprint) == conv
        keep = is_max[loc]
        loc = tuple(l[keep] for l in loc)

    out = np.zeros((len(loc[0]), 4))
    out[:, :3] = np.array(loc).T
    out[:, 3] = conv[loc]
    return out


def detect_variables_from_difference_image_stack(images: list['Image'], threshold: float = 50.0,
                                                 sigmas: list = (2, 4, 8, 16), spatial_sigma: float = 1.0,
                                                 truncate: float = None, dtype=np.float64,
                                                 verbose: bool = False, mask_artifacts: bool = True,
                                                 artifact_threshold: float = 100) -> dict:
    """
    Detect variables from difference image stack.

    The stack of difference images is convolved with 3-D Gaussians that approximately match the PSF
    in the spatial directions and have a range of widths (sigmas, in images) in the temporal
    direction. Local maxima above threshold are returned as a dictionary keyed by str(sigma), each
    entry an array with rows (image index, x, y, filtered value), with x and y in the frame of the
    stack.

    dtype=np.float32 halves the memory (the stack for one 1022 x 1022 section of 192 images is
    1.6 GB in float64) and gives the same detections except for peaks within rounding error of
    the threshold.
    """

    stack, _, limits = _build_stack(images, dtype, mask_artifacts=mask_artifacts,
                                    artifact_threshold=artifact_threshold)
    region = _valid_region(stack.shape, limits)

    spatial_sigma_int = int(np.ceil(spatial_sigma))
    ks = _gaussian_kernel(spatial_sigma, truncate).astype(dtype)

    # The spatial smoothing is common to every temporal kernel
    smooth = convolve1d(stack, ks, axis=1, mode='constant')
    smooth = convolve1d(smooth, ks, axis=2, mode='constant', output=stack)
    del stack

    peak_locations = {}
    conv = np.empty_like(smooth)

    for temporal_sigma in sigmas:

        temporal_sigma_int = int(np.ceil(temporal_sigma))
        kt = _gaussian_kernel(temporal_sigma, truncate).astype(dtype)

        convolve1d(smooth, kt, axis=0, mode='constant', output=conv)

        footprint = (3 * temporal_sigma_int + 1, 3 * spatial_sigma_int + 1, 3 * spatial_sigma_int + 1)
        peaks = _peaks(conv, threshold, footprint, region)

        if verbose:
            for row in peaks:
                print(int(row[0]), int(row[1]), int(row[2]), temporal_sigma, row[3])

        peak_locations[f"{temporal_sigma}"] = peaks

    return peak_locations


def detect_variables_matched_filter(images: list['Image'], threshold: float = 20.0, sigmas: list = (2, 4, 8, 16),
                                    spatial_sigma: float = 1.0, truncate: float = 3.0, clip: float = 5.0,
                                    dtype=np.float32, mask_artifacts: bool = False,
                                    min_weight_fraction: float = 0.5, peak_radius: int = 3) -> dict:
    """
    Noise-weighted matched filter on the difference-image stack.

    For a transient of amplitude a with space-time profile K, D = a K + noise, the maximum-likelihood
    amplitude and its variance are
        a_hat = sum(K D / sigma^2) / sum(K^2 / sigma^2),      var(a_hat) = 1 / sum(K^2 / sigma^2),
    so the detection statistic  S = sum(K D / sigma^2) / sqrt(sum(K^2 / sigma^2))  has unit variance
    wherever there is no signal, whatever the local noise level, crowding, or kernel width. One
    threshold (in sigma) therefore serves every temporal width, and pixels near bright stars, where
    the photon noise is large, no longer dominate the false positives.

    Both sums are separable Gaussian convolutions (K^2 is a Gaussian of width sigma / sqrt(2)).

    clip : each pixel's significance D / sigma is limited to +/- clip before filtering. A cosmic ray
        or hot pixel occupies one pixel of one image and then cannot reach the threshold by itself,
        whereas a real transient, which covers a PSF and several images, still does. This replaces
        the RomanISIM artifact mask, which (being a threshold on D / sigma^2) also removes the cores
        of bright transients; set mask_artifacts=True to apply that mask as well.

    threshold : in a simulated crowded field the distribution of S away from transients is wider
        than a unit Gaussian (spurious peaks reach S ~ 15, from residuals of bright stars), while
        events that the flux-threshold filter misses have S > 40. The default is set between the
        two; it should be tuned on the real simulations.

    min_weight_fraction rejects positions where masking has removed more than that fraction of the
    kernel's weight relative to the median of the stack.

    peak_radius : a detection must be the maximum within this many pixels (and within
        ceil(1.5 sigma_t) images).

    Returns the same structure as detect_variables_from_difference_image_stack, with the fourth
    column being S, plus a fifth column with a_hat (the amplitude at peak in the units of the
    images, for K normalised to unit peak; it is biased low for detections affected by clip).
    """

    stack, wstack, limits = _build_stack(images, dtype, mask_artifacts=mask_artifacts, weights=True)
    region = _valid_region(stack.shape, limits)

    # stack <- D / sigma^2, with D / sigma limited to +/- clip
    if clip is not None:
        rootw = np.sqrt(wstack)
        stack *= rootw
        np.clip(stack, -clip, clip, out=stack)
        stack *= rootw
        del rootw
    else:
        stack *= wstack

    def unit_peak(sigma):
        k = _gaussian_kernel(sigma, truncate)
        return (k / k.max()).astype(dtype)

    ks = unit_peak(spatial_sigma)
    num_s = convolve1d(convolve1d(stack, ks, axis=1, mode='constant'), ks, axis=2, mode='constant')
    den_s = convolve1d(convolve1d(wstack, ks ** 2, axis=1, mode='constant'), ks ** 2, axis=2, mode='constant')
    del stack, wstack

    peak_locations = {}

    for temporal_sigma in sigmas:

        kt = unit_peak(temporal_sigma)
        num = convolve1d(num_s, kt, axis=0, mode='constant')
        den = convolve1d(den_s, kt ** 2, axis=0, mode='constant')

        floor = min_weight_fraction * np.median(den[region])
        with np.errstate(divide='ignore', invalid='ignore'):
            snr = np.where(den > floor, num / np.sqrt(den), 0.0).astype(dtype)

        t_int = int(np.ceil(temporal_sigma))
        peaks = _peaks(snr, threshold, (3 * t_int + 1, 2 * peak_radius + 1, 2 * peak_radius + 1), region)
        if len(peaks):
            loc = tuple(peaks[:, :3].astype(int).T)
            peaks = np.column_stack([peaks, num[loc] / den[loc]])
        else:
            peaks = np.zeros((0, 5))
        peak_locations[f"{temporal_sigma}"] = peaks

    return peak_locations


def plot_magnitude_histogram(stars: QTable, file: str = "magnitudes.png") -> None:
    """Plot a histogram of the magnitudes of stars in the provided table."""

    fig, ax = plt.subplots(1, 1, figsize=(6, 6))
    ax.hist(stars['mag'], bins=21, range=(-10, 0))
    plt.savefig(file, bbox_inches="tight")
    plt.close(fig)


def display_detected_stars(im: np.ndarray, sources: QTable = None, positions: np.ndarray = None,
                           file: str = 'detected_stars.png') -> None:
    """
    Make a plot of the image with detected stars indicated.
    Stars must be provided either in an astropy QTable or as a numpy array with 2 columns.
    """

    from photutils.aperture import CircularAperture
    from astropy.visualization import SqrtStretch
    from astropy.visualization.mpl_normalize import ImageNormalize

    # Display the image with a "square root stretch" - this makes fainter stars show up better
    z_min = np.percentile(im, 2)
    z_max = np.percentile(im, 98)
    norm = ImageNormalize(stretch=SqrtStretch(), vmin=z_min, vmax=z_max)

    fig, ax = plt.subplots(1, 1, figsize=(30, 30))
    ax.imshow(im, cmap='Greys', origin='lower', norm=norm)

    # Plot circles (apertures) on top of the image at the locations
    # of the detected stars. Note that 'xcentroid' and 'ycentroid' are columns
    # in our sources table.
    # (The original tested "sources is QTable", which is never true for a table instance.)
    if isinstance(sources, QTable):
        positions = np.transpose((sources["xcentroid"], sources["ycentroid"]))

    if positions is not None:

        apertures = CircularAperture(positions, r=20.0)
        apertures.plot(color='blue', lw=1.0, alpha=0.5)
        plt.savefig(file, bbox_inches="tight")

    plt.close(fig)


if __name__ == "__main__":
    with fits.open("../oversampled.fits") as f:
        im = f[0].data

    stars_table = detect_stars(im)
    print(stars_table)

    plot_magnitude_histogram(stars_table)
    display_detected_stars(im, stars_table)
