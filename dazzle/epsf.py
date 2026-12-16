#
#  Dazzle empirical ePSF
#
#  Builds a spatially variable effective PSF (ePSF) from the oversampled reference images written by
#  tests/test_difference_images.py (oversampled_NN.fits in every image section), and writes it as a
#  PSF grid in the WebbPSF/STPSF format, which dazzle.photometry (and photutils) read directly.
#
#  Why the oversampled images: a sample of the oversampled image at position (x, y) is the flux that a
#  detector pixel centred at (x, y) receives, so a star's profile in it *is* the ePSF (optical PSF
#  convolved with the pixel response) - exactly what PSF photometry on detector pixels needs.
#
#  Coordinates: sample I (first axis, Dazzle's x) of a section's oversampled image lies at detector
#      x = section_x0 + output_xrange[0] - 0.5 + I / oversample
#  in the frame of the reference image (the first input image), and likewise for y. (Verified against
#  simulations with known star positions.)
#
#  Algorithm
#    1. In every section: find peaks; choose PSF stars that are bright, unsaturated (every input image
#       has a usable pixel there: see `coverage`), not too close to a comparably bright neighbour, and
#       whose stamp fits inside the section. Keep cut-outs of them and a list of their neighbours.
#    2. First model: stamps centred on their centroids, neighbours masked, normalised, then each sample
#       of the ePSF is fitted, over all stars, as a polynomial in detector position (weighted least
#       squares with outlier rejection). One set of normal equations per sample, solved in batches.
#    3. Refinement (n_iter times): with the current model, fit every PSF star jointly with its
#       neighbours (flux, sub-sample shift and background for the star, flux for each neighbour),
#       subtract the neighbours, re-centre and re-normalise the stamps, reject poor stars, refit.
#    4. Evaluate the model on a grid of detector positions, re-centre each grid ePSF on its centroid,
#       normalise, and write the grid, the polynomial coefficients, a table of PSF stars and a plot.
#
#  Normalisation: the ePSF samples sum to oversample**2 within half_width pixels of the centre, i.e.
#  a detector-pixel sampling of it sums to 1 (the convention of the WebbPSF grids). Fluxes measured
#  with it are therefore fluxes within that radius.
#

import glob
import os
import re

import numpy as np
from astropy.io import fits
from astropy.table import Table
from scipy.ndimage import map_coordinates, maximum_filter, median_filter, spline_filter

DEFAULTS = dict(
    half_width=12.0,            # ePSF half-size (detector pixels)
    degree=2,                   # degree of the polynomial in detector position (0 = constant ePSF)
    grid=5,                     # output grid: grid x grid ePSFs across the detector
    n_iter=3,                   # refinement iterations after the first model
    detect_nsigma=2.0,          # neighbours: peaks above this many sigma of the local scatter. Kept low:
                                #   in crowded fields the scatter is mostly confusion, and neighbours that
                                #   are not subtracted broaden the ePSF; spurious ones are harmless
    psf_snr_min=60.0,           # PSF stars: peak at least this many sigma above the local background
    psf_peak_max=None,          # PSF stars: optional upper limit on the peak (data units), e.g. non-linearity
    isolation_radius=3.0,       # PSF stars: reject if a neighbour within this radius (pixels) ...
    isolation_fraction=0.3,     # ... is brighter than this fraction of the star
    min_coverage=0.9,           # PSF stars / samples: fraction of input images with usable pixels
    fit_radius=3.0,             # radius (pixels) used to fit position, flux and background of PSF stars
    background_radii=(8.0, 12.0),  # annulus (pixels) for the initial background estimate
    neighbour_subtract_radius=6.0,  # neighbours are subtracted within this radius of their centre (pixels)
    neighbour_mask_radius=1.0,  # ... and their cores (this radius, pixels) are masked after subtraction
    initial_mask_radius=2.0,    # in the first model, neighbours are masked within this radius (pixels)
    clip=5.0,                   # outlier rejection threshold (sigma) for individual samples
    star_clip=3.0,              # reject stars whose residual rms exceeds this multiple of the median
    max_stars_per_section=300,
    max_stars=5000,
    max_weight_ratio=25.0,      # no PSF star weighs more than this many times a typical one
    coverage_stride=None,       # use every n-th difference image to compute coverage (None: about 100 images)
)


# --------------------------------------------------------------------------------------------------
#  Sections and their coordinates
# --------------------------------------------------------------------------------------------------

class Section:
    """One image section: its oversampled image and how its samples map onto detector coordinates."""

    def __init__(self, label: str, directory: str, oversampled_file: str, x0: int, y0: int,
                 xrange: tuple, yrange: tuple, oversample: int, core: tuple = None):
        self.label = label
        self.directory = directory
        self.oversampled_file = oversampled_file
        self.x0, self.y0 = int(x0), int(y0)  # detector position of the section's first pixel
        self.xrange, self.yrange = (int(xrange[0]), int(xrange[1])), (int(yrange[0]), int(yrange[1]))
        self.oversample = int(oversample)
        # The section's own tile of the detector (x0, x1, y0, y1, detector pixels, end exclusive). Sections
        # overlap their neighbours; a source belongs to the section whose core contains it. Runs made before
        # sections overlapped have no core: it is then the output range.
        if core is None:
            core = (self.x0 + self.xrange[0], self.x0 + self.xrange[1], self.y0 + self.yrange[0], self.y0 + self.yrange[1])
        self.core = tuple(int(c) for c in core)

    def in_core(self, x, y):
        """Whether detector positions (x, y) are in this section's core (pixel centres at integers)."""
        x, y = np.asarray(x), np.asarray(y)
        return ((x >= self.core[0] - 0.5) & (x < self.core[1] - 0.5) & (y >= self.core[2] - 0.5) & (y < self.core[3] - 0.5))

    @property
    def shape_pixels(self):
        return (self.xrange[1] - self.xrange[0], self.yrange[1] - self.yrange[0])

    def sample_to_detector(self, ix, iy):
        return (self.x0 + self.xrange[0] - 0.5 + np.asarray(ix) / self.oversample,
                self.y0 + self.yrange[0] - 0.5 + np.asarray(iy) / self.oversample)

    def detector_to_sample(self, x, y):
        return ((np.asarray(x) - self.x0 - self.xrange[0] + 0.5) * self.oversample,
                (np.asarray(y) - self.y0 - self.yrange[0] + 0.5) * self.oversample)

    def __repr__(self):
        return (f"Section({self.label}: origin ({self.x0}, {self.y0}), output x {self.xrange}, y {self.yrange}, "
                f"oversample {self.oversample})")


def _latest(pattern: str):
    files = sorted(glob.glob(pattern))
    return files[-1] if files else None


def sections_from_config(config: dict, oversample: int = 10) -> list[Section]:
    """
    The sections of a run of test_difference_images.py, with their geometry.

    The output range of each section is read from the oversampled image's header (DZXR0, ... written by
    newer versions of test_difference_images.py) or, for older runs, reconstructed exactly as that script
    computes it: from the integer offsets of the images (section image_catalogue.fits, else the headers of
    the difference images) and the expand_factor.
    """

    splits = int(config.get("image_splits", 1))
    xin, yin = config["input_xrange"], config["input_yrange"]
    size_x = (xin[1] - xin[0]) // splits
    size_y = (yin[1] - yin[0]) // splits
    margin = 1 if float(config.get("expand_factor", 1.2)) > 1.0 else 0

    sections = []
    for i in range(splits):
        for j in range(splits):
            label = f"_{i}_{j}"
            directory = f"{config['output_dir']}{label}"
            ofile = _latest(f"{directory}/oversampled_*.fits")
            if ofile is None:
                continue
            hdr = fits.getheader(ofile)
            os_ = int(hdr.get("OVERSAMP", oversample))
            if "DZXR0" in hdr:
                xr = (hdr["DZXR0"], hdr["DZXR1"])
                yr = (hdr["DZYR0"], hdr["DZYR1"])
                x0, y0 = hdr["DZSECX0"], hdr["DZSECY0"]
            else:
                x0, y0 = xin[0] + i * size_x, yin[0] + j * size_y
                dx, dy = _integer_offsets(directory)
                xr = (-int(np.min(dx)) + margin, size_x - int(np.max(dx)) - 1)
                yr = (-int(np.min(dy)) + margin, size_y - int(np.max(dy)) - 1)
            core = ((hdr["DZCORX0"], hdr["DZCORX1"], hdr["DZCORY0"], hdr["DZCORY1"]) if "DZCORX0" in hdr else None)
            sec = Section(label, directory, ofile, x0, y0, xr, yr, os_, core)
            # The file holds the transpose of the [x, y] array, so NAXIS1 is Dazzle's x and NAXIS2 its y.
            # (The comparison was the wrong way round; it only showed with sections that are not square,
            # which overlapping sections at the detector edges are.)
            if (hdr["NAXIS1"], hdr["NAXIS2"]) != (sec.shape_pixels[0] * os_, sec.shape_pixels[1] * os_):
                raise ValueError(f"{ofile}: shape {(hdr['NAXIS1'], hdr['NAXIS2'])} does not match the reconstructed "
                                 f"output range {sec}; check input_xrange, input_yrange, image_splits and expand_factor "
                                 f"in the configuration.")
            sections.append(sec)

    if not sections:
        raise FileNotFoundError(f"No oversampled images found for output_dir {config['output_dir']}.")
    return sections


def _integer_offsets(directory: str):
    cat = os.path.join(directory, "image_catalogue.fits")
    if os.path.isfile(cat):
        t = Table.read(cat)
        return np.asarray(t["dx_int"]), np.asarray(t["dy_int"])
    files = _difference_images(directory)
    if not files:
        raise FileNotFoundError(f"Cannot determine the image offsets for {directory}: no image_catalogue.fits "
                                f"and no difference images.")
    h = [fits.getheader(f) for f in files]
    return np.array([x["DX_INT"] for x in h]), np.array([x["DY_INT"] for x in h])


def _difference_images(directory: str) -> list[str]:
    files = glob.glob(f"{directory}/d_[0-9][0-9]_*.fits")
    if not files:
        return []
    last = max(re.match(r"d_(\d\d)_", os.path.basename(f)).group(1) for f in files)
    return sorted(f for f in files if os.path.basename(f).startswith(f"d_{last}_"))


def load_oversampled(section: Section) -> np.ndarray:
    """The oversampled image of a section, indexed [x, y] (Dazzle's convention)."""
    return np.ascontiguousarray(fits.getdata(section.oversampled_file).T, dtype=np.float32)


def coverage(section: Section, stride: int = None) -> np.ndarray:
    """
    Fraction of input images with a usable (non-zero weight) pixel at each reference pixel of the
    section's output range, indexed [x, y]. Low values mark saturated stars, bad columns, etc.

    Read from coverage.fits if test_difference_images.py wrote one, else computed from the weights
    (INV_VAR) of the difference images, using every stride-th image.
    """

    cfile = os.path.join(section.directory, "coverage.fits")
    if os.path.isfile(cfile):
        return np.ascontiguousarray(fits.getdata(cfile).T, dtype=np.float32)

    files = _difference_images(section.directory)
    if not files:
        raise FileNotFoundError(f"No coverage.fits or difference images in {section.directory}")
    if stride is None:
        stride = max(1, len(files) // 100)
    nx, ny = section.shape_pixels
    count = np.zeros((nx, ny), dtype=np.float32)
    n = 0
    for f in files[::stride]:
        with fits.open(f, memmap=True) as h:
            dxi, dyi = int(h[0].header["DX_INT"]), int(h[0].header["DY_INT"])
            w = h["INV_VAR"].data  # [y, x]
            xs = slice(section.xrange[0] + dxi, section.xrange[1] + dxi)
            ys = slice(section.yrange[0] + dyi, section.yrange[1] + dyi)
            count += (np.asarray(w[ys, xs]).T > 0)
        n += 1
    return count / n


# --------------------------------------------------------------------------------------------------
#  Star finding and cut-outs
# --------------------------------------------------------------------------------------------------

class StarStamps:
    """Cut-outs of PSF stars from all sections (arrays over stars), plus their neighbours."""

    def __init__(self, half_width: int, margin: int, oversample: int):
        self.H = half_width        # samples
        self.m = margin            # samples
        self.os = oversample
        self.raw = []              # (2H+2m+1)^2 cut-outs
        self.cover = []            # same shape: coverage at each sample (nearest pixel)
        self.centre = []           # (cx, cy): star centre in samples relative to the cut-out centre
        self.position = []         # detector (x, y) of the star
        self.neighbours = []       # arrays (n, 3): (cx, cy) relative to the cut-out centre in samples, height
        self.section = []
        self.peak = []
        self.noise = []            # sample noise estimate near the star (data units)

    def __len__(self):
        return len(self.raw)


def _centroid(img: np.ndarray, cx: float, cy: float, r: float):
    """Centroid of the positive part of img within r samples of (cx, cy) (relative to the array centre)."""
    n = img.shape[0] // 2
    u = np.arange(img.shape[0]) - n
    X, Y = np.meshgrid(u, u, indexing="ij")
    sel = (X - cx) ** 2 + (Y - cy) ** 2 <= r * r
    w = np.clip(img, 0, None) * sel
    s = w.sum()
    if s <= 0:
        return cx, cy
    return float((w * X).sum() / s), float((w * Y).sum() / s)


def find_stars(section: Section, params: dict, Z: np.ndarray = None, cov: np.ndarray = None,
               stamps: StarStamps = None, verbose: bool = True) -> StarStamps:
    """Select PSF stars in one section and add their cut-outs to stamps (created if None)."""

    p = {**DEFAULTS, **(params or {})}
    os_ = section.oversample
    H = int(round(p["half_width"] * os_))
    m = 2 * os_
    if stamps is None:
        stamps = StarStamps(H, m, os_)
    if Z is None:
        Z = load_oversampled(section)
    if cov is None:
        cov = coverage(section, p["coverage_stride"])

    # Pixel-centre samples: sample index os/2 + os*i is at reference pixel xrange[0] + i
    R = Z[os_ // 2::os_, os_ // 2::os_].astype(np.float64)
    bg = median_filter(R, size=25, mode="nearest")
    S = R - bg
    noise = 1.4826 * np.median(np.abs(S - np.median(S)))
    # local maxima over 3 x 3 pixels (a larger window hides faint neighbours next to brighter stars)
    is_peak = (maximum_filter(S, size=3, mode="nearest") == S) & (S > p["detect_nsigma"] * noise) & (cov > 0.5)
    pi, pj = np.nonzero(is_peak)
    h = S[pi, pj]

    # refine peak positions to sample resolution (centroid within 1 pixel on the oversampled image)
    def to_sample(i, j):
        return os_ // 2 + os_ * i, os_ // 2 + os_ * j

    nx_s, ny_s = Z.shape
    reach = H + m
    order = np.argsort(-h)
    chosen = 0
    n_reject = dict(edge=0, coverage=0, crowded=0, faint=0, bright=0)
    for k in order:
        if chosen >= p["max_stars_per_section"]:
            break
        if h[k] < p["psf_snr_min"] * noise:
            n_reject["faint"] += 1
            continue
        if p["psf_peak_max"] is not None and R[pi[k], pj[k]] > p["psf_peak_max"]:
            n_reject["bright"] += 1
            continue
        Ia, Ja = to_sample(pi[k], pj[k])
        if Ia - reach < 0 or Ja - reach < 0 or Ia + reach >= nx_s or Ja + reach >= ny_s:
            n_reject["edge"] += 1
            continue
        c = cov[max(0, pi[k] - 2):pi[k] + 3, max(0, pj[k] - 2):pj[k] + 3]
        if c.min() < p["min_coverage"]:
            n_reject["coverage"] += 1
            continue
        d = np.hypot(pi - pi[k], pj - pj[k])
        close = (d > 0) & (d <= p["isolation_radius"]) & (h > p["isolation_fraction"] * h[k])
        if close.any():
            n_reject["crowded"] += 1
            continue

        raw = Z[Ia - reach:Ia + reach + 1, Ja - reach:Ja + reach + 1].astype(np.float32)
        cx, cy = _centroid(raw - bg[pi[k], pj[k]], 0.0, 0.0, 1.5 * os_)
        cx, cy = _centroid(raw - bg[pi[k], pj[k]], cx, cy, 1.5 * os_)

        # neighbours within the cut-out (plus the reach of their subtraction), positions in samples
        near = (d > 0) & (np.abs(pi - pi[k]) * os_ <= reach + p["neighbour_subtract_radius"] * os_) & \
               (np.abs(pj - pj[k]) * os_ <= reach + p["neighbour_subtract_radius"] * os_)
        nb = []
        for q in np.flatnonzero(near):
            Iq, Jq = to_sample(pi[q], pj[q])
            ncx, ncy = float(Iq - Ia), float(Jq - Ja)
            if abs(ncx) + os_ < reach and abs(ncy) + os_ < reach:  # refine if its core is inside the cut-out
                ncx, ncy = _centroid(raw - bg[pi[k], pj[k]], ncx, ncy, 1.0 * os_)
            nb.append((ncx, ncy, h[q]))

        # coverage at every sample of the cut-out (nearest reference pixel)
        ci = np.clip(np.floor((np.arange(Ia - reach, Ia + reach + 1)) / os_).astype(int), 0, cov.shape[0] - 1)
        cj = np.clip(np.floor((np.arange(Ja - reach, Ja + reach + 1)) / os_).astype(int), 0, cov.shape[1] - 1)

        stamps.raw.append(raw)
        stamps.cover.append(cov[np.ix_(ci, cj)].astype(np.float32))
        stamps.centre.append((cx, cy))
        stamps.position.append(tuple(float(v) for v in section.sample_to_detector(Ia + cx, Ja + cy)))
        stamps.neighbours.append(np.array(nb, dtype=float).reshape(-1, 3))
        stamps.section.append(section.label)
        stamps.peak.append(float(h[k]))
        stamps.noise.append(float(noise))
        chosen += 1

    if verbose:
        print(f"{section.label}: {len(pi)} peaks, {chosen} PSF stars "
              f"(rejected: {', '.join(f'{v} {k}' for k, v in n_reject.items() if v)})")
    return stamps


# --------------------------------------------------------------------------------------------------
#  The spatially variable model
# --------------------------------------------------------------------------------------------------

class EPSFModel:
    """ePSF samples as polynomials in detector position: psf(x, y) = sum_t coeffs[t] * term_t(x, y)."""

    def __init__(self, coeffs: np.ndarray, degree: int, centre: tuple, scale: tuple, oversample: int):
        self.coeffs = coeffs              # (n_terms, n, n), indexed [term, x, y]
        self.degree = int(degree)
        self.centre = tuple(float(v) for v in centre)
        self.scale = tuple(float(v) for v in scale)
        self.oversample = int(oversample)

    @staticmethod
    def exponents(degree: int):
        return [(a, d - a) for d in range(degree + 1) for a in range(d, -1, -1)]

    @staticmethod
    def terms(x, y, degree: int, centre, scale) -> np.ndarray:
        u = (np.atleast_1d(np.asarray(x, dtype=float)) - centre[0]) / scale[0]
        v = (np.atleast_1d(np.asarray(y, dtype=float)) - centre[1]) / scale[1]
        return np.stack([u ** a * v ** b for a, b in EPSFModel.exponents(degree)], axis=-1)

    def __call__(self, x: float, y: float) -> np.ndarray:
        t = self.terms(x, y, self.degree, self.centre, self.scale)[0]
        return np.tensordot(t, self.coeffs, axes=(0, 0))

    def evaluate_many(self, xy: np.ndarray) -> np.ndarray:
        T = self.terms(xy[:, 0], xy[:, 1], self.degree, self.centre, self.scale)
        return np.tensordot(T, self.coeffs, axes=(1, 0))


def _fit_model(P: np.ndarray, W: np.ndarray, xy: np.ndarray, degree: int, centre, scale, os_: int,
               chunk: int = 4096, damping: float = 1e-3) -> EPSFModel:
    """
    Weighted least-squares fit of every sample of the stamps P (n_stars, n, n) as a polynomial of
    detector position, one set of normal equations per sample (batched).

    The non-constant terms are damped (ridge of `damping` x the total weight), so that where the stars
    constrain the variation poorly the model tends to a constant instead of extrapolating wildly; with
    stars spread over the detector the damping changes the fitted variation by about 1%. Samples with
    fewer than 3 x (number of terms) contributing stars are fitted by a constant only.
    """

    n_s, n, _ = P.shape
    T = EPSFModel.terms(xy[:, 0], xy[:, 1], degree, centre, scale)  # (n_s, n_t)
    n_t = T.shape[1]
    Pf = P.reshape(n_s, -1)
    Wf = W.reshape(n_s, -1)
    TT = (T[:, :, None] * T[:, None, :]).reshape(n_s, n_t * n_t)
    coeffs = np.zeros((n_t, n * n))
    for s in range(0, n * n, chunk):
        w = Wf[:, s:s + chunk].astype(np.float64)
        A = (w.T @ TT).reshape(-1, n_t, n_t)
        b = (w * Pf[:, s:s + chunk]).T @ T
        count = np.count_nonzero(w, axis=0)
        good = count >= 3 * n_t
        lone = ~good & (count >= 3)
        d = np.full(n_t, damping)
        d[0] = 1e-12
        ridge = A[:, 0, 0][:, None, None] * np.diag(d)[None, :, :]
        sol = np.zeros((A.shape[0], n_t))
        if good.any():
            sol[good] = np.linalg.solve(A[good] + ridge[good], b[good][:, :, None])[:, :, 0]
        if lone.any():
            sol[lone, 0] = b[lone, 0] / A[lone, 0, 0]
        coeffs[:, s:s + chunk] = sol.T
    return EPSFModel(coeffs.reshape(n_t, n, n), degree, centre, scale, os_)


def _bspline_weights(f: float) -> np.ndarray:
    """Cubic B-spline weights of the 4 coefficients around a point at fractional position f in [0, 1)."""
    return np.array([(1 - f) ** 3, 3 * f ** 3 - 6 * f ** 2 + 4, -3 * f ** 3 + 3 * f ** 2 + 3 * f + 1, f ** 3]) / 6.0


def _translate(coef: np.ndarray, ax: float, ay: float, n_out: int, fill: str) -> np.ndarray:
    """
    out[i, j] = cubic spline with coefficients `coef` evaluated at (i + ax, j + ay), for i, j < n_out.
    A pure translation, so the spline weights are the same everywhere: done as 4 shifted slices per axis.
    fill: 'zero' (outside the array the spline is 0) or 'nearest' (edge coefficients repeated).
    """
    out = coef
    for axis, a in ((0, ax), (1, ay)):
        a0 = int(np.floor(a))
        w = _bspline_weights(a - a0)
        lo = a0 - 1                     # first coefficient index needed
        hi = a0 + 2 + n_out             # one past the last
        n_in = out.shape[axis]
        pad = (max(0, -lo), max(0, hi - n_in))
        if pad != (0, 0):
            widths = [(0, 0), (0, 0)]
            widths[axis] = pad
            out = np.pad(out, widths, mode="constant" if fill == "zero" else "edge")
            lo += pad[0]
        sl = [slice(None), slice(None)]
        acc = 0.0
        for t in range(4):
            sl[axis] = slice(lo + t, lo + t + n_out)
            acc = acc + w[t] * out[tuple(sl)]
        out = acc
    return out


def _resample(raw_coef: np.ndarray, cx: float, cy: float, H: int, m: int) -> np.ndarray:
    """Sample the (spline-filtered) cut-out on the (2H+1)^2 grid centred on (cx, cy) (samples, relative
    to the cut-out centre)."""
    return _translate(raw_coef, m + cx, m + cy, 2 * H + 1, "nearest")


def _shifted_model(model_coef: np.ndarray, H: int, size: int, ox: float, oy: float) -> np.ndarray:
    """The model (spline coefficients on its (2H+1)^2 grid, centre at index H) evaluated on a size x size
    cut-out grid (centre at index size // 2) for a star at offset (ox, oy) samples from the cut-out centre.
    Zero outside the model's support."""
    c = size // 2
    return _translate(model_coef, H - c - ox, H - c - oy, size, "zero")


def build_epsf(stamps: StarStamps, params: dict = None, detector_extent: tuple = None,
               verbose: bool = True) -> tuple:
    """
    Fit the spatially variable ePSF to the PSF-star cut-outs. Returns (model, star_table).

    detector_extent: ((x_min, x_max), (y_min, y_max)) used to normalise the polynomial coordinates
    (default: the range of the star positions).
    """

    p = {**DEFAULTS, **(params or {})}
    H, m, os_ = stamps.H, stamps.m, stamps.os
    n = 2 * H + 1
    size = 2 * (H + m) + 1
    n_s = len(stamps)
    if n_s == 0:
        raise ValueError("No PSF stars.")

    xy = np.array(stamps.position)
    if detector_extent is None:
        detector_extent = ((xy[:, 0].min(), xy[:, 0].max()), (xy[:, 1].min(), xy[:, 1].max()))
    centre = (0.5 * (detector_extent[0][0] + detector_extent[0][1]), 0.5 * (detector_extent[1][0] + detector_extent[1][1]))
    scale = (max(1.0, 0.5 * (detector_extent[0][1] - detector_extent[0][0])),
             max(1.0, 0.5 * (detector_extent[1][1] - detector_extent[1][0])))

    degree = int(p["degree"])
    while degree > 0 and n_s < 8 * len(EPSFModel.exponents(degree)):
        degree -= 1
    if degree != p["degree"] and verbose:
        print(f"Only {n_s} PSF stars: using degree {degree} for the spatial variation.")

    k = np.arange(-H, H + 1, dtype=float)
    R2 = (k[:, None] ** 2 + k[None, :] ** 2) / os_ ** 2      # squared radius (pixels^2) on the ePSF grid
    kk = np.arange(size, dtype=float) - size // 2              # cut-out sample offsets from its centre
    support = R2 <= p["half_width"] ** 2

    raw_coef = [spline_filter(r.astype(np.float64), order=3, mode="nearest") for r in stamps.raw]
    centres = np.array(stamps.centre, dtype=float)
    used = np.ones(n_s, dtype=bool)

    # ---------------- first model: neighbours masked, background from an annulus
    P = np.zeros((n_s, n, n), dtype=np.float32)
    W = np.zeros((n_s, n, n), dtype=np.float32)
    flux = np.zeros(n_s)
    bkg = np.zeros(n_s)
    sig = np.zeros(n_s)
    for s in range(n_s):
        cx, cy = centres[s]
        st = _resample(raw_coef[s], cx, cy, H, m)
        cv = _resample(stamps.cover[s].astype(np.float64), cx, cy, H, m)
        mask = support & (cv >= p["min_coverage"])
        for (ncx, ncy, nh) in stamps.neighbours[s]:
            r = p["initial_mask_radius"] * (2.0 if nh > stamps.peak[s] else 1.0)
            mask &= ((k[:, None] - (ncx - cx)) ** 2 + (k[None, :] - (ncy - cy)) ** 2) / os_ ** 2 > r * r
        ann = mask & (R2 >= p["background_radii"][0] ** 2) & (R2 <= p["background_radii"][1] ** 2)
        vals = st[ann]
        b = np.median(vals) if vals.size > 20 else np.median(st[mask & (R2 > 25)])
        sd = 1.4826 * np.median(np.abs(vals - b)) if vals.size > 20 else stamps.noise[s]
        core = mask & (R2 <= p["fit_radius"] ** 2)
        F = (st[core] - b).sum() / os_ ** 2
        if not np.isfinite(F) or F <= 0:
            used[s] = False
            continue
        P[s] = (st - b) / F
        W[s] = mask
        flux[s], bkg[s], sig[s] = F, b, max(sd, 1e-6 * F) / F

    model = None
    star_rms = np.full(n_s, np.nan)
    for it in range(p["n_iter"] + 1):

        # ----- fit, with per-star weights (inverse variance of the normalised stamp, so bright stars count
        # most) and sample clipping. No star may weigh more than max_weight_ratio times a typical one.
        used &= np.isfinite(sig) & (sig > 0) & (W.reshape(n_s, -1).sum(axis=1) > 20)

        def star_weights():
            floor = np.median(sig[used]) / np.sqrt(p["max_weight_ratio"]) if used.any() else 1.0
            return np.where(used, 1.0 / np.maximum(sig, floor) ** 2, 0.0)

        wstar = star_weights()
        Wt = W * wstar[:, None, None].astype(np.float32)
        for _ in range(2):
            model = _fit_model(P, Wt, xy, degree, centre, scale, os_)
            M = model.evaluate_many(xy).astype(np.float32)
            for s in np.flatnonzero(used):
                r = (P[s] - M[s])[W[s] > 0]
                if r.size < 20:
                    star_rms[s] = np.inf
                    continue
                # noise of this star's normalised stamp: robust scatter of its residuals
                sig[s] = max(1.4826 * np.median(np.abs(r - np.median(r))), 1e-9)
                star_rms[s] = np.sqrt(np.mean(np.clip(r / sig[s], -p["clip"], p["clip"]) ** 2))
            wstar = star_weights()
            bad = np.abs(P - M) > p["clip"] * sig[:, None, None]
            Wt = np.where(bad, 0.0, W) * wstar[:, None, None]
        med = np.nanmedian(star_rms[used])
        norm = model(*centre).sum() / os_ ** 2
        core_norm = model(*centre)[R2 <= p["fit_radius"] ** 2].sum() / os_ ** 2
        poor = used & (star_rms > p["star_clip"] * med)
        if verbose:
            print(f"ePSF iteration {it}: {used.sum()} stars, degree {degree}; median residual rms "
                  f"{med:.2f} (clipped, in units of each star's robust scatter); rejecting {poor.sum()} stars; "
                  f"sum within {p['half_width']:g} px / within {p['fit_radius']:g} px = {norm / core_norm:.3f}")
        used &= ~poor

        if it == p["n_iter"]:
            break

        # ----- refine every star with the current model
        #   1. position and flux: fit the star's core (neighbours reaching into it modelled), twice
        #   2. neighbour fluxes: joint fit over the cores of the star and its neighbours
        #   3. subtract the neighbours; background = robust median of what is left in an outer annulus
        #      (independent of the model's wings, so there is no feedback between background and wings)
        #   4. star flux from its core, with that background; new normalised stamp
        for s in np.flatnonzero(used):
            Ms = model(*xy[s])
            Ms_coef = spline_filter(Ms * support, order=3, mode="constant")
            raw = stamps.raw[s].astype(np.float64)
            okc = stamps.cover[s] >= p["min_coverage"]
            cx, cy = centres[s]
            nbs = stamps.neighbours[s]
            nb_models = []
            for (ncx, ncy, nh) in nbs:
                nm = _shifted_model(Ms_coef, H, size, ncx, ncy)
                nm *= ((kk[:, None] - ncx) ** 2 + (kk[None, :] - ncy) ** 2) / os_ ** 2 <= p["neighbour_subtract_radius"] ** 2
                nb_models.append(nm)
            ncores = np.zeros((size, size), dtype=bool)
            for (ncx, ncy, nh) in nbs:
                ncores |= ((kk[:, None] - ncx) ** 2 + (kk[None, :] - ncy) ** 2) / os_ ** 2 <= 1.5 ** 2

            F = np.nan
            for _ in range(2):
                core = (((kk[:, None] - cx) ** 2 + (kk[None, :] - cy) ** 2) / os_ ** 2 <= p["fit_radius"] ** 2) & okc
                star = _shifted_model(Ms_coef, H, size, cx, cy)
                gx, gy = np.gradient(star)
                cols = [star, -gx, -gy, np.ones_like(star)] + [nm for nm in nb_models if np.any(nm[core] != 0)]
                A = np.stack([c[core] for c in cols], axis=1)
                try:
                    sol, *_ = np.linalg.lstsq(A, raw[core], rcond=None)
                except np.linalg.LinAlgError:
                    break
                F = sol[0]
                if not np.isfinite(F) or F <= 0:
                    break
                cx += float(np.clip(sol[1] / F, -3, 3))
                cy += float(np.clip(sol[2] / F, -3, 3))
            if not np.isfinite(F) or F <= 0 or abs(cx) > 2 * os_ or abs(cy) > 2 * os_:
                used[s] = False
                continue
            F_core = F

            # neighbour fluxes from the cores of the star and the neighbours
            star = _shifted_model(Ms_coef, H, size, cx, cy)
            core = (((kk[:, None] - cx) ** 2 + (kk[None, :] - cy) ** 2) / os_ ** 2 <= p["fit_radius"] ** 2) & okc
            region = (core | ncores) & okc
            cols = [star, np.ones_like(star)] + nb_models
            A = np.stack([c[region] for c in cols], axis=1)
            sol = np.zeros(A.shape[1])
            live = np.any(A != 0, axis=0)
            sol[live], *_ = np.linalg.lstsq(A[:, live], raw[region], rcond=None)
            clean = raw.copy()
            for f_n, nm in zip(sol[2:], nb_models):
                clean -= f_n * nm

            # background: robust median of the cleaned stamp in the outer annulus
            r2s = ((kk[:, None] - cx) ** 2 + (kk[None, :] - cy) ** 2) / os_ ** 2
            nmask = np.ones((size, size), dtype=bool)
            for (ncx, ncy, nh) in nbs:
                nmask &= ((kk[:, None] - ncx) ** 2 + (kk[None, :] - ncy) ** 2) / os_ ** 2 > p["neighbour_mask_radius"] ** 2
            ann = (r2s >= p["background_radii"][0] ** 2) & (r2s <= p["background_radii"][1] ** 2) & okc & nmask
            if ann.sum() < 50:
                used[s] = False
                continue
            b = float(np.median(clean[ann]))

            # flux from the core with that background
            F = float(np.sum(star[core] * (clean[core] - b)) / np.sum(star[core] ** 2))
            if not np.isfinite(F) or F <= 0 or not (0.5 < F / F_core < 2.0):
                used[s] = False   # inconsistent fits: probably a blend
                continue

            st = _resample(spline_filter(clean, order=3, mode="nearest"), cx, cy, H, m)
            cv = _resample(stamps.cover[s].astype(np.float64), cx, cy, H, m)
            mask = support & (cv >= p["min_coverage"])
            for (ncx, ncy, nh) in nbs:
                mask &= ((k[:, None] - (ncx - cx)) ** 2 + (k[None, :] - (ncy - cy)) ** 2) / os_ ** 2 > p["neighbour_mask_radius"] ** 2
            vals = clean[ann] - b
            sd = 1.4826 * np.median(np.abs(vals - np.median(vals)))
            P[s] = (st - b) / F
            W[s] = mask
            centres[s] = (cx, cy)
            flux[s], bkg[s], sig[s] = F, b, max(sd, 1e-6 * F) / F
        xy = np.array([stamps.position[s] if not used[s] else
                       _position_from_centre(stamps, s, centres[s]) for s in range(n_s)])

    build_epsf.last = dict(P=P, W=W, sig=sig, flux=flux, background=bkg, centres=centres)  # for diagnostics
    table = Table(dict(section=np.array(stamps.section), x=xy[:, 0], y=xy[:, 1], flux=flux, background=bkg,
                       peak_snr=np.array(stamps.peak) / np.array(stamps.noise), residual_rms=star_rms,
                       n_neighbours=[len(v) for v in stamps.neighbours], used=used))
    return model, table


def _position_from_centre(stamps: StarStamps, s: int, centre) -> tuple:
    """Detector position of star s for a refined centre (samples relative to its cut-out centre)."""
    c0 = stamps.centre[s]
    x0, y0 = stamps.position[s]
    return (x0 + (centre[0] - c0[0]) / stamps.os, y0 + (centre[1] - c0[1]) / stamps.os)


# --------------------------------------------------------------------------------------------------
#  Output
# --------------------------------------------------------------------------------------------------

def _recentre_normalise(psf: np.ndarray, os_: int, half_width: float, centroid_radius: float = 1.5) -> np.ndarray:
    """Shift an ePSF so that its centroid within centroid_radius pixels is at the centre, set it to zero
    beyond half_width pixels, and normalise it to sum os**2."""
    n = psf.shape[0] // 2
    for _ in range(3):
        cx, cy = _centroid(psf, 0.0, 0.0, centroid_radius * os_)
        if abs(cx) < 1e-3 and abs(cy) < 1e-3:
            break
        coef = spline_filter(psf, order=3, mode="constant")
        k = np.arange(psf.shape[0], dtype=float)
        X, Y = np.meshgrid(k + cx, k + cy, indexing="ij")
        psf = map_coordinates(coef, [X, Y], order=3, prefilter=False, mode="constant", cval=0.0)
    k = np.arange(-n, n + 1)
    psf = psf * ((k[:, None] ** 2 + k[None, :] ** 2) <= (half_width * os_) ** 2)
    total = psf.sum()
    if not np.isfinite(total) or total <= 0.2 * os_ ** 2:
        raise ValueError(f"ePSF sums to {total:.3g} (expected about {os_ ** 2}): its wings are badly biased, "
                         f"probably by the background estimate. Try a smaller half_width.")
    return psf * (os_ ** 2 / total)


def grid_positions(extent: tuple, n: int) -> np.ndarray:
    xs = np.linspace(extent[0][0], extent[0][1], n)
    ys = np.linspace(extent[1][0], extent[1][1], n)
    return np.array([(x, y) for y in ys for x in xs])


def write_epsf_grid(f_name: str, model: EPSFModel, positions: np.ndarray, half_width: float,
                    meta: dict = None) -> np.ndarray:
    """
    Write the ePSF at the given detector positions as a WebbPSF-format grid (read by
    dazzle.photometry.read_psf_grid / photutils GriddedPSFModel.read(..., format='webbpsf')).

    The planes are stored [y, x] with x = detector x (FITS NAXIS1), i.e. *not* transposed like the
    original WebbPSF convention assumed by dazzle.photometry; the header keyword DZEPSF marks this and
    photometry.psf_axes_swapped() reads it.
    """
    cube = np.array([_recentre_normalise(model(*xy), model.oversample, half_width).T for xy in positions])
    hdr = fits.Header()
    hdr["OVERSAMP"] = (model.oversample, "oversampling factor")
    hdr["DET_SAMP"] = (model.oversample, "")
    hdr["NUM_PSFS"] = (len(positions), "number of ePSFs in the grid")
    for i, (x, y) in enumerate(positions):
        hdr[f"DET_YX{i}"] = (f"({y:.1f}, {x:.1f})", "detector position (y, x) of this ePSF")
    hdr["DZEPSF"] = (True, "empirical ePSF from Dazzle oversampled images")
    hdr["DZORIENT"] = ("DIRECT", "plane axes: [detector y, detector x]")
    hdr["HALFWID"] = (half_width, "[pix] ePSF half-width; normalised within it")
    hdr["DEGREE"] = (model.degree, "polynomial degree of the spatial variation")
    for k, v in (meta or {}).items():
        hdr[k[:8].upper()] = v
    hdul = fits.HDUList([fits.PrimaryHDU(cube.astype(np.float32), header=hdr)])
    ch = fits.Header()
    ch["DEGREE"] = model.degree
    ch["XCEN"], ch["YCEN"] = model.centre
    ch["XSCALE"], ch["YSCALE"] = model.scale
    ch["COMMENT"] = "ePSF(x, y) = sum_t COEFFS[t] * u^a v^b, u = (x - XCEN) / XSCALE, v = (y - YCEN) / YSCALE"
    ch["COMMENT"] = "terms t in the order (a, b) = " + str(EPSFModel.exponents(model.degree))
    hdul.append(fits.ImageHDU(np.transpose(model.coeffs, (0, 2, 1)).astype(np.float32), header=ch, name="COEFFS"))
    hdul.writeto(f_name, overwrite=True)
    return cube


def plot_epsf(f_name: str, cube: np.ndarray, positions: np.ndarray, table: Table, os_: int) -> None:
    """Diagnostic plot: the ePSF across the detector (log scale), its difference from the central ePSF,
    and the PSF stars. The ePSF panels are arranged like the detector (x to the right, y up)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = int(round(np.sqrt(len(positions))))
    xs = np.unique(np.round(positions[:, 0], 3))
    ys = np.unique(np.round(positions[:, 1], 3))
    ref = cube[int(np.argmin(np.hypot(positions[:, 0] - positions[:, 0].mean(), positions[:, 1] - positions[:, 1].mean())))]
    h = min(cube.shape[1] // 2, 4 * os_)
    c = cube.shape[1] // 2
    sl = slice(c - h, c + h + 1)
    vmin = np.log10(1e-3 * ref.max())
    vmax = np.log10(ref.max())
    lim = 0.05 * ref.max()

    fig = plt.figure(figsize=(18, 6.4))
    sub = fig.subfigures(1, 3, width_ratios=[1, 1, 1.25], wspace=0.02)
    for k, (sf, title) in enumerate(((sub[0], "ePSF (log, central 8 x 8 pixels)"),
                                     (sub[1], "ePSF minus central ePSF (+/-5% of peak)"))):
        axes = sf.subplots(n, n, gridspec_kw=dict(wspace=0.04, hspace=0.04))
        sf.suptitle(title, fontsize=11)
        for i, (x, y) in enumerate(positions):
            q = int(np.argmin(np.abs(xs - round(x, 3))))
            r = n - 1 - int(np.argmin(np.abs(ys - round(y, 3))))   # y increases upwards
            ax = axes[r, q]
            if k == 0:
                ax.imshow(np.log10(np.clip(cube[i][sl, sl], 10 ** vmin, None)), origin="lower", cmap="viridis",
                          vmin=vmin, vmax=vmax)
            else:
                ax.imshow((cube[i] - ref)[sl, sl], origin="lower", cmap="RdBu_r", vmin=-lim, vmax=lim)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.text(0.03, 0.03, f"{x:.0f},{y:.0f}", transform=ax.transAxes, fontsize=6,
                    color="white" if k == 0 else "black")
    ax = sub[2].subplots()
    u = np.asarray(table["used"])
    ax.scatter(table["x"][~u], table["y"][~u], s=6, c="lightgrey", label="rejected")
    sc = ax.scatter(table["x"][u], table["y"][u], s=8, c=table["residual_rms"][u], cmap="plasma")
    sub[2].colorbar(sc, ax=ax, label="residual rms (clipped, in units of the star's scatter)")
    ax.set_xlabel("detector x")
    ax.set_ylabel("detector y")
    ax.set_aspect("equal")
    ax.set_title(f"{u.sum()} PSF stars used, {(~u).sum()} rejected", fontsize=11)
    if (~u).any():
        ax.legend(loc="upper right", fontsize=8)
    fig.savefig(f_name, dpi=110)
    plt.close(fig)


def make_epsf(config: dict, params: dict = None, output_dir: str = None, verbose: bool = True) -> dict:
    """
    Build the empirical ePSF for a run of test_difference_images.py.

    params override DEFAULTS (also taken from config["epsf"]). Writes to output_dir (default
    <output_dir>/epsf): epsf_grid.fits, epsf_stars.fits, epsf.png. Returns a dict with the model,
    the star table, the grid positions and the file names.
    """

    p = {**DEFAULTS, **config.get("epsf", {}), **(params or {})}
    sections = sections_from_config(config)
    out = output_dir or os.path.join(config["output_dir"], "epsf")
    os.makedirs(out, exist_ok=True)

    stamps = None
    for sec in sections:
        stamps = find_stars(sec, p, stamps=stamps, verbose=verbose)
    if len(stamps) > p["max_stars"]:
        keep = np.argsort(-np.array(stamps.peak) / np.array(stamps.noise))[:p["max_stars"]]
        for attr in ("raw", "cover", "centre", "position", "neighbours", "section", "peak", "noise"):
            setattr(stamps, attr, [getattr(stamps, attr)[i] for i in keep])

    xin, yin = config["input_xrange"], config["input_yrange"]
    extent = ((xin[0], xin[1] - 1), (yin[0], yin[1] - 1))
    model, table = build_epsf(stamps, p, detector_extent=extent, verbose=verbose)

    positions = grid_positions(extent, int(p["grid"]))
    meta = {"NSTARS": int(np.sum(table["used"]))}
    cat = os.path.join(config["output_dir"], "image_catalogue.fits")
    if os.path.isfile(cat):
        t = Table.read(cat)
        for key, col in (("FILTER", "filter"), ("DETECTOR", "detector")):
            vals = {v.decode() if isinstance(v, bytes) else str(v) for v in t[col]} - {""}
            if len(vals) == 1:
                meta[key] = vals.pop()
    grid_file = os.path.join(out, "epsf_grid.fits")
    cube = write_epsf_grid(grid_file, model, positions, p["half_width"], meta)
    table.write(os.path.join(out, "epsf_stars.fits"), overwrite=True)
    plot_epsf(os.path.join(out, "epsf.png"), cube, positions, table, model.oversample)
    if verbose:
        print(f"ePSF grid ({len(positions)} positions) written to {grid_file}")
    return dict(model=model, table=table, positions=positions, cube=cube, grid_file=grid_file, output_dir=out)
