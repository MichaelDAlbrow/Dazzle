#
#  Dazzle variable-star detection and characterisation
#
#  Finds variables of any kind (periodic, stochastic, single events) in a stack of difference images,
#  measures their light curves and characterises them.
#
#  1. Variability maps (variability_maps). Each difference image is filtered with the PSF, giving at every
#     pixel the flux F_k and uncertainty s_k of a point source centred there in epoch k. In one pass over
#     the epochs, per pixel:
#        chi2      = sum_k d_k^2                      (any variability)
#        lag-1 sum = sum_k d_k d_{k+1}                (variability that is smooth in time)
#     with d_k = clip((F_k - mean) / s_k, -c, c). For noise the lag-1 sum has zero mean and variance
#     about N, so Z = sum / sqrt(N) ~ N(0, 1). Real variables (periodic with periods longer than a few
#     cadences, stochastic, transients) give large positive Z. The clipping (c = 10 by default) is what
#     makes it insensitive to cosmic rays: unclipped, one 300-sigma epoch times its neighbour's noise
#     would add +/-300 to the sum; clipped, a single outlier changes Z by less than 1. The mean must be
#     robust too (otherwise two cosmic rays can shift it by 10 sigma, after which every epoch deviates
#     by the same clipped amount and the lag-1 sum explodes), so three passes: a clipped mean about zero
#     (difference images average zero for constant stars), a clipped mean about that, then the
#     statistics. Z is the detection statistic, in units of its own robust spatial scatter.
#     A second channel, chi2 of the deviations clipped at +/-5 sigma, catches variables whose deviations are
#     not correlated between consecutive epochs (an eclipse shorter than the cadence, very short periods);
#     with that clipping a cosmic ray changes it by about 1.4 sigma (160 epochs) or 0.7 sigma (700).
#  2. Candidates (find_candidates): local maxima of either significance map above a threshold.
#  3. Light curves (measure_candidate): PSF photometry at each candidate on every difference image, the
#     position being refined from the epochs in which the candidate deviates most.
#  4. Characterisation (characterise): variability statistics, a Lomb-Scargle period, a test for a single
#     event (one brightening or dimming), a test for artefacts (variability that follows the sub-pixel
#     dither phase, as residuals of bright stars do), and a class.
#

import numpy as np
from astropy.table import Table
from scipy.ndimage import maximum_filter, uniform_filter1d, binary_dilation, label
from scipy.signal import fftconvolve

from . import photometry

DEFAULTS = dict(
    kernel_radius=4,            # PSF filter half-size (pixels)
    clip=10.0,                  # per-epoch significance is clipped at +/- this for the mean and the lag-1 statistic
    chi2_clip=5.0,              # ... and at +/- this for the chi^2 channel
    threshold=8.0,              # detection: significance of the lag-1 statistic (robust sigma of the map)
    min_separation=3,           # candidates are local maxima within this many pixels
    min_epoch_fraction=0.8,     # ignore pixels covered by fewer than this fraction of the epochs
    border=5,                   # ... and pixels this close to the edge of the stack
    max_candidates=500,         # per section (the most significant)
    brightness="errors",        # measure the significance against stars of similar brightness, estimated from
                                #   "errors" (the source noise in the uncertainties of the difference images),
                                #   or "reference" (the oversampled reference image); "none" to turn off
    min_period_cadences=4.0,    # periodic: the period must be at least this many median cadences
    max_common_period=0.02,     # periodic: a period shared (within 0.5%) by more than this fraction of all the
                                #   periodic candidates of a run (and at least 5) is a systematic: 'common period'
    dither_group_r2=0.5,        # artefact: more than this fraction of the variance explained by the mean flux at
                                #   each distinct dither position (when positions repeat)
    fit_radius=3.0,             # photometry
    stamp_radius=5,
    position_search=1.0,        # pixels around the detection searched for the position
    max_shift=1.0,              # if the refined position is further than this from the detection, the
                                #   refinement has latched onto a neighbour: measure at the detection instead
    fap_max=1e-4,               # periodic: Lomb-Scargle false-alarm probability below this ...
    min_cycles=2.5,             # ... and at least this many cycles within the time span (red noise, e.g.
                                #     stochastic variables, gives spuriously small FAPs at long periods)
    artefact_r2=0.5,            # artefact: more than this fraction of the variance follows the dither phase
    saturation_coverage=0.5,    # saturated cores: pixels covered by fewer than this fraction of the images
    saturation_radius=8.0,      # candidates within saturation_radius + saturation_scale * sqrt(core area)
    saturation_scale=1.5,
    saturation_min_area=4,      # saturated cores: low-coverage regions of at least this many pixels       #   pixels of a saturated core are flagged 'near saturated star'
    variable_z_lag=10.0,        # class 'variable': light-curve lag-1 statistic above this (in real data, residual
                                #   correlated noise reaches 5-7), or chi2nu > 2 with 3 outlying epochs
    periodic_z_lag=3.0,         # class 'periodic' also needs z_lag above this, or a light curve with dips
    cutout_half_width=20.0,     # plots: cutout of the oversampled reference, native pixels each side of the star
    sample_coverage=0.99,       # stars that set the normal level: measured in at least this fraction of the images
    min_points_fraction=0.5,    # fewer valid epochs than this fraction of the images: 'too few points'
    chi2_log=True,              # brightness normalisation of chi^2 in log10 where the typical chi2nu is above
                                #   2-4 (bright stars: their scatter in chi^2 is multiplicative)
)


# --------------------------------------------------------------------------------------------------
#  1. Variability maps
# --------------------------------------------------------------------------------------------------

def psf_kernel(psf_file: str | None, x_det: float, y_det: float, radius: int = 4, swap_axes: bool = None) -> np.ndarray:
    """
    The ePSF at detector position (x_det, y_det) sampled at whole-pixel offsets from its centre,
    (2 radius + 1)^2, indexed [x, y]. A Gaussian (sigma 1 pixel) if psf_file is None.
    """
    offs = np.arange(-radius, radius + 1, dtype=float)
    if psf_file is None:
        k = np.exp(-0.5 * (offs[:, None] ** 2 + offs[None, :] ** 2))
        return k / k.sum()
    grid = photometry.read_psf_grid(psf_file)
    swap = photometry.psf_axes_swapped(psf_file) if swap_axes is None else swap_axes
    sp = photometry.StarPSF(grid, x_det, y_det, half_width=radius + 1.0, swap_axes=swap)
    return sp.stamps(offs[None, :], offs[None, :])[0]


def _frame(images):
    dxi = np.array([im.dx_int for im in images])
    dyi = np.array([im.dy_int for im in images])
    return int(dxi.min()), int(dxi.max()), int(dyi.min()), int(dyi.max())


def _filtered_epochs(images, kernel, shape, dx_max, dy_max, xrange=None, yrange=None):
    """Yield (F, s) for every image: PSF-filtered flux and inverse uncertainty (0 = no data) on the stack frame.
    xrange, yrange: the section's output range (reference pixels); outside it (shifted by each image's
    integer offset) the difference images contain raw data, which is given zero weight."""
    nx, ny = images[0].data.shape
    kf = kernel[::-1, ::-1]
    k2f = (kernel ** 2)[::-1, ::-1]
    F = np.zeros(shape)
    s = np.zeros(shape)
    for im in images:
        w = np.asarray(im.inv_var, dtype=np.float64)
        if xrange is not None and yrange is not None:
            keep = np.zeros_like(w, dtype=bool)
            keep[max(0, xrange[0] + im.dx_int):max(0, xrange[1] + im.dx_int),
                 max(0, yrange[0] + im.dy_int):max(0, yrange[1] + im.dy_int)] = True
            w = np.where(keep, w, 0.0)
        D = np.asarray(im.data, dtype=np.float64)
        num = fftconvolve(D * w, kf, mode="same")
        den = fftconvolve(w, k2f, mode="same")
        pos = den > 0
        good = den > 1e-3 * np.median(den[pos]) if pos.any() else np.zeros_like(pos)
        x0 = dx_max - im.dx_int
        y0 = dy_max - im.dy_int
        sl = (slice(x0, x0 + nx), slice(y0, y0 + ny))
        F[:] = 0.0
        s[:] = 0.0
        F[sl] = np.where(good, num / np.where(good, den, 1.0), 0.0)
        s[sl] = np.where(good, np.sqrt(np.clip(den, 0, None)), 0.0)
        yield F, s


def variability_maps(images: list, kernel: np.ndarray, clip: float = 10.0, chi2_clip: float = 5.0,
                     xrange: tuple = None, yrange: tuple = None, verbose: bool = True) -> dict:
    """
    Per-pixel variability statistics of a time-ordered stack of difference images (photometry.Image),
    on the common frame of the stack (images shifted by their integer offsets). Three passes over the
    images (held in memory): two for a robust (clipped) weighted mean, then the statistics of the clipped
    deviations from it.

    Returns a dict of maps indexed [x, y] (stack frame) and frame information:
        mean     weighted mean PSF flux
        chi2nu   reduced chi^2 about the mean of the deviations clipped at +/- chi2_clip
        z_lag    lag-1 statistic, ~N(0, 1) for noise
        n        number of epochs contributing
        dx_max, dy_max   reference pixel (x, y) = stack pixel - (dx_max, dy_max)
    """

    dx_min, dx_max, dy_min, dy_max = _frame(images)
    nx, ny = images[0].data.shape
    shape = (nx + dx_max - dx_min, ny + dy_max - dy_min)

    # robust mean: clipped weighted mean of the deviations, first about zero, then about that estimate
    # (with, in the second pass, the scatter of the deviations in units of their uncertainties, from their mean
    # absolute value: the clipping limits are scaled by it, so that the light curves of stars with residuals
    # larger than their uncertainties, and of large-amplitude variables, are not clipped)
    mean = np.zeros(shape)
    for _ in range(2):
        S0 = np.zeros(shape)
        S1 = np.zeros(shape)
        A = np.zeros(shape)
        NA = np.zeros(shape)
        for F, s in _filtered_epochs(images, kernel, shape, dx_max, dy_max, xrange, yrange):
            dev = (F - mean) * s
            S0 += s * s
            S1 += np.clip(dev, -clip, clip) * s
            A += np.where(s > 0, np.minimum(np.abs(dev), clip), 0.0)
            NA += s > 0
        with np.errstate(divide="ignore", invalid="ignore"):
            mean = mean + np.where(S0 > 0, S1 / S0, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        scatter = np.maximum(1.0, np.where(NA > 0, 1.2533 * A / np.maximum(NA, 1), 1.0))
    del S0, S1, A, NA
    lag_clip = clip * scatter
    c2_clip = chi2_clip * scatter

    C2 = np.zeros(shape)
    D2 = np.zeros(shape)
    SS = np.zeros(shape)
    N = np.zeros(shape, dtype=np.int32)
    L = np.zeros(shape)
    NP = np.zeros(shape, dtype=np.int32)
    prev = np.zeros(shape)
    for k, (F, s) in enumerate(_filtered_epochs(images, kernel, shape, dx_max, dy_max, xrange, yrange)):
        v = s > 0
        dev = (F - mean) * s
        d = np.where(v, np.clip(dev, -lag_clip, lag_clip), 0.0)
        C2 += np.where(v, np.clip(dev, -c2_clip, c2_clip) ** 2, 0.0)
        D2 += d * d
        SS += s
        N += v
        both = v & (prev != 0)
        L += d * prev
        NP += both
        prev = d.copy()
        prev[~v] = 0.0
        if verbose and (k + 1) % 200 == 0:
            print(f"   {k + 1} of {len(images)} images")

    with np.errstate(divide="ignore", invalid="ignore"):
        chi2nu = np.where(N > 1, C2 / (N - 1), 0.0)
        # lag-1 autocorrelation of the clipped deviations times sqrt(N): ~N(0, 1) for white noise whatever
        # its amplitude, so underestimated uncertainties (e.g. residuals on bright stars) do not raise it
        z_lag = np.where((NP > 0) & (D2 > 0), L / np.where(D2 > 0, D2, 1.0) * (N / np.sqrt(np.maximum(NP, 1))), 0.0)
        s_mean = np.where(N > 0, SS / np.maximum(N, 1), 0.0)

    return dict(mean=mean, chi2nu=chi2nu, z_lag=z_lag, n=N, s_mean=s_mean, n_images=len(images),
                dx_max=dx_max, dy_max=dy_max)


def _background(image: np.ndarray, block: int = 32) -> np.ndarray:
    """Smooth background: medians of block x block pixels (a low percentile in crowded fields would be
    biased; the median of a block is dominated by sky and unresolved light), interpolated."""
    from scipy.ndimage import zoom
    nx, ny = image.shape
    bx, by = max(1, nx // block), max(1, ny // block)
    trimmed = image[:bx * (nx // bx), :by * (ny // by)]
    med = np.median(trimmed.reshape(bx, nx // bx, by, ny // by), axis=(1, 3))
    if bx == 1 and by == 1:
        return np.full_like(image, med[0, 0])
    z = zoom(med, (nx / bx, ny / by), order=1, mode="nearest", grid_mode=True)
    out = np.empty_like(image)
    out[:z.shape[0], :z.shape[1]] = z[:nx, :ny]
    if z.shape[0] < nx:
        out[z.shape[0]:, :] = out[z.shape[0] - 1:z.shape[0], :]
    if z.shape[1] < ny:
        out[:, z.shape[1]:] = out[:, z.shape[1] - 1:z.shape[1]]
    return out


def reference_flux(oversampled: np.ndarray, oversample: int, kernel: np.ndarray, maps: dict,
                   xrange0: int, yrange0: int) -> np.ndarray:
    """
    PSF-filtered flux of the reference image on the stack frame of the maps, the measure of brightness
    against which the variability statistics are normalised. The native-resolution reference is the
    oversampled image sampled at pixel centres (sample oversample * i + oversample // 2 is reference pixel
    output_range[0] + i).
    """
    native = np.asarray(oversampled, dtype=np.float64)[oversample // 2::oversample, oversample // 2::oversample]
    native = native - _background(native)
    filtered = fftconvolve(native, kernel[::-1, ::-1], mode="same") / np.sum(kernel ** 2)
    out = np.zeros(maps["chi2nu"].shape)
    x0, y0 = xrange0 + maps["dx_max"], yrange0 + maps["dy_max"]
    nx = max(0, min(filtered.shape[0], out.shape[0] - x0))
    ny = max(0, min(filtered.shape[1], out.shape[1] - y0))
    out[x0:x0 + nx, y0:y0 + ny] = filtered[:nx, :ny]
    return out


# --------------------------------------------------------------------------------------------------
#  2. Candidates
# --------------------------------------------------------------------------------------------------

def _robust_scale(z: np.ndarray, valid: np.ndarray) -> np.ndarray:
    zv = z[valid]
    med = np.median(zv)
    scale = 1.4826 * np.median(np.abs(zv - med))
    return np.where(valid, (z - med) / scale, 0.0)


def _binned_scale(z: np.ndarray, snr: np.ndarray, valid: np.ndarray, sample: np.ndarray, window: int = 25,
                  quadratic: bool = True, return_median: bool = False):
    """
    (z - median) / robust scatter, both functions of the brightness (reference signal-to-noise ratio snr).
    They are measured on the sample pixels (the centres of stars, and noise peaks on the sky) as
    running medians over `window` neighbours in brightness, interpolated, and applied to every valid pixel.
    Brighter than the brightest sample, the excess of the median and scatter over their faint (noise) values
    is extrapolated as snr**2 if quadratic (residuals proportional to the flux), else held.
    """
    from numpy.lib.stride_tricks import sliding_window_view
    zv, sv = z[sample], snr[sample]
    n = zv.size
    window = int(max(window, n // 40))
    if n < 3 * window:
        r = _robust_scale(z, valid)
        return (r, np.full(z.shape, np.median(z[valid]))) if return_median else r
    order = np.argsort(sv)
    zv, sv = zv[order], sv[order]
    x = np.arcsinh(snr / 2.0)
    xv = np.arcsinh(sv / 2.0)
    zw = sliding_window_view(zv, window)
    med = np.median(zw, axis=1)
    sc = 1.4826 * np.median(np.abs(zw - med[:, None]), axis=1)
    xc = np.median(sliding_window_view(xv, window), axis=1)
    snc = np.median(sliding_window_view(sv, window), axis=1)
    # the faint end (noise peaks): the floor of the scatter and the zero point of the excess
    faint = slice(0, max(1, len(med) // 5))
    m0 = np.median(med[faint])
    s0 = np.median(sc[faint])
    if not s0 > 0:
        s0 = np.min(sc[sc > 0]) if np.any(sc > 0) else 1.0
    sc = np.maximum(sc, s0)
    m_x = np.interp(x, xc, med)
    s_x = np.interp(x, xc, sc)
    if quadratic:
        beyond = x > xc[-1]
        ratio = (np.maximum(snr, 0) / max(snc[-1], 1e-300)) ** 2
        m_x = np.where(beyond, m0 + max(med[-1] - m0, 0.0) * ratio, m_x)
        s_x = np.where(beyond, s0 + max(sc[-1] - s0, 0.0) * ratio, s_x)
    r = np.where(valid, (z - m_x) / s_x, 0.0)
    return (r, m_x) if return_median else r


def brightness_from_errors(maps: dict) -> np.ndarray:
    """
    Brightness of each pixel from the uncertainties of the PSF-filtered difference images: their variance
    (1 / s_mean**2) above its smooth background, relative to that background. The source noise in the input
    uncertainties makes this grow in proportion to the flux of bright stars. Unlike the reference image it
    is not affected by artefacts of the reference model at saturated stars.
    """
    s = maps["s_mean"]
    with np.errstate(divide="ignore"):
        v = np.where(s > 0, 1.0 / np.where(s > 0, s, 1.0) ** 2, np.nan)
    fill = np.nanmedian(v)
    v = np.where(np.isfinite(v), v, fill)
    bkg = _background(v)
    return (v - bkg) / max(float(np.median(bkg)), 1e-300)


def _brightness(maps: dict, p: dict):
    """The brightness proxy for normalising the significances (see DEFAULTS["brightness"]), or None."""
    mode = str(p.get("brightness", "errors")).lower()
    if mode in ("none", "false", "off") or p.get("brightness_normalise", True) is False:
        return None
    if mode == "reference":
        return maps["ref_flux"] * maps["s_mean"] if maps.get("ref_flux") is not None else None
    if "bright" not in maps:
        maps["bright"] = brightness_from_errors(maps)
    return maps["bright"]


def significance_map(maps: dict, params: dict = None) -> tuple:
    """
    (significance, valid, channels, s_lag, s_chi): the larger of the two detection statistics (lag-1 and
    chi^2), each in units of its own robust scatter over the valid region, and which of them is larger
    (0 = lag-1, 1 = chi^2).

    Unless params["brightness"] is "none", the median and scatter of each statistic are measured as functions
    of brightness (from the uncertainties, or from the reference flux), i.e. against stars of similar
    brightness. Then bright stars, whose difference-image residuals exceed their uncertainties
    (PSF and flat-field errors, sub-pixel structure), are not all detected.
    """
    p = {**DEFAULTS, **(params or {})}
    valid = maps["n"] >= p["min_epoch_fraction"] * maps["n_images"]
    b = int(p["border"])
    edge = np.zeros_like(valid)
    edge[b:-b, b:-b] = True
    valid &= edge
    snr = _brightness(maps, p)
    if snr is not None:
        # normal level and scatter of each statistic as functions of brightness, outside saturated-star zones
        size = 2 * int(p["min_separation"]) + 1
        use = valid if maps.get("stats_mask") is None else valid & maps["stats_mask"]
        if use.sum() < 0.5 * valid.sum():
            use = valid   # (most of the section near saturated stars: keep them all)
        # sample: the centres of stars (and, on the sky, noise peaks), where the statistics are not biased
        # upwards as at their own maxima
        # (with every epoch: next to masked regions the uncertainties, and so the apparent brightness, are
        # raised where there is no star)
        full = maps["n"] >= p["sample_coverage"] * maps["n_images"]
        sample = use & full & (maximum_filter(snr, size=size) == snr)
        s_lag = _binned_scale(maps["z_lag"], snr, valid, sample, quadratic=False)
        s_chi, m_chi = _binned_scale(maps["chi2nu"], snr, valid, sample, return_median=True)
        if p["chi2_log"]:
            # where the typical chi^2 is well above 1 (bright stars), its scatter among stars is multiplicative:
            # measure it in log10 there (blended from typical chi2nu 2 to 4)
            s_log = _binned_scale(np.log10(np.maximum(maps["chi2nu"], 0.1)), snr, valid, sample, quadratic=False)
            w = np.clip((m_chi - 2.0) / 2.0, 0.0, 1.0)
            s_chi = (1.0 - w) * s_chi + w * s_log
    else:
        s_lag = _robust_scale(maps["z_lag"], valid)
        s_chi = _robust_scale(maps["chi2nu"], valid)
    channel = (s_chi > s_lag).astype(np.int8)
    return np.maximum(s_lag, s_chi), valid, channel, s_lag, s_chi


def find_candidates(maps: dict, params: dict = None) -> Table:
    """Local maxima of the significance map above the threshold, most significant first, in reference-frame
    pixels. Columns include the significance in each channel."""
    p = {**DEFAULTS, **(params or {})}
    S, valid, channel, s_lag, s_chi = significance_map(maps, p)
    size = 2 * int(p["min_separation"]) + 1
    if _brightness(maps, p) is not None:
        # normalised by brightness, the significance is nearly flat across a star, so its maxima do not mark
        # the star: take the maxima of the statistics themselves (star centres) that are significant
        S = np.where(valid, S, -np.inf)
        # (ranked by the significance in the channel whose maximum it is)
        rank = np.full(S.shape, -np.inf)
        for stat, sig in ((maps["chi2nu"], s_chi), (maps["z_lag"], s_lag)):
            c = valid & (sig >= p["threshold"]) & (maximum_filter(stat, size=size, mode="constant") == stat)
            rank = np.where(c, np.maximum(rank, sig), rank)
        xi, yi = np.nonzero(np.isfinite(rank))
        # one candidate per min_separation: the most significant
        order = np.argsort(-rank[xi, yi])
        taken = np.zeros_like(valid)
        keep = []
        r = int(p["min_separation"])
        for k in order:
            x, y = xi[k], yi[k]
            if taken[x, y]:
                continue
            keep.append(k)
            taken[max(0, x - r):x + r + 1, max(0, y - r):y + r + 1] = True
        # at the star: the maximum of chi^2 (raised by any variability) within min_separation
        peaks = np.zeros_like(valid)
        C = np.where(valid, maps["chi2nu"], -np.inf)
        for k in keep:
            x, y = xi[k], yi[k]
            x0, y0 = max(0, x - r), max(0, y - r)
            box = C[x0:x + r + 1, y0:y + r + 1]
            bx, by = np.unravel_index(np.argmax(box), box.shape)
            peaks[x0 + bx, y0 + by] = True
    else:
        peaks = valid & (S >= p["threshold"]) & (maximum_filter(S, size=size, mode="constant") == S)
    xi, yi = np.nonzero(peaks)
    order = np.argsort(-S[xi, yi])[:p["max_candidates"]]
    xi, yi = xi[order], yi[order]
    return Table(dict(x=xi - maps["dx_max"], y=yi - maps["dy_max"], significance=S[xi, yi],
                      sig_lag=s_lag[xi, yi], sig_chi2=s_chi[xi, yi],
                      channel=np.where(channel[xi, yi] == 1, "chi2", "lag"),
                      z_lag=maps["z_lag"][xi, yi], chi2nu_map=maps["chi2nu"][xi, yi], n_epochs=maps["n"][xi, yi]))


def saturated_zones(coverage: np.ndarray, xrange0: int, yrange0: int, params: dict = None) -> list:
    """
    Saturated cores (connected regions of low coverage) and the radius of the zone around each in which
    difference-image residuals are expected: [(x, y, area, radius)], x, y in reference pixels.
    coverage is indexed [x, y] from reference pixel (xrange0, yrange0).
    """
    from scipy.ndimage import label as _label, center_of_mass
    p = {**DEFAULTS, **(params or {})}
    low = coverage < p["saturation_coverage"]
    lab, n = _label(low)
    if n == 0:
        return []
    idx = np.arange(1, n + 1)
    areas = np.bincount(lab.ravel(), minlength=n + 1)[1:]
    # (small regions are bad pixels and flagged cosmic rays, not saturated stars)
    big = areas >= p["saturation_min_area"]
    if not np.any(big):
        return []
    cms = center_of_mass(low, lab, idx[big])
    return [(cx + xrange0, cy + yrange0, int(a), p["saturation_radius"] + p["saturation_scale"] * np.sqrt(a))
            for (cx, cy), a in zip(cms, areas[big])]


def saturation_distance(x: float, y: float, zones: list) -> tuple:
    """(distance to the nearest saturated core minus its zone radius, that core's area); negative = inside."""
    if not zones:
        return np.inf, 0
    z = np.array([(zx, zy, a, r) for zx, zy, a, r in zones])
    d = np.hypot(z[:, 0] - x, z[:, 1] - y) - np.sqrt(z[:, 2] / np.pi) - z[:, 3]
    i = int(np.argmin(d))
    return float(d[i]), int(z[i, 2])


# --------------------------------------------------------------------------------------------------
#  3. Light curves
# --------------------------------------------------------------------------------------------------

def measure_candidate(images: list, psf_grid, position: tuple, image_offset: tuple = (0, 0),
                      swap_axes: bool = None, params: dict = None) -> dict:
    """
    PSF photometry of a candidate on every image. The position is refined (photometry.fit_star) using
    the epochs in which a first light curve, measured at the detection position, deviates most from its
    median; this keeps the fit on the variable rather than on residuals of brighter neighbours.
    If the refined position is more than max_shift pixels from the detection (the fit has latched onto a
    neighbour), the light curve is measured at the detection position instead.
    Returns the dict of photometry.fit_star (flux, err_flux, valid, position, ...) plus "refined" (bool).
    """
    p = {**DEFAULTS, **(params or {})}
    rad = int(p["stamp_radius"])
    pos0 = (float(position[0]), float(position[1]))
    fitter = photometry.StackFitter(images, psf_grid, pos0, rad, image_offset, fit_radius=p["fit_radius"],
                                    swap_axes=swap_axes, legacy_mask=False)
    r0 = photometry.photometry_stack(images, psf_grid, pos0, aperture_radius=rad, image_offset=image_offset,
                                     normalize="none", fitter=fitter, fit_radius=p["fit_radius"])
    f, e = r0["flux"], r0["err_flux"]
    ok = np.isfinite(f) & np.isfinite(e) & (e > 0)
    dev = np.zeros(len(f))
    dev[ok] = np.abs(f[ok] - np.median(f[ok])) / e[ok]
    epochs = np.flatnonzero(ok & (dev > 3.0))
    if len(epochs) < 10:
        epochs = np.argsort(-dev)[:max(10, min(30, ok.sum()))]
    r = photometry.fit_star(images, psf_grid, pos0, rad=rad, fit_radius=p["fit_radius"], image_offset=image_offset,
                            search=p["position_search"], swap_axes=swap_axes, epochs=epochs)
    if np.hypot(r["position"][0] - pos0[0], r["position"][1] - pos0[1]) <= p["max_shift"]:
        r["refined"] = True
        return r
    r0["position"] = np.array(pos0)
    r0["refined"] = False
    return r0


# --------------------------------------------------------------------------------------------------
#  4. Characterisation
# --------------------------------------------------------------------------------------------------

def _dither_r2(flux, err, phase_x, phase_y) -> float:
    """Fraction of the (weighted) variance of the light curve explained by a smooth function of the star's
    sub-pixel phase in each image (first harmonics in x and y and their products)."""
    ax, ay = 2 * np.pi * phase_x, 2 * np.pi * phase_y
    X = np.column_stack([np.ones_like(ax), np.cos(ax), np.sin(ax), np.cos(ay), np.sin(ay),
                         np.cos(ax) * np.cos(ay), np.sin(ax) * np.sin(ay), np.cos(ax) * np.sin(ay), np.sin(ax) * np.cos(ay)])
    w = 1.0 / err
    coef, *_ = np.linalg.lstsq(X * w[:, None], flux * w, rcond=None)
    res = (flux - X @ coef) * w
    tot = (flux - np.average(flux, weights=w ** 2)) * w
    return float(1.0 - np.sum(res ** 2) / max(np.sum(tot ** 2), 1e-300))


def _dither_group_r2(flux, err, dither_x, dither_y, resolution: float = 0.02) -> tuple:
    """(r2, chance): fraction of the weighted variance explained by the mean flux at each distinct dither
    position (offsets rounded to resolution pixels), and its expectation for noise, (G - 1) / (N - 1).
    Catches residuals that repeat with the dither pattern (flat field, pixel-phase errors). (nan, nan) if
    the positions hardly repeat (more than N / 4 distinct ones)."""
    key = np.round(np.asarray(dither_x) / resolution).astype(np.int64) * 1000003 + \
        np.round(np.asarray(dither_y) / resolution).astype(np.int64)
    groups, inv = np.unique(key, return_inverse=True)
    n, g = len(flux), len(groups)
    if g < 2 or g > n / 4:
        return np.nan, np.nan
    w = 1.0 / err ** 2
    sw = np.bincount(inv, weights=w)
    gm = np.bincount(inv, weights=w * flux) / sw
    tot = np.sum(w * (flux - np.average(flux, weights=w)) ** 2)
    res = np.sum(w * (flux - gm[inv]) ** 2)
    return float(1.0 - res / max(tot, 1e-300)), float((g - 1) / (n - 1))


def _single_event(t, flux, err, span):
    """
    Test for one contiguous excursion (brightening or dimming) on an otherwise constant light curve.
    Returns (is_single, sign, start, end, chi2nu_outside, significance).
    """
    n = len(t)
    base = np.median(flux)
    z = (flux - base) / err
    w = max(3, n // 50)
    zs = uniform_filter1d(z, w, mode="nearest") * np.sqrt(w)
    lab, nlab = label(np.abs(zs) > 4.0)
    if nlab == 0:
        return False, 0, np.nan, np.nan, np.nan, 0.0
    sums = np.array([np.sum(z[lab == i]) for i in range(1, nlab + 1)])
    best = int(np.argmax(np.abs(sums))) + 1
    region = binary_dilation(lab == best, iterations=w)
    outside = ~region
    if outside.sum() < 10:
        return False, 0, np.nan, np.nan, np.nan, 0.0
    # the baseline outside the excursion, and how constant it is there
    base = np.average(flux[outside], weights=1 / err[outside] ** 2)
    chi_out = float(np.mean(((flux[outside] - base) / err[outside]) ** 2))
    sig = float(np.abs(np.sum((flux[region] - base) / err[region])) / np.sqrt(region.sum()))
    t_reg = t[region]
    duration = t_reg.max() - t_reg.min()
    n_dev = int(np.sum(np.abs((flux[region] - base) / err[region]) > 3.0))
    is_single = (duration < 0.5 * span) and (chi_out < 2.0) and (sig > 10.0) and (n_dev >= 3)
    return bool(is_single), int(np.sign(sums[best - 1])), float(t_reg.min()), float(t_reg.max()), chi_out, sig


def _halves(t, f, e, P):
    """Amplitude ratio (smaller / larger) and phase difference (cycles) of the best sinusoid of period P
    fitted to the first and second half of the light curve: about 1 and 0 for a coherent periodic signal."""
    mid = np.median(t)
    res = []
    for s in (t < mid, t >= mid):
        X = np.column_stack([np.ones(s.sum()), np.cos(2 * np.pi * t[s] / P), np.sin(2 * np.pi * t[s] / P)])
        c, *_ = np.linalg.lstsq(X / e[s, None], f[s] / e[s], rcond=None)
        res.append((np.hypot(c[1], c[2]), np.arctan2(c[2], c[1])))
    (a1, p1), (a2, p2) = res
    return float(min(a1, a2) / max(a1, a2, 1e-300)), float(abs((p1 - p2 + np.pi) % (2 * np.pi) - np.pi) / (2 * np.pi))


def _double_period_better(t, f, e, P, n_bins: int = 20, threshold: float = 5.0, min_fraction: float = 0.15) -> bool:
    """
    For a light curve folded on 2P, compare the binned halves (phase 0-0.5 against 0.5-1). If they differ
    significantly *and* by at least min_fraction of the range of the folded light curve (unequal eclipses
    of a binary, alternating maxima), the true period is 2P. (For bright stars, significance alone is not
    enough: small period errors and subtraction residuals make the halves of a sinusoid differ slightly.)
    """
    ph = (t / (2 * P)) % 1.0
    idx = np.minimum((ph * n_bins).astype(int), n_bins - 1)
    w = 1.0 / e ** 2
    sw = np.bincount(idx, weights=w, minlength=n_bins)
    sf = np.bincount(idx, weights=w * f, minlength=n_bins)
    ok = sw > 0
    m = np.where(ok, sf / np.where(ok, sw, 1), np.nan)
    v = np.where(ok, 1.0 / np.where(ok, sw, 1), np.nan)
    h = n_bins // 2
    d = m[:h] - m[h:]
    var = v[:h] + v[h:]
    good = np.isfinite(d) & np.isfinite(var)
    if good.sum() < 4:
        return False
    chi2 = np.sum(d[good] ** 2 / var[good])
    dof = good.sum()
    significant = (chi2 - dof) / np.sqrt(2 * dof) > threshold
    span = np.nanmax(m) - np.nanmin(m)
    large = np.max(np.abs(d[good])) > min_fraction * span
    return bool(significant and large)


def isolated_outliers(flux: np.ndarray, err: np.ndarray, threshold: float = 8.0, max_length: int = 2) -> np.ndarray:
    """
    Runs of 1 to max_length consecutive epochs that stand above the epochs on either side of the run by
    more than threshold sigma: cosmic rays in the photometry (two consecutive hits on one star do occur in
    long series). Only positive outliers are flagged, because an eclipse can legitimately be one or two low
    points when the cadence is coarse. A genuine flare lasting only one or two epochs is flagged too.
    """
    f = np.asarray(flux, dtype=float)
    e = np.asarray(err, dtype=float)
    n = len(f)
    out = np.zeros(n, dtype=bool)
    for k in range(n):
        for length in range(1, max_length + 1):
            j = k + length            # first epoch after the run
            if j > n:
                break
            run = slice(k, j)
            lo = f[run].min()
            el = e[run][np.argmin(f[run])]
            sides = []
            if k > 0:
                sides.append((f[k - 1], e[k - 1]))
            if j < n:
                sides.append((f[j], e[j]))
            if not sides:
                continue
            if all((lo - fs) / np.sqrt(el ** 2 + es ** 2) > threshold for fs, es in sides):
                out[run] = True
                break
    return out


def window_periods(t: np.ndarray, min_power: float = 0.03, max_peaks: int = 5) -> list:
    """
    Periods of the strongest peaks of the spectral window of the sampling times t (e.g. alternation or
    repetition of exposures in the dither pattern), shorter than a third of the span. Systematics that
    repeat with the sampling show up at these periods and at their integer multiples.
    """
    from astropy.timeseries import LombScargle
    t = np.sort(np.asarray(t, dtype=float))
    t = t[np.isfinite(t)]
    if len(t) < 20:
        return []
    span = t[-1] - t[0]
    dt = np.median(np.diff(t))
    if not (span > 0 and dt > 0):
        return []
    freq = np.linspace(3.0 / span, 0.5 / dt, int(min(400000, 20 * span / dt)))
    w = LombScargle(t, np.ones_like(t), fit_mean=False, center_data=False).power(freq)
    from scipy.signal import find_peaks
    pk, _ = find_peaks(w, height=min_power)
    pk = pk[np.argsort(-w[pk])][:max_peaks]
    return [float(1.0 / freq[k]) for k in pk]


def is_sampling_harmonic(period: float, periods: list, tolerance: float = 0.002, max_multiple: int = 30) -> bool:
    """Whether period is within tolerance (fractional) of an integer multiple (up to max_multiple) of one of
    the window periods."""
    if not np.isfinite(period) or not periods:
        return False
    for pw in periods:
        k = np.round(period / pw)
        if 1 <= k <= max_multiple and abs(period - k * pw) <= tolerance * period:
            return True
    return False


def characterise(t: np.ndarray, flux: np.ndarray, err: np.ndarray, phase_x: np.ndarray = None,
                 phase_y: np.ndarray = None, params: dict = None, dither_x: np.ndarray = None,
                 dither_y: np.ndarray = None) -> dict:
    """
    Variability statistics and class of one light curve (t in days).

    Isolated positive single-epoch outliers (cosmic rays: see isolated_outliers) are excluded first.

    Uncertainties smaller than the point-to-point scatter of the light curve are scaled up to it
    (error_scale), so the statistics and classes are relative to the real noise.

    Returns: n, n_spikes, error_scale, mean, chi2nu, amplitude (5-95 percentile), z_lag (lag-1 statistic of the light curve),
    period (days), ls_power, fap, dither_r2, single (bool), single_sign, single_start, single_end, class.
    Classes: 'periodic', 'single event (brightening)', 'single event (dimming)', 'variable', 'excess scatter'
    (chi^2 above 2 but neither correlated in time nor with outlying epochs), 'weak', 'artefact?'.

    For eclipsing binaries the Lomb-Scargle period is half the true one; if the light curve folded on twice
    the period has significantly different halves (unequal eclipses) the period is doubled
    (period_doubled = True). Binaries with equal eclipses keep half their period. 'shape' is 'dips'
    (eclipse-like), 'peaks' or 'smooth', from the skewness of the light curve; coherence_amplitude and
    coherence_phase compare the sinusoid fitted to the two halves of the light curve.
    """
    from astropy.timeseries import LombScargle

    p = {**DEFAULTS, **(params or {})}
    ok = np.isfinite(flux) & np.isfinite(err) & (err > 0) & np.isfinite(t)
    spikes = np.zeros(len(flux), dtype=bool)
    spikes[ok] = isolated_outliers(np.asarray(flux)[ok], np.asarray(err)[ok])
    ok &= ~spikes
    out = dict(n=int(ok.sum()), n_spikes=int(spikes.sum()), n_outlying=0, mean=np.nan, coherence_amplitude=np.nan,
               coherence_phase=np.nan, skewness=np.nan, shape="", period_doubled=False, chi2nu=np.nan, amplitude=np.nan, z_lag=np.nan, period=np.nan,
               ls_power=np.nan, fap=np.nan, dither_r2=np.nan, dither_group_r2=np.nan, dither_group_chance=np.nan,
               single=False, single_sign=0, single_start=np.nan, error_scale=1.0, sampling_harmonic=False,
               single_end=np.nan, **{"class": "weak"})
    if ok.sum() < 20:
        out["class"] = "too few points"
        return out
    t, f, e = t[ok], flux[ok], err[ok]
    order = np.argsort(t)
    t, f, e = t[order], f[order], e[order]
    span = t[-1] - t[0]
    # uncertainties too small (e.g. PSF and flat-field residuals of bright stars) are scaled up to the
    # point-to-point scatter, which slow variability hardly affects
    # (second differences, which a smooth variation hardly changes)
    dd = (f[1:-1] - 0.5 * (f[:-2] + f[2:])) / np.sqrt(e[1:-1] ** 2 + 0.25 * (e[:-2] ** 2 + e[2:] ** 2))
    scale = float(max(1.0, 1.4826 * np.median(np.abs(dd - np.median(dd))))) if len(dd) > 10 else 1.0
    e = e * scale
    out["error_scale"] = scale
    wm = np.average(f, weights=1 / e ** 2)
    d = (f - wm) / e
    rs = 1.4826 * np.median(np.abs(d - np.median(d)))          # robust scatter of the deviations
    n_out = int(np.sum(np.abs(d - np.median(d)) > 5.0 * max(rs, 1.0)))
    out["n_outlying"] = n_out
    out.update(mean=float(wm), chi2nu=float(np.mean(d ** 2) * len(d) / (len(d) - 1)),
               amplitude=float(np.percentile(f, 95) - np.percentile(f, 5)),
               z_lag=float(np.sum(d[1:] * d[:-1]) / np.sqrt(len(d) - 1)))

    dt = np.median(np.diff(t))
    fmin = 1.0 / span
    fmax = min(0.5 / dt, 1.0 / (p["min_period_cadences"] * dt)) if p["min_period_cadences"] > 0 else 0.5 / dt
    if fmax > fmin:
        ls = LombScargle(t, f, e)
        freq, power = ls.autopower(minimum_frequency=fmin, maximum_frequency=fmax, samples_per_peak=10)
        i = int(np.argmax(power))
        out.update(period=float(1.0 / freq[i]), ls_power=float(power[i]),
                   fap=float(ls.false_alarm_probability(power[i], minimum_frequency=fmin, maximum_frequency=fmax,
                                                        method="baluev")))
        out["coherence_amplitude"], out["coherence_phase"] = _halves(t, f, e, out["period"])
    # shape of the variability: mostly constant with dips (eclipses), with peaks, or smooth
    dev = (f - np.median(f))
    skew = float(np.mean(dev ** 3) / max(np.mean(dev ** 2), 1e-300) ** 1.5)
    out["skewness"] = skew
    out["shape"] = "dips" if skew < -1.0 else ("peaks" if skew > 1.0 else "smooth")
    if phase_x is not None and phase_y is not None:
        out["dither_r2"] = _dither_r2(f, e, np.asarray(phase_x)[ok][order], np.asarray(phase_y)[ok][order])
    if dither_x is not None and dither_y is not None:
        # repeated positions: exactly (to 0.02 pixel), or the same pointing of the dither pattern (0.5 pixel)
        best = (np.nan, np.nan)
        for res in (0.02, 0.5):
            r2, ch = _dither_group_r2(f, e, np.asarray(dither_x)[ok][order], np.asarray(dither_y)[ok][order], res)
            if np.isfinite(r2) and (not np.isfinite(best[0]) or r2 - 3 * ch > best[0] - 3 * best[1]):
                best = (r2, ch)
        out["dither_group_r2"], out["dither_group_chance"] = best
    single, sign, t1, t2, _, _ = _single_event(t, f, e, span)
    out.update(single=single, single_sign=sign, single_start=t1, single_end=t2)

    dg, dc = out["dither_group_r2"], out["dither_group_chance"]
    out["sampling_harmonic"] = is_sampling_harmonic(out["period"], p.get("window_periods") or [])
    if np.isfinite(out["dither_r2"]) and out["dither_r2"] > p["artefact_r2"]:
        cls = "artefact?"
    elif np.isfinite(dg) and dg > p["dither_group_r2"] and dg > 3.0 * dc:
        cls = "artefact?"
    elif (out["fap"] < p["fap_max"] and out["period"] * p["min_cycles"] < span and not single
          and (out["z_lag"] > p["periodic_z_lag"] or out["shape"] == "dips") and out["sampling_harmonic"]):
        # (systematics that repeat with the exposure sequence)
        cls = "sampling harmonic"
    elif (out["fap"] < p["fap_max"] and out["period"] * p["min_cycles"] < span and not single
          and (out["z_lag"] > p["periodic_z_lag"] or out["shape"] == "dips")):
        # (a well-sampled periodic signal is correlated from epoch to epoch; eclipses may be too short to be)
        cls = "periodic"
        if _double_period_better(t, f, e, out["period"]):
            out["period"] *= 2.0          # e.g. an eclipsing binary with unequal eclipses
            out["period_doubled"] = True
    elif single:
        cls = "single event (brightening)" if sign > 0 else "single event (dimming)"
    elif out["z_lag"] > p["variable_z_lag"] or (out["chi2nu"] > 2.0 and n_out >= 3):
        # variability that is correlated in time, or several strongly outlying epochs (e.g. eclipses
        # sampled by single points)
        cls = "variable"
    elif out["chi2nu"] > 2.0:
        # scatter larger than the errors but neither correlated nor outlying: typically subtraction
        # residuals on bright stars, whose errors do not include them
        cls = "excess scatter"
    else:
        cls = "weak"
    out["class"] = cls
    return out


def reference_cutout(oversampled: np.ndarray, section, x_det: float, y_det: float, half_width: float = 20.0):
    """
    Cutout of a section's oversampled image (indexed [x, y]) around detector position (x_det, y_det),
    half_width native pixels each way. Returns (stamp [x, y], extent (x0, x1, y0, y1) in detector pixels for
    imshow of stamp.T) or (None, None) if the position is off the image. Parts off the image are NaN.
    """
    os_ = section.oversample
    ci, cj = section.detector_to_sample(x_det, y_det)
    h = int(round(half_width * os_))
    i0, j0 = int(round(float(ci))) - h, int(round(float(cj))) - h
    nx, ny = oversampled.shape
    if i0 + 2 * h < 0 or j0 + 2 * h < 0 or i0 >= nx or j0 >= ny:
        return None, None
    stamp = np.full((2 * h + 1, 2 * h + 1), np.nan, dtype=np.float32)
    a0, a1 = max(0, i0), min(nx, i0 + 2 * h + 1)
    b0, b1 = max(0, j0), min(ny, j0 + 2 * h + 1)
    stamp[a0 - i0:a1 - i0, b0 - j0:b1 - j0] = oversampled[a0:a1, b0:b1]
    xs0, ys0 = section.sample_to_detector(i0, j0)
    xs1, ys1 = section.sample_to_detector(i0 + 2 * h, j0 + 2 * h)
    d = 0.5 / os_
    return stamp, (float(xs0) - d, float(xs1) + d, float(ys0) - d, float(ys1) + d)


def reference_star_flux(oversampled: np.ndarray, section, x_det: float, y_det: float, star_psf,
                        radius: float = 3.0) -> float:
    """
    Flux of the star at detector (x_det, y_det) in the oversampled reference image: a linear fit of the
    ePSF (photometry.StarPSF for the star) plus a constant background to the samples within radius native
    pixels, with one 5-sigma clipping of the residuals (neighbours, artefacts). NaN if not possible.
    """
    if star_psf is None:
        return np.nan
    os_ = section.oversample
    ci, cj = section.detector_to_sample(x_det, y_det)
    h = int(np.ceil(radius * os_))
    i0, j0 = int(round(float(ci))) - h, int(round(float(cj))) - h
    nx, ny = oversampled.shape
    if i0 < 0 or j0 < 0 or i0 + 2 * h + 1 > nx or j0 + 2 * h + 1 > ny:
        return np.nan
    d = oversampled[i0:i0 + 2 * h + 1, j0:j0 + 2 * h + 1].astype(np.float64)
    xs, _ = section.sample_to_detector(np.arange(i0, i0 + 2 * h + 1), 0)
    _, ys = section.sample_to_detector(0, np.arange(j0, j0 + 2 * h + 1))
    dx, dy = xs - x_det, ys - y_det
    psf = star_psf.stamps(dx[None, :], dy[None, :])[0]
    use = (dx[:, None] ** 2 + dy[None, :] ** 2 <= radius ** 2) & np.isfinite(d)
    flux = np.nan
    for _ in range(2):
        if use.sum() < 10:
            return np.nan
        A = np.column_stack([psf[use], np.ones(use.sum())])
        (flux, bkg), *_ = np.linalg.lstsq(A, d[use], rcond=None)
        res = d - (flux * psf + bkg)
        r = res[use]
        sc = 1.4826 * np.median(np.abs(r - np.median(r)))
        use &= np.abs(res) <= 5.0 * max(sc, 1e-30)
    return float(flux)


def plot_candidate(f_name: str, t_hours: np.ndarray, flux: np.ndarray, err: np.ndarray, info: dict,
                   title: str = "", cutout: np.ndarray = None, extent: tuple = None, position: tuple = None,
                   lines: list = None) -> None:
    """
    Light curve, light curve folded on the Lomb-Scargle period and on twice it, and the periodogram;
    with cutout (oversampled reference, indexed [x, y]; extent in detector pixels; position of the star
    marked) and text lines (e.g. coordinates and fluxes) in a third column if given.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from astropy.timeseries import LombScargle

    ok = np.isfinite(flux) & np.isfinite(err)
    t, f, e = t_hours[ok], flux[ok], err[ok]
    extra = cutout is not None or bool(lines)
    if extra:
        fig = plt.figure(figsize=(17, 7))
        gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 0.9])
        ax = np.array([[fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])],
                       [fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]])
        ax_im = fig.add_subplot(gs[0, 2])
        ax_tx = fig.add_subplot(gs[1, 2])
    else:
        fig, ax = plt.subplots(2, 2, figsize=(12, 7))
    ax[0, 0].errorbar(t, f, e, fmt=".", ms=3, elinewidth=0.5, c="k")
    ax[0, 0].set_xlabel("time (hours)")
    ax[0, 0].set_ylabel("difference flux")
    ax[0, 0].set_title(title, fontsize=9)
    P = info.get("period", np.nan) * 24.0
    if np.isfinite(P) and len(t) > 10:
        for a, mult in ((ax[0, 1], 1), (ax[1, 0], 2)):
            ph = (t / (mult * P)) % 1.0
            a.errorbar(np.concatenate([ph, ph + 1]), np.concatenate([f, f]), np.concatenate([e, e]),
                       fmt=".", ms=3, elinewidth=0.5, c="C0" if mult == 1 else "C1")
            a.set_xlabel(f"phase (period {mult * P:.3f} h)")
            a.set_ylabel("difference flux")
        span = t.max() - t.min()
        ls = LombScargle(t, f, e)
        freq, power = ls.autopower(minimum_frequency=1.0 / span, maximum_frequency=0.5 / np.median(np.diff(np.sort(t))),
                                   samples_per_peak=10)
        ax[1, 1].plot(1.0 / freq, power, lw=0.7)
        ax[1, 1].set_xscale("log")
        ax[1, 1].set_xlabel("period (hours)")
        ax[1, 1].set_ylabel("Lomb-Scargle power")
    per = "period" if info.get("class") == "periodic" else "best Lomb-Scargle period"
    if info.get("period_doubled"):
        per += " (2 x Lomb-Scargle)"
    fig.suptitle(f"{info.get('class', '')}:  {per} {P:.3f} h, FAP = {info.get('fap', np.nan):.1e}, "
                 f"chi2nu = {info.get('chi2nu', np.nan):.1f}, z_lag = {info.get('z_lag', np.nan):.1f}, "
                 f"dither r2 = {info.get('dither_r2', np.nan):.2f}", fontsize=10)
    if extra:
        if cutout is not None and np.any(np.isfinite(cutout)):
            v = cutout[np.isfinite(cutout)]
            lo, hi = np.percentile(v, [1.0, 99.7])
            sky = np.median(v)
            soft = max(3.0 * 1.4826 * np.median(np.abs(v - sky)), 1e-30)
            img = np.arcsinh((np.clip(cutout, lo, hi) - sky) / soft)
            ax_im.imshow(img.T, origin="lower", extent=extent, cmap="gray_r", interpolation="nearest")
            if position is not None:
                ax_im.plot(*position, "+", c="r", ms=18, mew=0.8)
                ax_im.add_patch(plt.Circle(position, 3.0, fill=False, ec="r", lw=0.8))
            ax_im.set_xlabel("detector x")
            ax_im.set_ylabel("detector y")
            ax_im.set_title("oversampled reference", fontsize=9)
        else:
            ax_im.set_axis_off()
        ax_tx.set_axis_off()
        if lines:
            ax_tx.text(0.02, 0.98, "\n".join(lines), va="top", ha="left", family="monospace", fontsize=10,
                       transform=ax_tx.transAxes)
    fig.tight_layout()
    fig.savefig(f_name, dpi=90)
    plt.close(fig)
