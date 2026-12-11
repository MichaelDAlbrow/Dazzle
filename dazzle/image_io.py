#
#  Dazzle input images: FITS (simulations) and Roman WFI Level-2 ASDF (real data)
#
#  read_input_image()  returns the data, uncertainty, WCS and a metadata dictionary for one image
#                      (or a section of it). Everything downstream of dazzle.Image is format-agnostic.
#  read_image_metadata() returns only the metadata (fast: no pixel data is read).
#  write_image_catalogue() writes a FITS table of image names, times, dithers, ... for a set of images.
#
#  Outputs and intermediate files are still FITS.
#

import os

import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.time import Time
from astropy.wcs import WCS

# Data-quality bits (Roman dqflags.pixel) that make a pixel unusable. DO_NOT_USE is the pipeline's
# own summary flag; the others are listed explicitly in case a file sets them without it.
# JUMP_DET is deliberately *not* here: the ramp fit has already dealt with the jump.
DEFAULT_DQ_BAD_FLAGS = ("DO_NOT_USE", "SATURATED", "DEAD", "NON_SCIENCE", "REFERENCE_PIXEL",
                        "NO_GAIN_VALUE", "NO_FLAT_FIELD")

# Roman metadata uses -999999 for "not set"
_UNSET = -999990.0

# Columns of the image catalogue, in order (anything else in the metadata follows)
CATALOGUE_COLUMNS = ["index", "name", "file", "format", "mjd_start", "mjd_mid", "mjd_end", "exptime",
                     "effective_exptime", "filter", "detector", "program", "visit_id", "observation_id",
                     "exposure", "dither_primary", "dither_subpixel", "pa_v3", "ra_ref", "dec_ref", "data_unit"]


def image_format(f_name: str) -> str:
    """'asdf' or 'fits', from the file name."""
    name = f_name.lower()
    if name.endswith(".asdf"):
        return "asdf"
    if name.endswith((".fits", ".fit", ".fts", ".fits.gz", ".fits.fz")):
        return "fits"
    raise ValueError(f"Unrecognised image format (expected .asdf or .fits): {f_name}")


def is_input_image(f_name: str) -> bool:
    try:
        image_format(f_name)
        return True
    except ValueError:
        return False


# --------------------------------------------------------------------------------------------------
#  Small helpers
# --------------------------------------------------------------------------------------------------

def _num(value) -> float:
    """float, with Roman 'unset' sentinels, None and non-numbers mapped to NaN."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return np.nan
    return np.nan if (not np.isfinite(v) or v <= _UNSET) else v


def _str(value) -> str:
    if value is None:
        return ""
    s = str(value)
    return "" if s in ("?", "-999999", "None") else s


def _mjd(value) -> float:
    """MJD (UTC) of an astropy Time, an ISO string or a number (taken as MJD); NaN if unusable."""
    if value is None:
        return np.nan
    try:
        t = value if isinstance(value, Time) else (Time(float(value), format="mjd") if isinstance(value, (int, float))
                                                   else Time(str(value)))
        return float(t.utc.mjd)
    except Exception:
        return np.nan


def _get(node, *keys, default=None):
    """node[k0][k1]... for dict-like or attribute-like Roman metadata; default if any level is missing."""
    for k in keys:
        if node is None:
            return default
        try:
            node = node[k]
        except (KeyError, TypeError, IndexError, AttributeError):
            node = getattr(node, k, None)
    return default if node is None else node


def dq_bad_mask_value(flags=None) -> int:
    """Combine DQ flag names (or integers) into one bit mask."""
    if flags is None:
        flags = DEFAULT_DQ_BAD_FLAGS
    try:
        from roman_datamodels import dqflags
        table = {f.name: int(f.value) for f in dqflags.pixel}
    except ImportError:  # pragma: no cover - values from roman_datamodels 1.2
        table = {"DO_NOT_USE": 1, "SATURATED": 2, "JUMP_DET": 4, "DEAD": 1024, "HOT": 2048, "WARM": 4096,
                 "NON_SCIENCE": 512, "REFERENCE_PIXEL": 2147483648, "NO_GAIN_VALUE": 524288,
                 "NO_FLAT_FIELD": 262144, "OUTLIER": 128, "PERSISTENCE": 32}
    mask = 0
    for f in flags:
        if isinstance(f, (int, np.integer)):
            mask |= int(f)
        elif f.upper() in table:
            mask |= table[f.upper()]
        else:
            raise ValueError(f"Unknown DQ flag {f!r}; known flags are {sorted(table)}")
    return mask


# --------------------------------------------------------------------------------------------------
#  WCS helpers (astropy WCS for FITS, gwcs for ASDF)
# --------------------------------------------------------------------------------------------------

def pixel_to_sky(wcs, x: float, y: float) -> tuple[float, float]:
    """(ra, dec) in degrees of 0-based pixel (x, y), ignoring any bounding box."""
    if isinstance(wcs, WCS):
        ra, dec = wcs.all_pix2world(x, y, 0)
    else:  # gwcs
        ra, dec = wcs(x, y, with_bounding_box=False)
    return float(ra), float(dec)


def sky_to_pixel(wcs, ra: float, dec: float) -> tuple[float, float]:
    """0-based pixel (x, y) of (ra, dec) in degrees, ignoring any bounding box."""
    if isinstance(wcs, WCS):
        x, y = wcs.all_world2pix(ra, dec, 0)
    else:  # gwcs
        x, y = wcs.invert(ra, dec, with_bounding_box=False)
    return float(x), float(y)


# --------------------------------------------------------------------------------------------------
#  Metadata
# --------------------------------------------------------------------------------------------------

def _asdf_metadata(meta) -> dict:
    t0 = _mjd(_get(meta, "exposure", "start_time"))
    t1 = _mjd(_get(meta, "exposure", "end_time"))
    t_mid = _mjd(_get(meta, "exposure", "mid_time"))
    if not np.isfinite(t_mid) and np.isfinite(t0) and np.isfinite(t1):
        t_mid = 0.5 * (t0 + t1)
    return dict(
        mjd_start=t0, mjd_mid=t_mid, mjd_end=t1,
        exptime=_num(_get(meta, "exposure", "exposure_time")),
        effective_exptime=_num(_get(meta, "exposure", "effective_exposure_time")),
        filter=_str(_get(meta, "instrument", "optical_element")),
        detector=_str(_get(meta, "instrument", "detector")),
        program=_str(_get(meta, "observation", "program")),
        visit_id=_str(_get(meta, "observation", "visit_id")),
        observation_id=_str(_get(meta, "observation", "observation_id")),
        exposure=int(_num(_get(meta, "observation", "exposure"))) if np.isfinite(_num(_get(meta, "observation", "exposure"))) else -1,
        dither_primary=_str(_get(meta, "visit", "dither", "primary_name")),
        dither_subpixel=_str(_get(meta, "visit", "dither", "subpixel_name")),
        pa_v3=_num(_get(meta, "pointing", "pa_v3")),
        ra_ref=_num(_get(meta, "wcsinfo", "ra_ref")),
        dec_ref=_num(_get(meta, "wcsinfo", "dec_ref")),
        # The Level-2 arrays carry no unit; record the photometric conversion so the scale is known
        mjy_per_sr_per_unit=_num(_get(meta, "photometry", "conversion_megajanskys")),
        data_unit="DN/s",
    )


def _fits_metadata(header: fits.Header) -> dict:
    """Times etc. from common FITS keywords, where present (the RomanISIM-derived simulations have none)."""

    def first(*keys):
        for k in keys:
            if k in header and header[k] not in (None, ""):
                return header[k]
        return None

    t0 = _mjd(first("MJD-BEG", "EXPSTART", "MJD-OBS", "DATE-BEG", "DATE-OBS"))
    t1 = _mjd(first("MJD-END", "EXPEND", "DATE-END"))
    exptime = _num(first("EXPTIME", "XPOSURE", "EFFEXPTM"))
    t_mid = _mjd(first("MJD-MID", "MJD-AVG", "DATE-AVG"))
    if not np.isfinite(t_mid) and np.isfinite(t0):
        t_mid = 0.5 * (t0 + t1) if np.isfinite(t1) else (t0 + exptime / 172800.0 if np.isfinite(exptime) else np.nan)
    if not np.isfinite(t1) and np.isfinite(t0) and np.isfinite(exptime):
        t1 = t0 + exptime / 86400.0
    return dict(mjd_start=t0, mjd_mid=t_mid, mjd_end=t1, exptime=exptime, effective_exptime=np.nan,
                filter=_str(first("FILTER", "OPT_ELEM")), detector=_str(first("DETECTOR", "SCA")),
                program="", visit_id="", observation_id="", exposure=-1, dither_primary="", dither_subpixel="",
                pa_v3=_num(first("PA_V3")), ra_ref=_num(first("CRVAL1")), dec_ref=_num(first("CRVAL2")),
                mjy_per_sr_per_unit=np.nan, data_unit=_str(first("BUNIT")))


def _open_asdf(f_name: str):
    try:
        import roman_datamodels as rdm
    except ImportError as e:  # pragma: no cover
        raise ImportError("Reading Roman ASDF images needs roman_datamodels (pip install roman_datamodels).") from e
    return rdm.open(f_name)


def read_image_metadata(f_name: str) -> dict:
    """Metadata of one input image, without reading its pixels."""

    fmt = image_format(f_name)
    if fmt == "asdf":
        with _open_asdf(f_name) as m:
            meta = _asdf_metadata(m.meta)
            ny, nx = m.data.shape
    else:
        with fits.open(f_name) as f:
            meta = _fits_metadata(f[0].header)
            ny, nx = f[0].shape
    meta.update(name=os.path.basename(f_name), file=os.path.abspath(f_name), format=fmt, nx=nx, ny=ny)
    return meta


def read_wcs(f_name: str):
    """The WCS of an input image (astropy WCS for FITS, gwcs for ASDF), without reading its pixels."""
    if image_format(f_name) == "asdf":
        with _open_asdf(f_name) as m:
            return m.meta.wcs
    with fits.open(f_name) as f:
        return WCS(f[0].header)


# --------------------------------------------------------------------------------------------------
#  Pixels
# --------------------------------------------------------------------------------------------------

def read_input_image(f_name: str, x_range: tuple = None, y_range: tuple = None, dq_bad_flags=None,
                     dtype=np.float32) -> dict:
    """
    Read one input image, or the section x_range (FITS NAXIS1 / ASDF second axis) by y_range.

    Returns a dict with
        data, sigma   arrays indexed [y, x] (numpy/FITS order; dazzle.Image transposes them), dtype
                      dtype. sigma is NaN where the pixel must not be used (bad DQ, non-finite values).
        wcs           astropy WCS (FITS) or gwcs (ASDF), for the whole detector
        meta          metadata dictionary (see read_image_metadata)
        shape         (ny, nx) of the whole detector
        x_range, y_range  the ranges actually used

    FITS: HDU 0 is the image (with the WCS), HDU 1 the 1-sigma uncertainty.
    ASDF: Roman WFI Level-2 (cal) file: data, err and dq; pixels with any of dq_bad_flags set
          (default DEFAULT_DQ_BAD_FLAGS) get sigma = NaN.
    """

    fmt = image_format(f_name)

    if fmt == "asdf":
        m = _open_asdf(f_name)
        try:
            ny, nx = m.data.shape
            x_range, y_range = _check_ranges(x_range, y_range, nx, ny)
            sec = (slice(y_range[0], y_range[1]), slice(x_range[0], x_range[1]))
            data = np.array(m.data[sec], dtype=dtype)
            sigma = np.array(m.err[sec], dtype=dtype)  # err is stored as float16 in Level-2 files
            dq = np.asarray(m.dq[sec]) if getattr(m, "dq", None) is not None else None
            wcs = m.meta.wcs
            meta = _asdf_metadata(m.meta)
        finally:
            m.close()
        if dq is not None:
            bad = (dq & np.uint32(dq_bad_mask_value(dq_bad_flags))) != 0
            sigma[bad] = np.nan
            meta["n_dq_bad"] = int(bad.sum())
        if wcs is None:
            raise ValueError(f"{f_name} has no WCS (meta.wcs); Dazzle needs it to align the images.")
    else:
        with fits.open(f_name) as f:
            ny, nx = f[0].data.shape
            x_range, y_range = _check_ranges(x_range, y_range, nx, ny)
            sec = (slice(y_range[0], y_range[1]), slice(x_range[0], x_range[1]))
            data = np.array(f[0].data[sec], dtype=dtype)
            sigma = np.array(f[1].data[sec], dtype=dtype)
            wcs = WCS(f[0].header)
            meta = _fits_metadata(f[0].header)

    sigma[~np.isfinite(data)] = np.nan

    meta.update(name=os.path.basename(f_name), file=os.path.abspath(f_name), format=fmt, nx=nx, ny=ny)

    return dict(data=data, sigma=sigma, wcs=wcs, meta=meta, shape=(ny, nx), x_range=x_range, y_range=y_range)


def _check_ranges(x_range, y_range, nx, ny):
    if x_range is None:
        x_range = (0, nx)
    if y_range is None:
        y_range = (0, ny)
    x_range = (int(x_range[0]), int(x_range[1]))
    y_range = (int(y_range[0]), int(y_range[1]))
    if not (0 <= x_range[0] < x_range[1] <= nx):
        raise ValueError(f"Invalid x_range {x_range} for an image {nx} pixels wide.")
    if not (0 <= y_range[0] < y_range[1] <= ny):
        raise ValueError(f"Invalid y_range {y_range} for an image {ny} pixels high.")
    return x_range, y_range


# --------------------------------------------------------------------------------------------------
#  Catalogue of images
# --------------------------------------------------------------------------------------------------

def header_cards(meta: dict) -> dict:
    """FITS keywords carrying an image's identity and times into the files written from it."""
    cards = {"SRCFILE": (meta.get("name", ""), "input image"),
             "MJD-BEG": (meta.get("mjd_start", np.nan), "[d] exposure start (UTC)"),
             "MJD-MID": (meta.get("mjd_mid", np.nan), "[d] exposure mid-point (UTC)"),
             "MJD-END": (meta.get("mjd_end", np.nan), "[d] exposure end (UTC)"),
             "EXPTIME": (meta.get("exptime", np.nan), "[s] exposure time"),
             "FILTER": (meta.get("filter", ""), ""),
             "DETECTOR": (meta.get("detector", ""), "")}
    # FITS cannot hold NaN header values
    return {k: v for k, v in cards.items() if not (isinstance(v[0], float) and not np.isfinite(v[0]))}


def write_image_catalogue(f_name: str, metas: list[dict], extra_columns: dict = None) -> Table:
    """
    Write a FITS table with one row per image, in the given (time) order.

    metas         list of metadata dictionaries (read_image_metadata, or Image.meta)
    extra_columns optional {name: sequence} added at the end, e.g. dither offsets.
    """

    keys = [c for c in CATALOGUE_COLUMNS if c != "index"]
    for m in metas:
        for k in m:
            if k not in keys:
                keys.append(k)

    t = Table()
    t["index"] = np.arange(len(metas))
    for k in keys:
        values = [m.get(k) for m in metas]
        if all(isinstance(v, (int, np.integer)) for v in values if v is not None):
            t[k] = [(-1 if v is None else int(v)) for v in values]
        elif all(isinstance(v, (int, float, np.integer, np.floating)) for v in values if v is not None):
            t[k] = np.array([np.nan if v is None else float(v) for v in values])
        else:
            t[k] = [("" if v is None else str(v)) for v in values]
    if extra_columns:
        for k, v in extra_columns.items():
            t[k] = v

    if "mjd_mid" in t.colnames and np.all(np.isfinite(t["mjd_mid"])):
        t["t_hours"] = (t["mjd_mid"] - t["mjd_mid"][0]) * 24.0

    t.meta["COMMENT"] = ["Dazzle input images, in processing (time) order; index 0 is the astrometric reference."]
    t.write(f_name, format="fits", overwrite=True)
    return t


def check_time_order(metas: list[dict]) -> str | None:
    """A warning message if the images are not in increasing time order (None if they are, or if times are unknown)."""
    t = np.array([m.get("mjd_mid", np.nan) for m in metas], dtype=float)
    if len(t) < 2 or not np.all(np.isfinite(t)):
        return None
    back = np.flatnonzero(np.diff(t) < 0)
    if len(back) == 0:
        return None
    return (f"{len(back)} images are earlier than the one before them (first at index {back[0] + 1}: "
            f"{metas[back[0] + 1].get('name')}). The detection stage treats the images as a time series in "
            f"the order given; list them in time order.")
