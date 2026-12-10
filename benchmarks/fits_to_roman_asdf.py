"""
Convert simulate.py FITS images into Roman WFI Level-2 (cal) ASDF files, for testing Dazzle's ASDF input.

The pixels, uncertainties and dithers are unchanged. Each file gets
  * a gwcs WCS equivalent to the FITS TAN WCS (with a bounding box, like real files),
  * a DQ array: saturated pixels (sigma = NaN in the FITS file) flagged SATURATED | DO_NOT_USE, plus a few
    random DEAD and JUMP_DET pixels (JUMP_DET pixels should remain usable),
  * exposure start/end times at a fixed cadence, filter, detector, visit and dither metadata.

    python fits_to_roman_asdf.py IN_DIR OUT_DIR [--cadence-min 15] [--start 2026-11-01T00:00:00]
"""

import argparse
import os

import numpy as np
from astropy import units as u
from astropy import coordinates as coord
from astropy.io import fits
from astropy.modeling import models
from astropy.time import Time
from astropy.wcs import WCS


def gwcs_from_fits(header: fits.Header, shape: tuple):
    """gwcs equivalent of a simple TAN FITS WCS (CRPIX, CD, CRVAL)."""
    import gwcs
    from gwcs import coordinate_frames as cf

    w = WCS(header)
    crpix = w.wcs.crpix
    cd = w.wcs.cd if w.wcs.has_cd() else w.wcs.get_pc() * w.wcs.cdelt[:, None]
    ra0, dec0 = w.wcs.crval

    # pixel (0-based) -> intermediate world (deg) -> sky
    shift = models.Shift(-(crpix[0] - 1)) & models.Shift(-(crpix[1] - 1))
    affine = models.AffineTransformation2D(matrix=cd, translation=[0, 0])
    tan = models.Pix2Sky_TAN()
    sky = models.RotateNative2Celestial(ra0, dec0, 180.0)
    forward = shift | affine | tan | sky

    detector = cf.Frame2D(name="detector", axes_order=(0, 1), unit=(u.pix, u.pix))
    world = cf.CelestialFrame(reference_frame=coord.ICRS(), name="world", unit=(u.deg, u.deg))
    g = gwcs.WCS([(detector, forward), (world, None)])
    ny, nx = shape
    g.bounding_box = ((-0.5, nx - 0.5), (-0.5, ny - 0.5))
    return g


def convert(in_dir: str, out_dir: str, cadence_min: float = 15.0, start: str = "2026-11-01T00:00:00",
            exptime: float = 145.92, seed: int = 2) -> list[str]:
    from roman_datamodels import datamodels as dm, dqflags

    rng = np.random.default_rng(seed)
    os.makedirs(out_dir, exist_ok=True)
    files = sorted(f for f in os.listdir(in_dir) if f.endswith(".fits"))
    t0 = Time(start, scale="utc")
    flag = {f.name: np.uint32(f.value) for f in dqflags.pixel}
    out = []

    for k, f in enumerate(files):
        with fits.open(f"{in_dir}/{f}") as h:
            data = np.asarray(h[0].data, dtype=np.float32)
            err = np.asarray(h[1].data, dtype=np.float32)
            hdr = h[0].header
        ny, nx = data.shape

        dq = np.zeros(data.shape, dtype=np.uint32)
        sat = ~np.isfinite(err)
        dq[sat] |= flag["SATURATED"] | flag["DO_NOT_USE"]
        dead = rng.uniform(size=data.shape) < 2e-4
        dq[dead] |= flag["DEAD"] | flag["DO_NOT_USE"]
        jump = rng.uniform(size=data.shape) < 1e-3
        dq[jump] |= flag["JUMP_DET"]
        err = np.where(np.isfinite(err), err, 0.0).astype(np.float16)

        m = dm.ImageModel.create_fake_data(shape=data.shape)
        m.data = data
        m.err = err
        m.dq = dq
        m.meta.wcs = gwcs_from_fits(hdr, data.shape)
        ts = t0 + k * cadence_min * u.min
        m.meta.exposure.start_time = ts
        m.meta.exposure.end_time = ts + exptime * u.s
        m.meta.exposure.exposure_time = exptime
        m.meta.instrument.optical_element = "F146"
        m.meta.instrument.detector = "WFI01"
        m.meta.observation.visit_id = f"0001001001{k // 4:03d}"
        m.meta.observation.exposure = k % 4 + 1
        m.meta.visit.dither.primary_name = "NONE"
        m.meta.visit.dither.subpixel_name = "SUBPIX_RANDOM"
        m.meta.pointing.pa_v3 = 0.0
        m.meta.wcsinfo.ra_ref = float(hdr["CRVAL1"])
        m.meta.wcsinfo.dec_ref = float(hdr["CRVAL2"])
        name = f"r0001001001{k:04d}_wfi01_f146_cal.asdf"
        m.save(f"{out_dir}/{name}")
        out.append(name)

    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("in_dir")
    p.add_argument("out_dir")
    p.add_argument("--cadence-min", type=float, default=15.0)
    p.add_argument("--start", default="2026-11-01T00:00:00")
    a = p.parse_args()
    names = convert(a.in_dir, a.out_dir, a.cadence_min, a.start)
    print(f"wrote {len(names)} files to {a.out_dir}")
