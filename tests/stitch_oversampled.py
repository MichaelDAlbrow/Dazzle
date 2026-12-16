"""
Stitch the oversampled images of the sections (image_splits) of a test_difference_images.py run into one
image of the whole detector (or of a region of it).

    python stitch_oversampled.py config.json [--bin B] [--region X0 X1 Y0 Y1] [--output FILE] [--no-wcs]

Uses the same configuration file. Each section's latest oversampled_*.fits is placed on a common grid of
oversampled samples, so that output pixel (i, j) (0-based, FITS x = NAXIS1, y = NAXIS2) is at detector position

    x = DETX0 - 0.5 + (B * i + (B - 1) / 2) / OVERSAMP,   y = DETY0 - 0.5 + (B * j + (B - 1) / 2) / OVERSAMP

(DETX0, DETY0, OVERSAMP and BINNING are in the header). --bin B averages B x B samples (B must divide the
oversampling factor; e.g. 10 gives native pixels). Each section contributes its core (its own tile); with
overlapping sections (current test_difference_images.py) there are no gaps between them. Pixels outside every
section's output range are NaN (the outer edges of the detector, and the joins in runs made before sections
overlapped).

A full detector at 10x oversampling is 40880 x 40880 samples (6.7 GB as 32-bit floats). The file is written
through a memory map, so this does not need that much memory, but use --bin or --region for something
smaller to look at.

Unless --no-wcs, a TAN-SIP WCS fitted to the WCS of the first input image is added (needs the inputs to be
reachable).

Output: <output_dir>/oversampled_stitched.fits unless --output.
"""

import argparse
import os
import time

import numpy as np
from astropy.io import fits

from context import utils, epsf, image_io


def _fit_wcs(wcs, det_x0: float, det_y0: float, nx: int, ny: int, scale: float):
    """TAN-SIP astropy WCS for output pixels, fitted to the input-image WCS on a grid of points.
    scale = detector pixels per output pixel."""
    from astropy.coordinates import SkyCoord
    from astropy.wcs.utils import fit_wcs_from_points
    i = np.linspace(0, nx - 1, 25)
    j = np.linspace(0, ny - 1, 25)
    ii, jj = [a.ravel() for a in np.meshgrid(i, j)]
    xd = det_x0 - 0.5 + (ii + 0.5) * scale
    yd = det_y0 - 0.5 + (jj + 0.5) * scale
    if hasattr(wcs, "all_pix2world"):
        ra, dec = wcs.all_pix2world(xd, yd, 0)
    else:  # gwcs
        ra, dec = wcs(xd, yd, with_bounding_box=False)
    sky = SkyCoord(np.asarray(ra), np.asarray(dec), unit="deg")
    return fit_wcs_from_points((ii, jj), sky, projection="TAN", sip_degree=3)


def _create_fits(f_name: str, header: fits.Header, ny: int, nx: int) -> np.memmap:
    """An empty float32 FITS image of (ny, nx), opened as a writable memory map (big-endian)."""
    hdu = fits.PrimaryHDU(data=np.zeros((1, 1), dtype=np.float32))
    hdu.header.extend(header, unique=True)
    hdu.header["NAXIS1"] = nx
    hdu.header["NAXIS2"] = ny
    head = hdu.header.tostring().encode("ascii")
    total = len(head) + ((4 * nx * ny + 2879) // 2880) * 2880
    with open(f_name, "wb") as f:
        f.write(head)
        f.seek(total - 1)
        f.write(b"\0")
    return np.memmap(f_name, dtype=">f4", mode="r+", offset=len(head), shape=(ny, nx))


def stitch(config_data: dict, binning: int = 1, region: tuple = None, output: str = None, with_wcs: bool = True) -> str:
    sections = epsf.sections_from_config(config_data)
    os_ = sections[0].oversample
    if any(s.oversample != os_ for s in sections):
        raise ValueError("The sections have different oversampling factors.")
    if os_ % binning:
        raise ValueError(f"--bin {binning} must divide the oversampling factor {os_}.")

    # detector pixel extent of each section's output range
    ext = [(s.x0 + s.xrange[0], s.x0 + s.xrange[1], s.y0 + s.yrange[0], s.y0 + s.yrange[1]) for s in sections]
    if region is None:
        X0, X1 = min(e[0] for e in ext), max(e[1] for e in ext)
        Y0, Y1 = min(e[2] for e in ext), max(e[3] for e in ext)
    else:
        X0, X1, Y0, Y1 = (int(v) for v in region)
    k = os_ // binning                       # output pixels per detector pixel
    nx, ny = (X1 - X0) * k, (Y1 - Y0) * k
    print(f"{len(sections)} sections; detector x {X0}-{X1}, y {Y0}-{Y1}; output {nx} x {ny} "
          f"({4 * nx * ny / 1e9:.2f} GB) at {k} pixels per detector pixel")

    if output is None:
        output = os.path.join(config_data["output_dir"], "oversampled_stitched.fits")
    hdr = fits.Header()
    if with_wcs:
        try:
            wcs = image_io.read_wcs(utils.input_image_files(config_data)[0])
            hdr.update(_fit_wcs(wcs, X0, Y0, nx, ny, 1.0 / k).to_header(relax=True))
        except Exception as e:  # noqa: BLE001  (the inputs may not be reachable)
            print(f"No WCS ({e})")
    hdr["OVERSAMP"] = (os_, "oversampling factor of the sections")
    hdr["BINNING"] = (binning, "samples averaged per output pixel, each axis")
    hdr["DETX0"] = (X0, "first detector pixel x (0-based); its left edge is at DETX0 - 0.5")
    hdr["DETY0"] = (Y0, "first detector pixel y (0-based); its bottom edge is at DETY0 - 0.5")
    hdr["COMMENT"] = "detector x = DETX0 - 0.5 + (BINNING * i + (BINNING - 1) / 2) / OVERSAMP, i 0-based"
    hdr["COMMENT"] = "NaN: outside every section's output range"
    out = _create_fits(output, hdr, ny, nx)
    out[:] = np.nan

    filled = np.zeros(len(sections), dtype=int)
    for n, (s, e) in enumerate(zip(sections, ext)):
        # the part of the section's output range in its core (sections overlap their neighbours) and in the
        # region, in detector pixels
        a0, a1 = max(e[0], s.core[0], X0), min(e[1], s.core[1], X1)
        b0, b1 = max(e[2], s.core[2], Y0), min(e[3], s.core[3], Y1)
        if a0 >= a1 or b0 >= b1:
            continue
        img = fits.getdata(s.oversampled_file).astype(np.float32)          # [y, x]
        sub = img[(b0 - e[2]) * os_:(b1 - e[2]) * os_, (a0 - e[0]) * os_:(a1 - e[0]) * os_]
        if binning > 1:
            sy, sx = sub.shape
            sub = sub.reshape(sy // binning, binning, sx // binning, binning).mean(axis=(1, 3))
        oy, ox = (b0 - Y0) * k, (a0 - X0) * k
        target = out[oy:oy + sub.shape[0], ox:ox + sub.shape[1]]
        if np.any(np.isfinite(target)):
            print(f"{s.label}: overlaps a section already placed; overwriting")
        target[:] = sub
        filled[n] = sub.size
        print(f"{s.label}: placed at output ({ox}, {oy})")
        del img, sub
    out.flush()
    del out
    print(f"{np.sum(filled > 0)} sections placed")
    return output


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--bin", type=int, default=1, help="average B x B oversampled samples (B divides the oversampling)")
    ap.add_argument("--region", type=int, nargs=4, metavar=("X0", "X1", "Y0", "Y1"),
                    help="detector pixel region (0-based, end exclusive)")
    ap.add_argument("--output", help="output file (default <output_dir>/oversampled_stitched.fits)")
    ap.add_argument("--no-wcs", action="store_true", help="do not fit a WCS")
    args = ap.parse_args()

    config_data = utils.read_config(utils.find_config(args.config, __file__))
    config_data.setdefault("expand_factor", 1.2)
    config_data.setdefault("image_splits", 1)
    t0 = time.time()
    f = stitch(config_data, args.bin, args.region, args.output, not args.no_wcs)
    print(f"Written {f} in {time.time() - t0:.0f} s")
