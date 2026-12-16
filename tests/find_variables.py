"""
Find and characterise variable stars of all kinds (periodic, stochastic, single events) in the difference
images of a test_difference_images.py run.

    python find_variables.py config.json [--redo]

Sections already done (variables/done exists) are not repeated unless --redo, so an interrupted run carries on
where it stopped; a section that fails (e.g. missing difference images) is reported and skipped.

Uses the same configuration file; the PSF is "psf_file" (ideally the empirical ePSF from make_epsf.py).
Options may be set in a "variables" block, e.g. "variables": {"threshold": 8} (see dazzle.variability.DEFAULTS).

For every section, in <output_dir>_i_j/variables/:
    var_maps.fits         detection significance map (primary: the larger of the two channels), with SIG_LAG,
                          SIG_CHI2, CHI2NU, ZLAG, MEAN and NEPOCH extensions
    candidates.fits       the candidates with their statistics, period and class
    var_NNNN.phot         light curves (time, flux, error, chi2, MJD); those of classes other than periodic,
                          single event and variable are in rejected/, as are their plots
    var_NNNN.png          light curve, folded light curves, periodogram, reference cutout, RA/Dec and median
                          flux (for every candidate with at least 10 measurements)

Classes: 'periodic', 'single event (brightening)', 'single event (dimming)', 'variable', 'excess scatter'
(more scatter than the errors, but neither correlated in time nor with outlying epochs: usually residuals on
bright stars), 'weak' (not confirmed by the light curve), 'artefact?' (the variability follows the dither sub-pixel
phase or pointing), 'sampling harmonic' (periodic at a multiple of a period of the exposure sequence), 'too few
points', 'common period' (a period shared with several other candidates of the run) and
'near saturated star' (a non-periodic candidate within the zone of difference-image residuals around a
saturated star; periodic ones there keep their class, with near_saturated = True).
and for the whole run, in <output_dir>/:
    variables.fits        all candidates, with detector position and RA/Dec
    variables.png         where they are, by class

The number of sections processed at once is DAZZLE_PROCESSES (environment variable), by default
a quarter of the CPUs: each process holds all the difference images of its section.
"""

import glob
import os
import sys
import time
import warnings

import numpy as np

MAX_PARALLEL_PROCESSES = max(1, int(os.environ.get("DAZZLE_PROCESSES", max(1, os.cpu_count() // 4))))
_threads = str(max(1, os.cpu_count() // MAX_PARALLEL_PROCESSES))
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, _threads)

from multiprocessing import Pool  # noqa: E402
from functools import partial  # noqa: E402
from astropy.table import Table, vstack  # noqa: E402

from context import utils, photometry, variability, image_io, epsf  # noqa: E402

CADENCE = 15.0  # minutes; only used if the difference images carry no exposure times


# classes whose light curves and plots go in variables/ (the rest go in variables/rejected/)
LIKELY = ("periodic", "single event (brightening)", "single event (dimming)", "variable")

def run_section(config: dict, psf_file: str, zones: list, redo: bool, label: str, origin: tuple, ranges: tuple,
                reference: tuple = None) -> Table | None:
    """process_section, unless it has been done already (and not redo); a failure in one section (e.g. missing
    difference images) is reported and does not stop the others."""
    out = f"{config['output_dir']}{label}/variables"
    if not redo and os.path.isfile(f"{out}/done"):
        print(f"{label}: done before (--redo to repeat)")
        return Table.read(f"{out}/candidates.fits") if os.path.isfile(f"{out}/candidates.fits") else None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            t = process_section(config, psf_file, zones, label, origin, ranges, reference)
    except Exception as e:  # noqa: BLE001
        print(f"{label}: FAILED: {type(e).__name__}: {e}")
        return None
    with open(f"{out}/done", "w") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S\n"))
    return t


def process_section(config: dict, psf_file: str, zones: list, label: str, origin: tuple, ranges: tuple,
                    reference: tuple = None) -> Table | None:

    p = {**variability.DEFAULTS, **config.get("variables", {})}
    section_dir = f"{config['output_dir']}{label}"
    out = f"{section_dir}/variables"
    os.makedirs(out, exist_ok=True)
    # (light curves and plots of an earlier run of this section would be mixed with the new ones)
    for f in glob.glob(f"{out}/var_*.p*") + glob.glob(f"{out}/rejected/var_*.p*"):
        os.remove(f)

    files = utils.difference_image_files(config, section_dir, int(config["difference_image_iterations"]))
    if not files:
        print(f"{label}: no difference images")
        return None
    images = [photometry.Image(f) for f in files]
    photometry.mask_outside_output(images, ranges[0], ranges[1])
    nx, ny = images[0].data.shape
    t0 = time.time()


    # 1. maps
    kernel = variability.psf_kernel(psf_file, origin[0] + nx / 2, origin[1] + ny / 2, int(p["kernel_radius"]))
    maps = variability.variability_maps(images, kernel, clip=p["clip"], chi2_clip=p["chi2_clip"],
                                        xrange=ranges[0], yrange=ranges[1], verbose=False)
    if reference is not None and str(p.get("brightness", "")).lower() == "reference":
        try:
            ref_os = epsf.load_oversampled(reference[0])
            maps["ref_flux"] = variability.reference_flux(ref_os, reference[1], kernel, maps, ranges[0][0], ranges[1][0])
            del ref_os
        except Exception as e:  # noqa: BLE001
            print(f"{label}: no reference brightness ({e}); significance not normalised by brightness")
    # the residuals around saturated stars must not set the normal level of variability
    if zones:
        xs = np.arange(maps["chi2nu"].shape[0]) - maps["dx_max"] + origin[0]
        ys = np.arange(maps["chi2nu"].shape[1]) - maps["dy_max"] + origin[1]
        sm = np.ones(maps["chi2nu"].shape, dtype=bool)
        for zx, zy, za, _ in zones:
            zr = np.sqrt(za / np.pi) + 4.0   # the core and its immediate surroundings
            ix = np.abs(xs - zx) <= zr
            iy = np.abs(ys - zy) <= zr
            if ix.any() and iy.any():
                sub = (xs[ix, None] - zx) ** 2 + (ys[None, iy] - zy) ** 2 <= zr ** 2
                sm[np.ix_(ix, iy)] &= ~sub
        maps["stats_mask"] = sm
    S, valid, _, s_lag, s_chi = variability.significance_map(maps, p)
    hdr = {"DXMAX": (maps["dx_max"], "reference x = map x - DXMAX"), "DYMAX": (maps["dy_max"], "reference y = map y - DYMAX"),
           "SECX0": (int(origin[0]), "detector x of the section origin"), "SECY0": (int(origin[1]), "detector y of the section origin")}
    utils.write_as_fits(f"{out}/var_maps.fits", S, dtype=np.float32, supplementary_header=hdr,
                        supplementary_data={"SIG_LAG": s_lag.astype(np.float32), "SIG_CHI2": s_chi.astype(np.float32),
                                            "CHI2NU": maps["chi2nu"].astype(np.float32), "ZLAG": maps["z_lag"].astype(np.float32),
                                            "MEAN": maps["mean"].astype(np.float32), "NEPOCH": maps["n"].astype(np.int16),
                                            **({"REFFLUX": maps["ref_flux"].astype(np.float32)} if "ref_flux" in maps else {}),
                                            **({"BRIGHT": maps["bright"].astype(np.float32)} if "bright" in maps else {})})

    # 2. candidates
    cands = variability.find_candidates(maps, p)
    # sections overlap their neighbours: keep only the candidates in this section's core
    if reference is not None and len(cands):
        keep = reference[0].in_core(origin[0] + np.asarray(cands["x"], float), origin[1] + np.asarray(cands["y"], float))
        if not keep.all():
            print(f"{label}: {int((~keep).sum())} candidates outside the section core (in a neighbour's) dropped")
            cands = cands[keep]
    n_above = int(np.sum(valid & (S >= p["threshold"])))
    print(f"{label}: {len(cands)} candidates above {p['threshold']:g} sigma ({time.time() - t0:.0f} s for the maps)")
    if len(cands) >= p["max_candidates"]:
        print(f"{label}: WARNING: the candidate limit (max_candidates = {p['max_candidates']}) was reached "
              f"({n_above} pixels above the threshold); only the most significant are measured")
    if len(cands) == 0:
        return None

    # 3, 4. light curves and characterisation
    mjd = np.array([getattr(im, "mjd", np.nan) for im in images], dtype=float)
    if np.all(np.isfinite(mjd)):
        t_days = mjd - mjd[0]
    else:
        t_days = np.arange(len(images)) * CADENCE / 1440.0
        mjd = np.full(len(images), np.nan)
    # periods of the exposure sequence, whose harmonics systematics share
    p["window_periods"] = variability.window_periods(t_days)
    dx = np.array([im.dx_int + im.dx_sub for im in images])
    dy = np.array([im.dy_int + im.dy_sub for im in images])
    psf_grid = photometry.read_psf_grid(psf_file)
    swap = photometry.psf_axes_swapped(psf_file)

    # for the plots: the oversampled reference (cutouts, reference flux) and the WCS (sky coordinates)
    ref_os = None
    if reference is not None:
        try:
            ref_os = epsf.load_oversampled(reference[0])
        except Exception as e:  # noqa: BLE001
            print(f"{label}: no oversampled reference ({e})")
    try:
        wcs = image_io.read_wcs(utils.input_image_files(config)[0])
    except Exception as e:  # noqa: BLE001  (the inputs may not be reachable)
        wcs = None
        print(f"{label}: no WCS ({e})")

    rows = []
    for m, c in enumerate(cands):
        try:
            r = variability.measure_candidate(images, psf_grid, (c["x"], c["y"]), image_offset=origin,
                                              swap_axes=swap, params=p)
        except ValueError as e:
            print(f"{label} candidate {m}: {e}")
            continue
        x, y = (float(v) for v in r["position"])
        info = variability.characterise(t_days, r["flux"], r["err_flux"], (x + dx) % 1.0, (y + dy) % 1.0, p,
                                        dither_x=dx, dither_y=dy)
        if info["n"] < p["min_points_fraction"] * len(images) and info["class"] != "too few points":
            info["class"] = "too few points"
        d_sat, a_sat = variability.saturation_distance(origin[0] + x, origin[1] + y, zones)
        info["near_saturated"] = bool(d_sat <= 0)
        info["saturation_distance"] = d_sat
        if info["near_saturated"] and info["class"] in ("variable", "excess scatter", "weak", "artefact?", "too few points"):
            info["class"] = "near saturated star"
        name = f"var_{m:04d}"
        xd, yd = origin[0] + x, origin[1] + y
        ra = dec = np.nan
        if wcs is not None:
            try:
                ra, dec = image_io.pixel_to_sky(wcs, xd, yd)
            except Exception:  # noqa: BLE001
                pass
        ref_flux = np.nan
        if ref_os is not None and psf_grid is not None:
            try:
                sp = photometry.StarPSF(psf_grid, xd, yd, half_width=4.0, swap_axes=swap)
                ref_flux = variability.reference_star_flux(ref_os, reference[0], xd, yd, sp)
            except Exception as e:  # noqa: BLE001
                print(f"{label} {name}: no reference flux ({e})")
        med_diff = float(np.nanmedian(r["flux"])) if np.any(np.isfinite(r["flux"])) else np.nan
        info["ra"], info["dec"] = ra, dec
        info["reference_flux"] = ref_flux
        info["median_difference_flux"] = med_diff
        info["median_flux"] = ref_flux + med_diff
        # light curves and plots of likely variables in variables/, of the rest in variables/rejected/
        pdir = out if info["class"] in LIKELY else f"{out}/rejected"
        os.makedirs(pdir, exist_ok=True)
        np.savetxt(f"{pdir}/{name}.phot", np.column_stack([t_days * 1440.0, r["flux"], r["err_flux"], r["chi2"], mjd]),
                   fmt="%12.4f %14.5f %12.5f %12.4f %16.8f",
                   header=f"{label} {name}: reference position {x:.3f} {y:.3f}, detector {origin[0] + x:.3f} {origin[1] + y:.3f}, "
                          f"RA {ra:.6f} Dec {dec:.6f}\n"
                          f"median flux {info['median_flux']:.2f} (reference {ref_flux:.2f} + median difference {med_diff:.2f})\n"
                          f"class {info['class']}, period {info['period'] * 24:.5f} h\n"
                          f"t(min)  flux  err_flux  chi2  mjd_mid(UTC)")
        if np.sum(np.isfinite(r["flux"])) >= 10:
            cut, ext = (variability.reference_cutout(ref_os, reference[0], xd, yd, p["cutout_half_width"])
                        if ref_os is not None else (None, None))
            lines = [f"{label} {name}",
                     f"detector x, y  {xd:9.2f} {yd:9.2f}",
                     f"RA   {ra:12.6f} deg" if np.isfinite(ra) else "RA   (no WCS)",
                     f"Dec  {dec:12.6f} deg" if np.isfinite(dec) else "Dec  (no WCS)"]
            if np.isfinite(ra):
                from astropy.coordinates import SkyCoord
                import astropy.units as u
                sc = SkyCoord(ra * u.deg, dec * u.deg)
                lines.append(f"     {sc.ra.to_string(u.hour, sep=':', precision=2)} "
                             f"{sc.dec.to_string(u.deg, sep=':', precision=1, alwayssign=True)}")
            lines += ["",
                      f"median flux        {info['median_flux']:10.1f}",
                      f"  reference flux   {ref_flux:10.1f}",
                      f"  median diff flux {med_diff:10.1f}",
                      f"amplitude (5-95%)  {info['amplitude']:10.1f}",
                      "",
                      f"class  {info['class']}",
                      f"significance {float(c['significance']):.1f} ({c['channel']})",
                      f"error scale  {info.get('error_scale', 1.0):.2f}"]
            variability.plot_candidate(f"{pdir}/{name}.png", t_days * 24.0, r["flux"], r["err_flux"], info,
                                       title=f"{label} {name} at detector ({xd:.1f}, {yd:.1f})",
                                       cutout=cut, extent=ext, position=(xd, yd), lines=lines)
        rows.append(dict(section=label, name=name, x_ref=x, y_ref=y, x_det=origin[0] + x, y_det=origin[1] + y,
                         x_map=float(c["x"]), y_map=float(c["y"]), position_refined=bool(r["refined"]),
                         significance=float(c["significance"]), channel=str(c["channel"]),
                         sig_lag=float(c["sig_lag"]), sig_chi2=float(c["sig_chi2"]), z_lag_map=float(c["z_lag"]),
                         chi2nu_map=float(c["chi2nu_map"]), period_hours=info["period"] * 24.0,
                         **{k: v for k, v in info.items() if k != "period"}))
    del ref_os
    if not rows:
        return None
    t = Table(rows=rows)
    t.write(f"{out}/candidates.fits", overwrite=True)
    print(f"{label}: done in {time.time() - t0:.0f} s; " +
          ", ".join(f"{np.sum(t['class'] == k)} {k}" for k in sorted(set(t["class"]))))
    return t


def summary_plot(f_name: str, t: Table, config: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 8))
    for k, mk in zip(sorted(set(t["class"])), "os^vDPX*<>"):
        s = t["class"] == k
        ax.scatter(t["x_det"][s], t["y_det"][s], marker=mk, s=18, label=f"{k} ({s.sum()})")
    ax.set_xlim(config["input_xrange"])
    ax.set_ylim(config["input_yrange"])
    ax.set_aspect("equal")
    ax.set_xlabel("detector x")
    ax.set_ylabel("detector y")
    ax.legend(fontsize=8, loc="upper right")
    ax.set_title(f"{len(t)} variable-star candidates")
    fig.savefig(f_name, dpi=100)
    plt.close(fig)


if __name__ == "__main__":

    redo = "--redo" in sys.argv[2:]
    config_data = utils.read_config(utils.find_config(sys.argv[1], __file__))
    config_data.setdefault("image_splits", 1)
    config_data.setdefault("difference_image_iterations", 5)

    psf_file = utils.find_psf_file(config_data, __file__)
    if psf_file is None:
        sys.exit("No PSF grid: set \"psf_file\" in the configuration (ideally the ePSF from make_epsf.py).")
    print(f"PSF grid: {psf_file}")

    splits = config_data["image_splits"]
    sx = (config_data["input_xrange"][1] - config_data["input_xrange"][0]) // splits
    sy = (config_data["input_yrange"][1] - config_data["input_yrange"][0]) // splits
    # section geometry (origin and output range), as reconstructed for the ePSF
    sections = {sec.label: sec for sec in epsf.sections_from_config(config_data)}
    labels, origins, ranges, references = [], [], [], []
    for i in range(splits):
        for j in range(splits):
            lab = f"_{i}_{j}"
            if lab in sections:
                labels.append(lab)
                origins.append((sections[lab].x0, sections[lab].y0))
                ranges.append((sections[lab].xrange, sections[lab].yrange))
                references.append((sections[lab], sections[lab].oversample))

    # saturated cores (low coverage) in all sections, in detector coordinates: a star saturated in one
    # section leaves residuals in its neighbours too
    p = {**variability.DEFAULTS, **config_data.get("variables", {})}
    zones = []
    for sec in sections.values():
        try:
            for zx, zy, a, r in variability.saturated_zones(epsf.coverage(sec), sec.xrange[0], sec.yrange[0], p):
                zones.append((sec.x0 + zx, sec.y0 + zy, a, r))
        except FileNotFoundError:
            pass
    print(f"{len(zones)} saturated stars")

    t_start = time.time()
    if MAX_PARALLEL_PROCESSES > 1 and len(labels) > 1:
        with Pool(min(len(labels), MAX_PARALLEL_PROCESSES)) as pool:
            tables = pool.starmap(partial(run_section, config_data, psf_file, zones, redo), zip(labels, origins, ranges, references))
    else:
        tables = [run_section(config_data, psf_file, zones, redo, *args) for args in zip(labels, origins, ranges, references)]

    tables = [t for t in tables if t is not None and len(t)]
    if not tables:
        sys.exit("No candidates found.")
    t = vstack(tables)

    # periods shared by many candidates are systematics (e.g. the exposure or dither pattern), not stars
    per = np.asarray(t["class"]) == "periodic"
    t["common_period"] = np.zeros(len(t), dtype=bool)
    if per.sum() >= 5:
        lp = np.log(np.asarray(t["period_hours"], dtype=float))
        for k in np.nonzero(per)[0]:
            n_same = np.sum(per & (np.abs(lp - lp[k]) < 0.005))
            if n_same >= max(3, p["max_common_period"] * per.sum()):
                t["common_period"][k] = True
        t["class"] = t["class"].astype("U32")
        t["class"][t["common_period"]] = "common period"
        if t["common_period"].any():
            print(f"{t['common_period'].sum()} periodic candidates share their period with many others: class 'common period'")
            for row in t[t["common_period"]]:
                vdir = f"{config_data['output_dir']}{row['section']}/variables"
                os.makedirs(f"{vdir}/rejected", exist_ok=True)
                for ext in ("phot", "png"):
                    src = f"{vdir}/{row['name']}.{ext}"
                    if os.path.isfile(src):
                        os.replace(src, f"{vdir}/rejected/{row['name']}.{ext}")

    # sky positions from the reference (first) image's WCS
    try:
        files = utils.input_image_files(config_data)
        wcs = image_io.read_wcs(files[0])
        sky = np.array([image_io.pixel_to_sky(wcs, x, y) for x, y in zip(t["x_det"], t["y_det"])])
        t["ra"], t["dec"] = sky[:, 0], sky[:, 1]
    except Exception as e:  # the inputs may not be reachable from here
        print(f"No sky positions ({e})")

    t.sort("significance", reverse=True)
    t.write(f"{config_data['output_dir']}/variables.fits", overwrite=True)
    summary_plot(f"{config_data['output_dir']}/variables.png", t, config_data)
    print(f"\n{len(t)} candidates in {time.time() - t_start:.0f} s: " +
          ", ".join(f"{np.sum(t['class'] == k)} {k}" for k in sorted(set(t["class"]))))
    print(f"Written to {config_data['output_dir']}/variables.fits")
