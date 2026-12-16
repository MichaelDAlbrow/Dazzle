"""
Copy the light curves (.phot) and plots (.png) of the candidates found by find_variables.py into two
directories: the likely variables (classes periodic, single event and variable) into DIR, and the rejected
candidates (every other class) into REJ. Files are named <field><split>_var_NNNN, e.g.
wfi02_f146_3_4_var_0001.png, where the field is the last part of output_dir in the configuration and the split
is the section label.

    python collect_variables.py config.json [config2.json ...] [--dest DIR] [--rejected-dest REJ] [--no-rejected]

Several configuration files (data sets) can be given. The class is taken from variables.fits (which includes
the run-level 'common period' class) or else from the header of each light curve, whichever directory the files
are in. Each directory gets an index, DIR/variables_index.csv and REJ/rejected_index.csv, listing every file
copied with its field, split, original name, class, period, position, RA/Dec, median flux and significance
(from variables.fits where available).

Default DIR: ./variables_collected; default REJ: DIR followed by _rejected (e.g. ./variables_collected_rejected).
--no-rejected copies the likely variables only.
"""

import argparse
import glob
import os
import re
import shutil

from astropy.table import Table

from context import utils


# the classes of likely variables (as in find_variables.py)
LIKELY = ("periodic", "single event (brightening)", "single event (dimming)", "variable")


def _class_from_phot(vdir: str, name: str) -> str:
    """The class in the header of a light curve file (in variables/ or variables/rejected/), or ''."""
    for d in (vdir, os.path.join(vdir, "rejected")):
        f = os.path.join(d, f"{name}.phot")
        if os.path.isfile(f):
            with open(f) as fh:
                for line in fh:
                    if not line.startswith("#"):
                        break
                    m = re.search(r"\bclass\s+([^,]+)", line)
                    if m:
                        return m.group(1).strip()
    return ""


def collect(config_file: str, dest: str, rejected_dest: str = None) -> list:
    """Copy the files of one run; the rejected candidates go to rejected_dest (not copied if None)."""
    config = utils.read_config(utils.find_config(config_file, __file__))
    out_dir = os.path.normpath(config["output_dir"])
    field = os.path.basename(out_dir)

    # statistics of the candidates, by (section, name)
    info = {}
    summary = os.path.join(out_dir, "variables.fits")
    if os.path.isfile(summary):
        t = Table.read(summary)
        for r in t:
            info[(str(r["section"]), str(r["name"]))] = r

    rows = []
    for vdir in sorted(glob.glob(f"{out_dir}_*/variables")):
        split = os.path.basename(os.path.dirname(vdir))[len(field):]        # e.g. "_3_4"
        rdir = os.path.join(vdir, "rejected")
        names = sorted({os.path.splitext(os.path.basename(f))[0]
                        for d in (vdir, rdir) for f in glob.glob(os.path.join(d, "var_*.phot"))})
        for name in names:
            r = info.get((split, name))
            cls = str(r["class"]) if r is not None and "class" in r.colnames else _class_from_phot(vdir, name)
            likely = cls in LIKELY
            if not likely and rejected_dest is None:
                continue
            dst_dir = dest if likely else rejected_dest
            os.makedirs(dst_dir, exist_ok=True)
            new = f"{field}{split}_{name}"
            for ext in ("phot", "png"):
                # (from either directory: files of runs before rejected/ held the light curves too)
                for d in (vdir, rdir):
                    src = os.path.join(d, f"{name}.{ext}")
                    if os.path.isfile(src):
                        shutil.copy2(src, os.path.join(dst_dir, f"{new}.{ext}"))
                        break

            def get(k, missing=float("nan")):
                return r[k] if r is not None and k in r.colnames else missing

            rows.append(dict(file=new, field=field, split=split,
                             name=name, rejected=not likely, cls=cls,
                             period_hours=get("period_hours"), x_det=get("x_det"), y_det=get("y_det"),
                             ra=get("ra"), dec=get("dec"), median_flux=get("median_flux"),
                             significance=get("significance")))
    print(f"{field}: {sum(not r['rejected'] for r in rows)} variables"
          + (f", {sum(r['rejected'] for r in rows)} rejected" if rejected_dest is not None else "")
          + f" from {len(glob.glob(f'{out_dir}_*/variables'))} sections")
    return rows


def write_index(rows: list, f_name: str) -> None:
    if rows:
        t = Table(rows=rows)
        t.rename_column("cls", "class")
        t.remove_column("rejected")
        t.write(f_name, format="ascii.csv", overwrite=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("configs", nargs="+", help="configuration file(s) of the find_variables.py runs")
    ap.add_argument("--dest", default="variables_collected", help="directory for the likely variables")
    ap.add_argument("--rejected-dest", help="directory for the rejected candidates (default: DEST_rejected)")
    ap.add_argument("--no-rejected", action="store_true", help="do not copy the rejected candidates")
    ap.add_argument("--all", action="store_true", help=argparse.SUPPRESS)   # (old option: now the default)
    args = ap.parse_args()

    dest = os.path.normpath(args.dest)
    rej = None if args.no_rejected else os.path.normpath(args.rejected_dest or f"{dest}_rejected")
    os.makedirs(dest, exist_ok=True)
    if rej is not None:
        os.makedirs(rej, exist_ok=True)
    rows = []
    for c in args.configs:
        rows += collect(c, dest, rej)
    good = [r for r in rows if not r["rejected"]]
    bad = [r for r in rows if r["rejected"]]
    write_index(good, os.path.join(dest, "variables_index.csv"))
    print(f"{len(good)} likely variables copied to {dest} (index: variables_index.csv)")
    if rej is not None:
        write_index(bad, os.path.join(rej, "rejected_index.csv"))
        print(f"{len(bad)} rejected candidates copied to {rej} (index: rejected_index.csv)")
