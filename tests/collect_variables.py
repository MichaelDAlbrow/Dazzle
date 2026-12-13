"""
Copy the light curves (.phot) and plots (.png) of the likely variables found by find_variables.py into one
directory, named <field><split>_var_NNNN, e.g. wfi02_f146_3_4_var_0001.png, where the field is the last part
of output_dir in the configuration and the split is the section label.

    python collect_variables.py config.json [config2.json ...] [--dest DIR] [--all]

Several configuration files (data sets) can be given. Only the likely variables are copied: the classes periodic,
single event and variable, taken from variables.fits (which includes the run-level 'common period' class) or
else from the header of each light curve, whichever directory the files are in; --all also copies the other
candidates, into DIR/rejected/. An index, DIR/variables_index.csv, lists every file copied with its field, split, original
name, class, period, position, RA/Dec and median flux (from variables.fits where available).
Default DIR: ./variables_collected.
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


def collect(config_file: str, dest: str, include_rejected: bool = False) -> list:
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
            if not likely and not include_rejected:
                continue
            dst_dir = dest if likely else os.path.join(dest, "rejected")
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

            rows.append(dict(file=os.path.relpath(os.path.join(dst_dir, new), dest), field=field, split=split,
                             name=name, rejected=not likely, cls=cls,
                             period_hours=get("period_hours"), x_det=get("x_det"), y_det=get("y_det"),
                             ra=get("ra"), dec=get("dec"), median_flux=get("median_flux"),
                             significance=get("significance")))
    print(f"{field}: {sum(not r['rejected'] for r in rows)} variables"
          + (f", {sum(r['rejected'] for r in rows)} rejected" if include_rejected else "")
          + f" from {len(glob.glob(f'{out_dir}_*/variables'))} sections")
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("configs", nargs="+", help="configuration file(s) of the find_variables.py runs")
    ap.add_argument("--dest", default="variables_collected", help="directory to copy to")
    ap.add_argument("--all", action="store_true", help="also copy the rejected candidates, into DEST/rejected/")
    args = ap.parse_args()

    os.makedirs(args.dest, exist_ok=True)
    rows = []
    for c in args.configs:
        rows += collect(c, args.dest, args.all)
    if rows:
        t = Table(rows=rows)
        t.rename_column("cls", "class")
        t.write(os.path.join(args.dest, "variables_index.csv"), format="ascii.csv", overwrite=True)
    print(f"{len(rows)} copied to {args.dest} (index: variables_index.csv)")
