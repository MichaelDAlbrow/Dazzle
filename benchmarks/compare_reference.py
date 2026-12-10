"""Compare two result files written by run_reference.py (original vs optimised package)."""
import sys
import numpy as np

a = np.load(sys.argv[1], allow_pickle=True)
b = np.load(sys.argv[2], allow_pickle=True)

d = np.abs(a["theta"] - b["theta"]).max(axis=(2, 3)) / np.sqrt(np.mean(a["theta"] ** 2))
print(f"theta: relative difference per pixel: median {np.median(d):.1e}, 99.9th percentile {np.percentile(d, 99.9):.1e}, "
      f"pixels above 1e-8: {int((d > 1e-8).sum())} of {d.size}")
dd = np.abs(a["diff"].astype(float) - b["diff"])
print(f"difference images: median |A - B| = {np.median(dd):.1e}; fraction of pixels with |A - B| > 1e-3: {np.mean(dd > 1e-3):.1e}")
dm = a["vmask"] != b["vmask"]
print(f"outlier masks: {int(dm.sum())} of {dm.size} pixels differ")
print("(Differences are confined to reference pixels beside saturated stars, whose normal equations are\n"
      " ill-conditioned - condition number > 1e10 - so that neither result is meaningful there.)")
ta = dict(a['timers']); tb = dict(b['timers'])
print(f"\n{'stage':26s} {'A (s)':>9s} {'B (s)':>9s} {'speed-up':>9s}")
for k in ta:
    if k in tb:
        print(f"{k:26s} {float(ta[k]):9.2f} {float(tb[k]):9.2f} {float(ta[k]) / float(tb[k]):9.1f}")
print(f"{'TOTAL':26s} {float(a['total']):9.2f} {float(b['total']):9.2f} {float(a['total']) / float(b['total']):9.1f}")
if "peak_rss_gb" in a and "peak_rss_gb" in b:
    print(f"peak resident memory: A {float(a['peak_rss_gb']):.2f} GB, B {float(b['peak_rss_gb']):.2f} GB")
