#!/usr/bin/env python
"""Bound fraction vs age, from the image headers (NBOUND / NTOTAL per snapshot).

    python plot_bound_fraction.py [--work W] [--mcl 3000 300 30000] [--refresh]

Doga's image step already writes NBOUND (snowballing-bound stars) and NTOTAL
(all stars) into every FITS header, so this works on the reproduction outputs
too. For selection variants (--all-stars, --pm-cut) it also plots
NSTARS / NTOTAL (dashed), the fraction of stars that made it into the image.
Median over runs; one figure per cluster mass, one column per Sigma_cloud.
Writes W/plots_bound/ and a cached table W/bound_fraction.csv.
"""
import argparse
import glob
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from astropy.io import fits  # noqa: E402

COL = ["#08306b", "#2878b5", "#2ca02c", "#f28e2b", "#d62728"]
LBL = re.compile(r"M(\d+)_(sigma\dp\d)_(sfe_ff\d+)_run(\w+)_t(\d+(?:\.\d+)?)Myr_SPISEA\.fits$")

ap = argparse.ArgumentParser()
ap.add_argument("--work", default="/scratch/nyd2jp/clusterlight/repro/")
ap.add_argument("--mcl", nargs="*", type=int, default=[3000, 300, 30000])
ap.add_argument("--refresh", action="store_true", help="re-read headers even if the table exists")
a = ap.parse_args()
if os.path.realpath(a.work).startswith("/standard"):
    raise SystemExit("refusing /standard (Rivanna rule)")
tab = os.path.join(a.work, "bound_fraction.csv")
if os.path.exists(tab) and not a.refresh:
    d = pd.read_csv(tab, dtype={"run": str})
else:
    rows = []
    for p in glob.glob(os.path.join(a.work, "fits_images_spisea", "*_SPISEA.fits")):
        m = LBL.search(os.path.basename(p))
        if not m:
            continue
        try:
            h = fits.getheader(p, "R")
        except Exception:
            continue
        rows.append(dict(mcl=int(m.group(1)), sigma=m.group(2), eps_ff=m.group(3), run=m.group(4),
                         age_myr=float(m.group(5)), nbound=h.get("NBOUND"), ntotal=h.get("NTOTAL"),
                         nstars=h.get("NSTARS")))
    if not rows:
        raise SystemExit(f"no FITS images in {os.path.join(a.work, 'fits_images_spisea')}")
    d = pd.DataFrame(rows)
    d.to_csv(tab, index=False)
    print("wrote", tab, len(d), "images")
d["f_bound"] = d.nbound / d.ntotal
d["f_image"] = d.nstars / d.ntotal
show_image = (d.nstars != d.nbound).mean() > 0.05      # a selection variant
out = os.path.join(a.work, "plots_bound")
os.makedirs(out, exist_ok=True)
for mcl in a.mcl:
    dm = d[d.mcl == mcl]
    if dm.empty:
        continue
    sig = sorted(dm.sigma.unique())
    fig, axes = plt.subplots(1, len(sig), figsize=(6 * len(sig), 4.2), sharey=True, squeeze=False)
    for ax, s in zip(axes[0], sig):
        ds = dm[dm.sigma == s]
        for i, e in enumerate(sorted(ds.eps_ff.unique())):
            q = ds[ds.eps_ff == e].groupby("age_myr")[["f_bound", "f_image"]].median()
            lab = r"$\varepsilon_{\rm ff}$ = %.2f" % (int(e.split("ff")[1]) / 100)
            ax.plot(q.index, q.f_bound, "-o", ms=3.5, color=COL[i % len(COL)], label=lab)
            if show_image:
                ax.plot(q.index, q.f_image, "--", lw=1.2, color=COL[i % len(COL)])
        ax.set_title(r"$M_{\rm cl}$=%d, $\Sigma_{\rm cloud}$=%s g cm$^{-2}$"
                     % (mcl, s.replace("sigma", "").replace("p", ".")))
        ax.set_xlabel("Age (Myr)")
        ax.set_ylim(0, 1.02)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0][0].set_ylabel("bound fraction (median over runs)"
                          + ("\ndashed: fraction in the image" if show_image else ""))
    axes[0][0].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    f = os.path.join(out, f"bound_fraction_M{mcl}.png")
    fig.savefig(f, dpi=150)
    print("wrote", f)
