#!/usr/bin/env python
"""How much light escapes the residual gas: dusty images over the reproduction's.

    python plot_dust_visibility.py --work /scratch/nyd2jp/clusterlight/gasdust \
        [--ref /scratch/nyd2jp/clusterlight/repro] [--mcl 3000 300 30000] [--refresh]

For every image label present in both WORK (made with --gas-dust and/or --av) and REF
(same method without dust), the escaping fraction per band is total flux(WORK) /
total flux(REF). Plotted against age by eps_ff, median over runs with a 16-84 per cent
bootstrap band; rows R / B / UV, columns Sigma_cloud, one figure per mass. A second
figure shows the residual gas mass (GASMASS header). Table cached in
WORK/dust_visibility.csv; figures in WORK/plots_dust/.
"""
import argparse
import glob
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from astropy.io import fits  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from boot import boot_stat  # noqa: E402

COL = ["#08306b", "#2878b5", "#2ca02c", "#f28e2b", "#d62728"]
LBL = re.compile(r"M(\d+)_(sigma\dp\d)_(sfe_ff\d+)_run(\w+?)_t(\d+(?:\.\d+)?)Myr_SPISEA\.fits$")
BANDS = ("R", "B", "UV")


def table(work, ref):
    rows = []
    for p in sorted(glob.glob(os.path.join(work, "fits_images_spisea", "*_SPISEA.fits"))):
        f = os.path.basename(p)
        m = LBL.search(f)
        q = os.path.join(ref, "fits_images_spisea", f)
        if not m or not os.path.exists(q):
            continue
        r = dict(mcl=int(m.group(1)), sigma=m.group(2), eps_ff=m.group(3), run=m.group(4),
                 age_myr=float(m.group(5)))
        with fits.open(p) as a, fits.open(q) as b:
            h = a["R"].header
            r["gas_msun"] = h.get("GASMASS", np.nan)
            r["av_median"] = h.get("GASAVMED", h.get("AV", np.nan))
            for band in BANDS:
                if band in a and band in b:
                    fr = float(np.nansum(b[band].data))
                    r["f_" + band] = float(np.nansum(a[band].data)) / fr if fr > 0 else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--work", required=True)
    ap.add_argument("--ref", default="/scratch/nyd2jp/clusterlight/repro/")
    ap.add_argument("--mcl", nargs="*", type=int, default=[3000, 300, 30000])
    ap.add_argument("--refresh", action="store_true")
    a = ap.parse_args()
    for p in (a.work, a.ref):
        if os.path.realpath(p).startswith("/standard"):
            raise SystemExit("refusing /standard (Rivanna rule)")
    tab = os.path.join(a.work, "dust_visibility.csv")
    if os.path.exists(tab) and not a.refresh:
        d = pd.read_csv(tab, dtype={"run": str})
    else:
        d = table(a.work, a.ref)
        if d.empty:
            raise SystemExit("no image label found in both --work and --ref")
        d.to_csv(tab, index=False)
        print("wrote", tab, len(d), "image pairs")
    out = os.path.join(a.work, "plots_dust")
    os.makedirs(out, exist_ok=True)
    keys = ["sigma", "eps_ff", "age_myr"]
    for mcl in a.mcl:
        dm = d[d.mcl == mcl]
        if dm.empty:
            continue
        sig = sorted(dm.sigma.unique())
        fig, ax = plt.subplots(len(BANDS), len(sig), figsize=(6 * len(sig), 3.3 * len(BANDS)),
                               sharex=True, sharey=True, squeeze=False)
        fig2, ax2 = plt.subplots(1, len(sig), figsize=(6 * len(sig), 3.6), sharey=True, squeeze=False)
        for c, s in enumerate(sig):
            ds = dm[dm.sigma == s]
            for i, e in enumerate(sorted(ds.eps_ff.unique())):
                de = ds[ds.eps_ff == e]
                lab = r"$\varepsilon_{\rm ff}$ = %.2f" % (int(e[6:]) / 100)
                for r, band in enumerate(BANDS):
                    col = "f_" + band
                    if col not in de:
                        continue
                    q = de.groupby("age_myr")[col].median()
                    b = boot_stat(de.assign(reliable=True), col + "_median", keys).set_index("age_myr")
                    b = b.reindex(q.index)
                    ax[r][c].fill_between(q.index, b.lo, b.hi, color=COL[i % len(COL)], alpha=0.15, lw=0)
                    ax[r][c].plot(q.index, q, "-o", ms=3.5, color=COL[i % len(COL)], label=lab)
                g = de.groupby("age_myr").gas_msun.median()
                ax2[0][c].plot(g.index, g, "-o", ms=3.5, color=COL[i % len(COL)], label=lab)
            title = r"$M_{\rm cl}$=%d, $\Sigma_{\rm cloud}$=%s g cm$^{-2}$" % (
                mcl, s.replace("sigma", "").replace("p", "."))
            ax[0][c].set_title(title)
            ax2[0][c].set_title(title)
            ax[-1][c].set_xlabel("Age (Myr)")
            ax2[0][c].set_xlabel("Age (Myr)")
            for x in list(ax[:, c]) + [ax2[0][c]]:
                for sp in ("top", "right"):
                    x.spines[sp].set_visible(False)
        names = {"R": "F814W", "B": "F435W", "UV": "F275W"}
        for r, band in enumerate(BANDS):
            ax[r][0].set_ylabel(f"light escaping ({names[band]})")
            ax[r][0].set_ylim(-0.02, 1.05)
        ax[0][-1].legend(frameon=False, fontsize=9)
        ax2[0][0].set_ylabel(r"residual gas ($M_\odot$, median over runs)")
        ax2[0][-1].legend(frameon=False, fontsize=9)
        for f_, name in ((fig, f"escaping_light_M{mcl}.png"), (fig2, f"residual_gas_M{mcl}.png")):
            f_.tight_layout()
            f_.savefig(os.path.join(out, name), dpi=150)
            print("wrote", os.path.join(out, name))


if __name__ == "__main__":
    main()
