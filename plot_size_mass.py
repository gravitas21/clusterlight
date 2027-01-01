#!/usr/bin/env python
"""R_eff against cluster mass across M300 / M3000 / M30000, by eps_ff.

    python plot_size_mass.py [--work W] [--band R] [--col r_eff_pc_median] [--ages 3 10 20]
                             [--obs 2.548 0.242] [--no-obs]

x axis: the bound stellar mass (median over runs) from W/half_mass.csv when it exists
(half_mass.py, ONLY_HALFMASS=1); else the M_cl label, which is not the stellar mass,
so then no observed relation is drawn. y: Doga's median R_eff over runs, with 16-84
per cent bootstrap error bars from the per-run table. Rows: Sigma_cloud; columns: ages.
Observed relation (dashed): R_eff = A (M / 1e4 Msun)^B pc; default A = 2.548 pc, B = 0.242,
the all-ages LEGUS fit of Brown & Gnedin 2021 (arXiv:2106.12420, Table 2; checked). Their
1-10 Myr fit is A = 2.365, B = 0.180 (--obs 2.365 0.180). For the clusters themselves and
the Milky Way systems of Kuhn+19 use plot_obs_sizes.py. Writes W/plots_sizemass/.
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from boot import boot_stat  # noqa: E402

COL = ["#08306b", "#2878b5", "#2ca02c", "#f28e2b", "#d62728"]
ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--work", default="/scratch/nyd2jp/clusterlight/repro/")
ap.add_argument("--band", default="R")
ap.add_argument("--col", default="r_eff_pc_median")
ap.add_argument("--ages", nargs="*", type=float, default=[3, 10, 20])
ap.add_argument("--obs", nargs=2, type=float, default=[2.548, 0.242], metavar=("A", "B"))
ap.add_argument("--no-obs", action="store_true")
a = ap.parse_args()
avg = pd.read_csv(os.path.join(a.work, "master_params_spisea_cassum26_avg.csv"))
avg = avg[avg.band == a.band]
avg["age_myr"] = avg.age_myr.round(3)
mpath = os.path.join(a.work, "master_params_spisea_cassum26.csv")
keys = ["mcl", "sigma", "eps_ff", "age_myr"]
err = None
if os.path.exists(mpath):
    m = pd.read_csv(mpath, dtype={"run": str})
    m = m[m.band == a.band]
    m["age_myr"] = m.age_myr.round(3)
    err = boot_stat(m, a.col, keys).set_index(keys)
hm = os.path.join(a.work, "half_mass.csv")
stellar = os.path.exists(hm)
if stellar:
    h = pd.read_csv(hm, dtype={"run": str})
    h["age_myr"] = h.age_myr.round(3)
    mass = h.groupby(keys).m_sel.median().rename("mass")
    avg = avg.merge(mass.reset_index(), on=keys, how="left")
    xlabel = r"bound stellar mass ($M_\odot$, median over runs)"
else:
    avg["mass"] = avg.mcl.astype(float)
    xlabel = r"$M_{\rm cl}$ (label; not the stellar mass)"
sig = sorted(avg.sigma.unique())
fig, ax = plt.subplots(len(sig), len(a.ages), figsize=(4.3 * len(a.ages), 3.9 * len(sig)),
                       sharex=True, sharey=True, squeeze=False)
for r, s in enumerate(sig):
    for c, age in enumerate(a.ages):
        x = ax[r][c]
        d = avg[(avg.sigma == s) & (np.isclose(avg.age_myr, age))]
        for i, e in enumerate(sorted(d.eps_ff.unique())):
            q = d[d.eps_ff == e].sort_values("mass")
            yerr = None
            if err is not None:
                b = err.reindex(pd.MultiIndex.from_frame(q[keys]))
                yerr = np.vstack([q[a.col].to_numpy() - b.lo.to_numpy(), b.hi.to_numpy() - q[a.col].to_numpy()])
                yerr = np.where(np.isfinite(yerr), np.clip(yerr, 0, None), 0)
            x.errorbar(q.mass, q[a.col], yerr=yerr, fmt="-o", ms=4, capsize=2, color=COL[i % len(COL)],
                       label=r"$\varepsilon_{\rm ff}$ = %.2f" % (int(e[6:]) / 100))
        if stellar and not a.no_obs:
            mm = np.logspace(1.5, 5, 50)
            x.plot(mm, a.obs[0] * (mm / 1e4) ** a.obs[1], "--", color="0.45", lw=1.2,
                   label="LEGUS fit (Brown & Gnedin 21)" if (r, c) == (0, 0) else None)
        x.set_xscale("log")
        x.set_yscale("log")
        x.set_title(r"$\Sigma_{\rm cloud}$=%s g cm$^{-2}$, %g Myr" % (s.replace("sigma", "").replace("p", "."), age),
                    fontsize=10)
        for sp in ("top", "right"):
            x.spines[sp].set_visible(False)
        if r == len(sig) - 1:
            x.set_xlabel(xlabel)
    what = "EFF fit" if "efffit" in a.col else "half-light"
    ax[r][0].set_ylabel(r"$R_{\rm eff}$ (%s, %s band, pc)" % (what, a.band))
ax[0][0].legend(frameon=False, fontsize=8)
fig.tight_layout()
out = os.path.join(a.work, "plots_sizemass")
os.makedirs(out, exist_ok=True)
f = os.path.join(out, f"size_mass_{a.band}_{a.col}.png")
fig.savefig(f, dpi=150)
print("wrote", f, "| x =", "bound stellar mass" if stellar else "M_cl label")
