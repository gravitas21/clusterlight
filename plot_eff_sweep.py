#!/usr/bin/env python
"""R_eff (EFF fit) vs age by eps_ff, one panel per sigma: the figure on the
AAS slide 11 (Tamel+ in prep.), which is not made by any script in Doga's repo.

    python plot_eff_sweep.py --mcl 3000 [--band R] [--col r_eff_efffit_pc_median]
        [--avg /scratch/nyd2jp/clusterlight/repro/master_params_spisea_cassum26_avg.csv]
        [--out DIR]
Reads the averaged table from Doga's dt_average step (median over runs,
reliable fits only for the EFF columns). Shaded: 16-84 per cent bootstrap range of
that median over runs, from the per-run table next to it (--master; --boot 0 = off).
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import sys  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from boot import boot_stat  # noqa: E402

W = "/scratch/nyd2jp/clusterlight/repro/"
ap = argparse.ArgumentParser()
ap.add_argument("--mcl", type=int, default=3000)
ap.add_argument("--band", default="R")
ap.add_argument("--col", default="r_eff_efffit_pc_median")
ap.add_argument("--avg", default=W + "master_params_spisea_cassum26_avg.csv")
ap.add_argument("--out", default=W + "plots_sweep/")
ap.add_argument("--master", default=None, help="per-run table (default: next to --avg)")
ap.add_argument("--boot", type=int, default=1000, help="bootstrap resamples; 0 = no bands")
a = ap.parse_args()
d = pd.read_csv(a.avg)
d = d[(d.mcl == a.mcl) & (d.band == a.band)]
if d.empty:
    raise SystemExit(f"no rows for M{a.mcl} band {a.band}")
KEYS = ["sigma", "eps_ff", "age_myr"]
band = None
mpath = a.master or a.avg.replace("_avg.csv", ".csv")
if a.boot and os.path.exists(mpath):
    m = pd.read_csv(mpath, dtype={"run": str})
    m = m[(m.mcl == a.mcl) & (m.band == a.band)]
    band = boot_stat(m, a.col, KEYS, nboot=a.boot).set_index(KEYS)
    print(f"bootstrap bands from {mpath}")
COL = ["#08306b", "#2b7bba", "#3aa04a", "#f28e2b", "#d62728", "#7f3fbf"]
sig = [s for s in ["sigma0p1", "sigma1p0"] if s in set(d.sigma)]
fig, axes = plt.subplots(1, len(sig), figsize=(6.2 * len(sig), 5), squeeze=False,
                         sharey=True)
for ax, s in zip(axes[0], sig):
    ds = d[d.sigma == s]
    for i, e in enumerate(sorted(ds.eps_ff.unique())):
        q = ds[ds.eps_ff == e].sort_values("age_myr")
        nrel = q["n_reliable"].min() if "n_reliable" in q else ""
        if band is not None:
            bb = band.reindex(pd.MultiIndex.from_arrays([[s] * len(q), [e] * len(q), q.age_myr]))
            ax.fill_between(q.age_myr, bb.lo.to_numpy(), bb.hi.to_numpy(), color=COL[i % len(COL)],
                            alpha=0.15, lw=0)
        ax.plot(q.age_myr, q[a.col], "-o", ms=4, color=COL[i % len(COL)],
                label=r"$\varepsilon_{ff}$ = %.2f" % (int(e.split("ff")[1]) / 100)
                + (f"  (n$\\geq${nrel})" if "efffit" in a.col else ""))
    ax.set_title(r"$M_{\rm cl}$=%d, $\Sigma_{\rm cloud}$=%s g cm$^{-2}$"
                 % (a.mcl, s.replace("sigma", "").replace("p", ".")))
    ax.set_xlabel("Age (Myr)")
    ax.set_xlim(0, 20)
    ax.legend(frameon=False, fontsize=9)
    for k in ("top", "right"):
        ax.spines[k].set_visible(False)
axes[0][0].set_ylabel(r"$R_{eff}$ (%s, pc)"
                      % ("EFF-fit" if "efffit" in a.col else "empirical"))
fig.suptitle(f"SPISEA R_eff vs age, M{a.mcl}, by eps_ff [{a.band}-band] "
             "(reproduction, Doga Tamel's pipeline)", fontsize=11)
fig.tight_layout()
os.makedirs(a.out, exist_ok=True)
f = os.path.join(a.out, f"reff_sweep_M{a.mcl}_{a.band}_{a.col}.png")
fig.savefig(f, dpi=150)
print("wrote", f)
