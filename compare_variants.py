#!/usr/bin/env python
"""Overlay R_eff vs age from several pipeline variants (work folders), one panel
per eps_ff: e.g. the reproduction vs dark remnants, or the xy/yz/zx projections.

    python compare_variants.py --mcl 3000 --sigma sigma0p1 \
        --variants "Doga (xy)=/scratch/nyd2jp/clusterlight/repro" \
                   "dark remnants (xy)=/scratch/nyd2jp/clusterlight/ext_xy" \
                   "yz=/scratch/nyd2jp/clusterlight/proj_yz" "zx=/scratch/nyd2jp/clusterlight/proj_zx" \
        [--band R] [--col r_eff_efffit_pc_median] [--out FILE.png]
Also prints, per eps_ff, the median over ages of the spread between variants,
(max - min) / mean; for the three projections that is the orientation scatter.
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

STY = ["-o", "--s", ":^", "-.D", "-v"]
ap = argparse.ArgumentParser()
ap.add_argument("--variants", nargs="+", required=True, help='"label=WORK" pairs')
ap.add_argument("--mcl", type=int, default=3000)
ap.add_argument("--sigma", default="sigma0p1")
ap.add_argument("--band", default="R")
ap.add_argument("--col", default="r_eff_efffit_pc_median")
ap.add_argument("--out", default=None)
a = ap.parse_args()

tabs = {}
for v in a.variants:
    lab, w = v.split("=", 1)
    if os.path.realpath(w).startswith("/standard"):
        raise SystemExit("refusing /standard (Rivanna rule)")
    d = pd.read_csv(os.path.join(w, "master_params_spisea_cassum26_avg.csv"))
    tabs[lab] = d[(d.mcl == a.mcl) & (d.sigma == a.sigma) & (d.band == a.band)]
eps = sorted(set().union(*(set(t.eps_ff) for t in tabs.values())))
if not eps:
    raise SystemExit(f"no rows for M{a.mcl} {a.sigma} band {a.band}")
fig, axes = plt.subplots(1, len(eps), figsize=(3.6 * len(eps), 3.8), sharey=True, squeeze=False)
for ax, e in zip(axes[0], eps):
    series = {}
    for k, (lab, t) in enumerate(tabs.items()):
        q = t[t.eps_ff == e].set_index("age_myr")[a.col].sort_index()
        if len(q):
            series[lab] = q
            ax.plot(q.index, q.values, STY[k % len(STY)], ms=3.5, lw=1.3, label=lab)
    if len(series) > 1:
        m = pd.DataFrame(series).dropna()
        spread = ((m.max(axis=1) - m.min(axis=1)) / m.mean(axis=1)).median()
        print(f"M{a.mcl} {a.sigma} {e}: median spread between variants {100 * spread:.0f}%")
    ax.set_title(r"$\varepsilon_{\rm ff}$ = %.2f" % (int(e.split("ff")[1]) / 100))
    ax.set_xlabel("Age (Myr)")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
axes[0][0].set_ylabel(r"$R_{\rm eff}$ (%s, pc), %s band"
                      % ("EFF fit" if "efffit" in a.col else "half-light", a.band))
axes[0][0].legend(frameon=False, fontsize=8)
fig.suptitle(r"$M_{\rm cl}$=%d, $\Sigma_{\rm cloud}$=%s g cm$^{-2}$: pipeline variants"
             % (a.mcl, a.sigma.replace("sigma", "").replace("p", ".")))
fig.tight_layout()
out = a.out or f"compare_M{a.mcl}_{a.sigma}_{a.band}.png"
fig.savefig(out, dpi=150)
print("wrote", out)
