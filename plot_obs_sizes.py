#!/usr/bin/env python
"""Model cluster sizes against observed young clusters (LEGUS, Milky Way).

    python plot_obs_sizes.py [--work W] [--band R] [--col r_eff_efffit_pc] [--age 5]
                             [--mass-window 3] [--fstar 0.46]

Observations (data/obs/, provenance in each file's header):
  LEGUS   Brown & Gnedin 2021: EFF-fit half-light radii, as Doga's R_eff (light-weighted).
  Kuhn+19 Milky Way clusters: r_hm = median projected distance of members (star counts).
Models: Doga's per-run table W/master_params_spisea_cassum26.csv (light R_eff; for EFF-fit
columns only reliable fits, as her averaging does) and, when present, the star-count
radius rhn_field from half_mass.py (W/half_mass.csv or its shards) -- the like-for-like
partner of Kuhn's r_hm. Model stellar mass: median m_total from half_mass.py, else
--fstar x M_cl (0.46 = stars formed by 10 Myr in the local M3000 run).

Writes W/plots_obs/:
  size_age_M<mcl>.png    R vs age, one column per Sigma_cloud: model medians by eps_ff
                         (solid = light, dashed = star counts) with 16-84 per cent
                         bootstrap bands; LEGUS clusters within x/÷ --mass-window of the
                         model's stellar mass, age-binned median and 16-84 per cent;
                         Kuhn+19 systems in the same mass window.
  mass_radius_t<age>.png models at --age (marker = median over eps_ff, bar = range of
                         the eps_ff medians) on LEGUS 1-10 Myr clusters, the Brown &
                         Gnedin 1-10 Myr fit (+- scatter) and Kuhn+19.
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from doga_run import no_standard  # noqa: E402

COL = ["#08306b", "#2878b5", "#2ca02c", "#f28e2b", "#d62728"]
EPS_ORDER = ["sfe_ff001", "sfe_ff003", "sfe_ff010", "sfe_ff030", "sfe_ff100"]


def ecol(e):
    """Colour follows the eps_ff value, not its position among the runs present."""
    return COL[EPS_ORDER.index(e) % len(COL)] if e in EPS_ORDER else "0.4"
OBS = "#7a0177"
AGE_BINS = [(0, 1.5), (1.5, 3.5), (3.5, 6.5), (6.5, 10.5), (10.5, 20.5)]
BG21_YOUNG = dict(r4=2.365, beta=0.180, scatter=0.319)        # Brown & Gnedin 2021, 1-10 Myr fit


def load_obs(data=os.path.join(HERE, "data", "obs")):
    bg = pd.read_csv(os.path.join(data, "brown_gnedin21_reliable.csv"), comment="#")
    bg["age_myr"] = bg.age_yr / 1e6
    ku = pd.read_csv(os.path.join(data, "kuhn19_fig16_digitized.csv"), comment="#")
    return bg, ku


def load_half_mass(work):
    p = os.path.join(work, "half_mass.csv")
    f = [p] if os.path.exists(p) else sorted(glob.glob(p + ".shard*"))
    if not f:
        return None
    h = pd.concat([pd.read_csv(x, dtype={"run": str}) for x in f])
    h["age_myr"] = h.age_myr.round(3)
    return h


def age_binned(df, col):
    """Median and 16/84 percentiles of df[col] in AGE_BINS; x = median age in the bin."""
    out = []
    for lo, hi in AGE_BINS:
        q = df[(df.age_myr > lo) & (df.age_myr <= hi)][col]
        if len(q) >= 5:
            out.append((df[(df.age_myr > lo) & (df.age_myr <= hi)].age_myr.median(), *q.quantile([0.16, 0.5, 0.84])))
    return np.array(out).reshape(-1, 4)


USED = set()          # which stellar-mass source each model point used, for the figure note


def stellar_mass(h, mcl, sigma, fstar):
    if h is not None and "m_total" in h:
        q = h[(h.mcl == mcl) & (h.sigma == sigma) & (h.age_myr.between(9.5, 10.5))].m_total
        if len(q):
            USED.add("half_mass.py m_total")
            return float(q.median())
    USED.add(r"$%g\,M_{\rm cl}$" % fstar)
    return fstar * mcl


def curve(df, col, keys=("eps_ff", "age_myr")):
    """Median over runs per (eps_ff, age) with a 16-84 per cent bootstrap band of the median."""
    from boot import boot_stat
    g = df.groupby(list(keys))[col].median().rename("med").reset_index()
    b = boot_stat(df.assign(reliable=True), col + "_median", list(keys))
    return g.merge(b, on=list(keys), how="left")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--work", default="/scratch/nyd2jp/clusterlight/repro/", type=no_standard)
    ap.add_argument("--band", default="R")
    ap.add_argument("--col", default="r_eff_efffit_pc")
    ap.add_argument("--age", type=float, default=5.0)
    ap.add_argument("--mass-window", type=float, default=3.0)
    ap.add_argument("--fstar", type=float, default=0.46)
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

    bg, ku = load_obs()
    m = pd.read_csv(os.path.join(a.work, "master_params_spisea_cassum26.csv"), dtype={"run": str})
    m = m[m.band == a.band].copy()
    m["age_myr"] = m.age_myr.round(3)
    if "efffit" in a.col or a.col in ("gamma", "a_pc", "r_core_pc"):
        m = m[m.reliable.astype(bool)]
    h = load_half_mass(a.work)
    out = os.path.join(a.work, "plots_obs")
    os.makedirs(out, exist_ok=True)
    logy = dict(locator=FixedLocator([0.1, 0.2, 0.5, 1, 2, 5, 10]), fmt=FuncFormatter(lambda v, _: f"{v:g}"))

    def style(ax):
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(logy["locator"])
        ax.yaxis.set_major_formatter(logy["fmt"])
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.tick_params(which="both", top=True, right=True, direction="in")

    what = "EFF fit" if "efffit" in a.col else "half-light"
    for mcl in sorted(m.mcl.unique()):
        mm = m[m.mcl == mcl]
        sig = sorted(mm.sigma.unique())
        fig, axs = plt.subplots(1, len(sig), figsize=(6.6 * len(sig), 5.2), squeeze=False, sharey=True)
        for ax, s in zip(axs[0], sig):
            ms = stellar_mass(h, mcl, s, a.fstar)
            c = curve(mm[mm.sigma == s], a.col)
            for i, e in enumerate(sorted(c.eps_ff.unique())):
                q = c[c.eps_ff == e].sort_values("age_myr")
                ax.fill_between(q.age_myr, q.lo, q.hi, color=ecol(e), alpha=0.15, lw=0)
                ax.plot(q.age_myr, q.med, "-", lw=2, color=ecol(e),
                        label=r"$\varepsilon_{\rm ff}$ = %.2f" % (int(e[6:]) / 100))
                if h is not None and "rhn_field" in h:
                    hq = h[(h.mcl == mcl) & (h.sigma == s) & (h.eps_ff == e)].groupby("age_myr").rhn_field.median()
                    ax.plot(hq.index, hq, "--", lw=1.6, color=ecol(e))
            w = bg[(bg.mass_msun >= ms / a.mass_window) & (bg.mass_msun <= ms * a.mass_window)]
            b = age_binned(w, "r_eff_pc")
            if len(b):
                ax.errorbar(b[:, 0], b[:, 2], yerr=[b[:, 2] - b[:, 1], b[:, 3] - b[:, 2]], fmt="D", ms=8, color=OBS,
                            mec="w", capsize=3, zorder=6, label=f"LEGUS (N = {len(w[w.age_myr <= 20.5])})")
            k = ku[(ku.Mcl >= ms / a.mass_window) & (ku.Mcl <= ms * a.mass_window)]
            if len(k):
                ax.scatter(k.age_myr, k.r_hm_pc, s=50, marker="s", c="0.15", edgecolor="w", zorder=5,
                           label=f"Kuhn+19 (N = {len(k)})")
            ax.set_title(r"$M_{\rm cl}$ = %d $M_\odot$, $\Sigma_{\rm cloud}$ = %s g cm$^{-2}$; obs. within "
                         r"$M_* \times\!/\!\div$ %g" % (mcl, s[5:].replace("p", "."), a.mass_window), fontsize=11)
            ax.set_xlim(0, 20.5)
            ax.set_xlabel("Age (Myr)")
            style(ax)
        axs[0][0].set_ylabel(r"radius [pc]: solid $R_{\rm eff}$ (%s, %s), dashed star counts" % (what, a.band))
        axs[0][-1].legend(frameon=False, fontsize=9, ncol=2, loc="lower right")
        fig.tight_layout()
        p = os.path.join(out, f"size_age_M{mcl}.png")
        fig.savefig(p, dpi=170)
        plt.close(fig)
        print("wrote", p)

    # mass-radius plane at one age
    young = bg[(bg.age_myr >= 1) & (bg.age_myr <= 10)]
    fig, ax = plt.subplots(figsize=(6.8, 5.2))
    ax.scatter(young.mass_msun, young.r_eff_pc, s=5, color="#c994c7", alpha=0.5, lw=0, rasterized=True,
               label=f"LEGUS, 1–10 Myr (N = {len(young)})")
    M = np.logspace(1.8, 5.2, 50)
    R = BG21_YOUNG["r4"] * (M / 1e4) ** BG21_YOUNG["beta"]
    ax.fill_between(M, R / 10 ** BG21_YOUNG["scatter"], R * 10 ** BG21_YOUNG["scatter"], color=OBS, alpha=0.12, lw=0)
    ax.plot(M, R, color=OBS, lw=2.2, label=r"Brown & Gnedin 21, 1–10 Myr fit ($\pm$ scatter)")
    ax.scatter(ku.Mcl, ku.r_hm_pc, s=50, marker="s", c="0.15", edgecolor="w", zorder=5, label="Kuhn+19 (Milky Way)")
    at = m[np.isclose(m.age_myr, a.age)]
    USED.clear()
    for j, (s, mk, fc) in enumerate([("sigma0p1", "o", "#2878b5"), ("sigma1p0", "^", "#d62728")]):
        xs, ys, lo, hi = [], [], [], []
        for mcl in sorted(at.mcl.unique()):
            e = at[(at.mcl == mcl) & (at.sigma == s)].groupby("eps_ff")[a.col].median()
            if len(e):
                xs.append(stellar_mass(h, mcl, s, a.fstar) * (0.93 if j == 0 else 1.08))
                ys.append(e.median()); lo.append(e.min()); hi.append(e.max())
        if xs:
            ys, lo, hi = map(np.array, (ys, lo, hi))
            ax.errorbar(xs, ys, yerr=[ys - lo, hi - ys], fmt=mk + "-", ms=10, color=fc, mec="w", lw=2, capsize=4,
                        zorder=7, label=r"models, %g Myr, $\Sigma_{\rm cloud}$ = %s" % (a.age, s[5:].replace("p", ".")))
    ax.set_xscale("log")
    ax.set_xlim(60, 1.5e5)
    ax.set_ylim(0.05, 40)
    style(ax)
    ax.set_xlabel(r"stellar mass [$M_\odot$]")
    ax.set_ylabel(r"$R_{\rm eff}$ or $r_{\rm hm}$ [pc]")
    ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    src = " or ".join(sorted(USED))
    ax.text(0.98, 0.03, f"model $M_*$: {src}; bar = range over " + r"$\varepsilon_{\rm ff}$", transform=ax.transAxes,
            ha="right", fontsize=9, color="0.35")
    fig.tight_layout()
    p = os.path.join(out, f"mass_radius_t{a.age:g}.png")
    fig.savefig(p, dpi=170)
    print("wrote", p)


if __name__ == "__main__":
    main()
