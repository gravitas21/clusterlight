#!/usr/bin/env python
"""Colour gradients from the R (F814W), B (F435W) and UV (F275W) images of
Doga Tamel's pipeline: mass segregation as it shows up in light.

    python plot_color_gradients.py ratio   [--work W] [--mcl 3000] [--col r_eff_pc_median]
    python plot_color_gradients.py profile [--work W] [--mcl 3000] [--sigma sigma0p1]
                                           [--eps sfe_ff003 ...] [--ages 2 5 10 20]

ratio   R_eff(UV)/R_eff(R) and R_eff(B)/R_eff(R) vs age by eps_ff, one column per
        Sigma_cloud, from Doga's averaged table (median over runs). Below 1 means the
        bluer light is more concentrated than the red light. Shaded: 16-84 per cent
        bootstrap range over runs (runs paired across bands; --boot 0 = off).
profile Radial colour Delta(UV - R) and Delta(B - R) in log-spaced annuli around
        Doga's luminosity-clipped centre, relative to the innermost annulus
        (zero points cancel), median over runs, one panel per age.
Reads only outputs in W (never Doga's repository); writes W/plots_color/.
"""
import argparse
import glob
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sys  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from boot import boot_ratio  # noqa: E402

COL = ["#08306b", "#2878b5", "#2ca02c", "#f28e2b", "#d62728"]
LBL = re.compile(r"M(\d+)_(sigma\dp\d)_(sfe_ff\d+)_run(\w+)_t(\d+(?:\.\d+)?)Myr")


def sig_label(s):
    return s.replace("sigma", "").replace("p", ".")


def eps_label(e):
    return r"$\varepsilon_{\rm ff}$ = %.2f" % (int(e.split("ff")[1]) / 100)


def ratio(a):
    d = pd.read_csv(os.path.join(a.work, "master_params_spisea_cassum26_avg.csv"))
    d = d[d.mcl == a.mcl]
    if d.empty:
        raise SystemExit(f"no rows for M{a.mcl}")
    sigmas = sorted(d.sigma.unique())
    bands = {}
    mpath = os.path.join(a.work, "master_params_spisea_cassum26.csv")
    if a.boot and os.path.exists(mpath):
        m = pd.read_csv(mpath, dtype={"run": str})
        m = m[m.mcl == a.mcl]
        for b in ("UV", "B"):
            bands[b] = boot_ratio(m, a.col, ["sigma", "eps_ff", "age_myr"], b, nboot=a.boot) \
                .set_index(["sigma", "eps_ff", "age_myr"])
    fig, ax = plt.subplots(2, len(sigmas), figsize=(6.2 * len(sigmas), 7.5),
                           sharex=True, sharey="row", squeeze=False)
    for j, s in enumerate(sigmas):
        ds = d[d.sigma == s]
        for i, e in enumerate(sorted(ds.eps_ff.unique())):
            de = ds[ds.eps_ff == e].pivot_table(index="age_myr", columns="band", values=a.col)
            for k, b in enumerate(("UV", "B")):
                if b in de and "R" in de:
                    if b in bands:
                        bb = bands[b].reindex(pd.MultiIndex.from_arrays(
                            [[s] * len(de), [e] * len(de), de.index]))
                        ax[k][j].fill_between(de.index, bb.lo.to_numpy(), bb.hi.to_numpy(),
                                              color=COL[i % len(COL)], alpha=0.15, lw=0)
                    ax[k][j].plot(de.index, de[b] / de["R"], "-o", ms=3.5,
                                  color=COL[i % len(COL)], label=eps_label(e))
        ax[0][j].set_title(r"$M_{\rm cl}$=%d, $\Sigma_{\rm cloud}$=%s g cm$^{-2}$"
                           % (a.mcl, sig_label(s)))
        ax[1][j].set_xlabel("Age (Myr)")
        for k in range(2):
            ax[k][j].axhline(1, color="0.6", lw=0.8, ls="--")
            for sp in ("top", "right"):
                ax[k][j].spines[sp].set_visible(False)
    ax[0][0].set_ylabel(r"$R_{\rm eff}$(F275W) / $R_{\rm eff}$(F814W)")
    ax[1][0].set_ylabel(r"$R_{\rm eff}$(F435W) / $R_{\rm eff}$(F814W)")
    ax[0][-1].legend(frameon=False, fontsize=9)
    what = "EFF fit" if "efffit" in a.col else "half-light"
    fig.suptitle(f"Colour dependence of $R_{{\\rm eff}}$ ({what}, median over runs)")
    fig.tight_layout()
    out = os.path.join(a.out, f"reff_ratio_M{a.mcl}_{a.col}.png")
    fig.savefig(out, dpi=150)
    print("wrote", out)


def annulus_flux(img, x_c, y_c, boxsize, pixscale, edges):
    n = img.shape[0]
    c = (np.arange(n) + 0.5) * pixscale - boxsize / 2.0
    xx, yy = np.meshgrid(c, c)
    r = np.hypot(xx - x_c, yy - y_c).ravel()
    f = np.maximum(img.ravel(), 0.0)
    idx = np.digitize(r, edges) - 1
    ok = (idx >= 0) & (idx < len(edges) - 1)
    return np.bincount(idx[ok], weights=f[ok], minlength=len(edges) - 1)


def profile(a):
    from astropy.io import fits
    cen = pd.read_csv(os.path.join(a.work, "centers_lum_spisea_cassum26.csv"), dtype={"run": str})
    cen = cen[cen.band == "R"].set_index("label")
    edges = np.logspace(np.log10(a.rmin), np.log10(a.rmax), a.nbins + 1)
    rmid = np.sqrt(edges[1:] * edges[:-1])
    eps_list = a.eps or sorted({m.group(3) for m in map(LBL.match, cen.index) if m
                                and int(m.group(1)) == a.mcl and m.group(2) == a.sigma})
    fig, ax = plt.subplots(2, len(a.ages), figsize=(3.6 * len(a.ages), 6.5),
                           sharex=True, sharey="row", squeeze=False)
    for i, e in enumerate(eps_list):
        for j, age in enumerate(a.ages):
            pat = os.path.join(a.work, "fits_images_spisea",
                               f"M{a.mcl}_{a.sigma}_{e}_run*_t{age:g}Myr_SPISEA.fits")
            cols = {"UV": [], "B": []}
            for p in sorted(glob.glob(pat)):
                lab = os.path.basename(p).replace("_SPISEA.fits", "")
                if lab not in cen.index:
                    continue
                with fits.open(p) as h:
                    hdr = h["R"].header
                    box, ps = float(hdr["BOXSIZE"]), float(hdr["PIXSCALE"])
                    fl = {b: annulus_flux(h[b].data.astype(float), cen.at[lab, "x_c_pc"],
                                          cen.at[lab, "y_c_pc"], box, ps, edges)
                          for b in ("R", "B", "UV")}
                for b in cols:
                    with np.errstate(divide="ignore", invalid="ignore"):
                        q = fl[b] / fl["R"]
                        cols[b].append(-2.5 * np.log10(q / q[0]))
            for k, b in enumerate(("UV", "B")):
                if cols[b]:
                    arr = np.array(cols[b])
                    arr[~np.isfinite(arr)] = np.nan
                    med = np.nanmedian(arr, axis=0)
                    good = np.sum(np.isfinite(arr), axis=0) >= max(2, len(arr) // 2)
                    ax[k][j].plot(rmid[good], med[good], "-o", ms=3, color=COL[i % len(COL)],
                                  label=eps_label(e) + f" (n={len(arr)})" if j == 0 else None)
            ax[0][j].set_title(f"{age} Myr")
    for j in range(len(a.ages)):
        ax[1][j].set_xlabel("Projected radius (pc)")
        for k in range(2):
            ax[k][j].set_xscale("log")
            ax[k][j].axhline(0, color="0.6", lw=0.8, ls="--")
            for sp in ("top", "right"):
                ax[k][j].spines[sp].set_visible(False)
    ax[0][0].set_ylabel(r"$\Delta$(F275W $-$ F814W) (mag)")
    ax[1][0].set_ylabel(r"$\Delta$(F435W $-$ F814W) (mag)")
    ax[0][0].legend(frameon=False, fontsize=8)
    fig.suptitle(r"Radial colour relative to the innermost annulus, $M_{\rm cl}$=%d, "
                 r"$\Sigma_{\rm cloud}$=%s g cm$^{-2}$" "\n(median over runs; positive = redder outward)"
                 % (a.mcl, sig_label(a.sigma)))
    fig.tight_layout()
    out = os.path.join(a.out, f"color_profile_M{a.mcl}_{a.sigma}.png")
    fig.savefig(out, dpi=150)
    print("wrote", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("ratio", "profile"))
    ap.add_argument("--work", default="/scratch/nyd2jp/clusterlight/repro/")
    ap.add_argument("--out", default=None, help="default WORK/plots_color/")
    ap.add_argument("--mcl", type=int, default=3000)
    ap.add_argument("--col", default="r_eff_pc_median",
                    help="ratio: r_eff_pc_median (half-light) or r_eff_efffit_pc_median")
    ap.add_argument("--sigma", default="sigma0p1")
    ap.add_argument("--eps", nargs="*")
    ap.add_argument("--ages", nargs="*", type=lambda x: int(float(x)) if float(x) == int(float(x)) else float(x), default=[2, 5, 10, 20])
    ap.add_argument("--rmin", type=float, default=0.03)
    ap.add_argument("--rmax", type=float, default=5.0)
    ap.add_argument("--nbins", type=int, default=14)
    ap.add_argument("--boot", type=int, default=1000, help="ratio: bootstrap resamples, 0 = no bands")
    a = ap.parse_args()
    if os.path.realpath(a.work).startswith("/standard"):
        raise SystemExit("refusing /standard (Rivanna rule); use the /scratch copy")
    a.out = a.out or os.path.join(a.work, "plots_color")
    os.makedirs(a.out, exist_ok=True)
    (ratio if a.what == "ratio" else profile)(a)
