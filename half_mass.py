#!/usr/bin/env python
"""Half-mass radius next to Doga's R_eff: how far light-based sizes misread mass.

    python half_mass.py table [--data D] [--work W] [--mcl 3000] [--eps sfe_ff003 ...]
                              [--ages 1:20:1] [--shard-index I --n-shards N] [--all-stars]
    python half_mass.py plot  [--work W] [--band R] [--col r_eff_pc_median]

table  reads the snapshots (same stars as Doga's image step: snowballing-bound,
       mass > 0, centred with nbody6tools' to_center) and writes the projected
       half-mass radius in the xy (Doga's), yz and zx planes and the 3D one:
       W/half_mass.csv.shard<I>. Remnants count: they carry mass, if not light.
       Needs no images, so it works on the reproduction as it is.
       Star-count radii as observers measure them (Kuhn et al. 2019: median projected
       distance of members from the centre), stars >= --hn-mmin Msun, mean of the
       xy/yz/zx projections: rhn_sel (the selected stars, about the cluster centre) and
       rhn_field (all stars, bound or not, inside a --hn-field pc aperture about the
       iterated projected median centre, like a survey field).
plot   joins the shards with Doga's per-run table (W/master_params_spisea_cassum26.csv)
       on (mcl, sigma, eps_ff, run, age) and plots R_eff / R_hm(xy) vs age by eps_ff,
       median over runs with a 16-84 per cent bootstrap band, one figure per mass,
       one column per Sigma_cloud; and R_hm itself. Writes W/plots_halfmass/.
Note the centres differ: R_hm is about nbody6tools' cluster centre, R_eff about
Doga's luminosity-clipped light centre.
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from doga_run import SETS, find_runs, no_standard, parse_ages  # noqa: E402

COL = ["#08306b", "#2878b5", "#2ca02c", "#f28e2b", "#d62728"]


def half_radius(r, m):
    o = np.argsort(r)
    c = np.cumsum(m[o])
    return float(np.interp(0.5 * c[-1], c, r[o]))


def radii(x, y, z, m):
    return dict(rhm_xy=half_radius(np.hypot(x, y), m), rhm_yz=half_radius(np.hypot(y, z), m),
                rhm_zx=half_radius(np.hypot(z, x), m),
                rhm_3d=half_radius(np.sqrt(x * x + y * y + z * z), m))


def number_radius(p, field=np.inf, r_centre=3.0, n_iter=10):
    """Median distance of 2D points p (N x 2) from the iterated median centre of the
    points within r_centre pc, counting only points within `field` pc of that centre."""
    c = np.median(p, axis=0)
    for _ in range(n_iter):
        r = np.hypot(*(p - c).T)
        if (r < r_centre).sum() <= 10:
            break
        c = np.median(p[r < r_centre], axis=0)
    r = np.hypot(*(p - c).T)
    r = r[r < field]
    return float(np.median(r)) if len(r) else np.nan


def number_radii(x, y, z, sel, field):
    """rhn_sel: selected stars about (0, 0) (already centred); rhn_field: all given stars,
    median centre, inside the field. Both averaged over the three projections."""
    out = {}
    pl = ((x, y), (y, z), (z, x))
    out["rhn_sel"] = float(np.mean([np.median(np.hypot(u[sel], v[sel])) for u, v in pl]))
    out["rhn_field"] = float(np.mean([number_radius(np.c_[u, v], field) for u, v in pl]))
    return out


def table(a):
    from nbody6tools import Reader
    jobs = []
    for mcl in a.mcl:
        root = os.path.join(a.data, SETS[mcl])
        eps = a.eps or sorted({p for d, s, _ in os.walk(root) for p in s if p.startswith("sfe_ff")
                               and p[6:].isdigit()})
        for e in eps:
            for sigma, runs in find_runs(a.data, mcl, e).items():
                for run, folder in sorted(runs.items()):
                    jobs.append((mcl, sigma, e, run, folder))
    jobs = jobs[a.shard_index::a.n_shards]
    ages = parse_ages(a.ages)
    rows = []
    print(f"half_mass table: {len(jobs)} runs x {len(ages)} ages (shard {a.shard_index}/{a.n_shards})",
          flush=True)
    for mcl, sigma, e, run, folder in jobs:
        try:
            tmax = max(Reader.get_times(folder, nbody=False))
        except Exception as ex:
            print(f"  skip {folder}: {ex}")
            continue
        for age in ages:
            if age > tmax + 0.5:
                break
            sn = Reader.read_snapshot(folder, time=age)
            sn.to_physical()
            st = sn.stars
            st.to_center()
            n_tot = len(st.x)
            sel = np.ones(n_tot, bool) if a.all_stars else np.asarray(st.bound_indexes(), bool)
            m = np.asarray(st.mass, float)
            sel &= (m > 0) & np.isfinite(m)
            if sel.sum() < 10:
                continue
            xa, ya, za = (np.asarray(v, float) for v in (st.x, st.y, st.z))
            x, y, z = xa[sel], ya[sel], za[sel]
            lit = np.isfinite(m) & (m >= a.hn_mmin)
            hn = number_radii(xa[lit], ya[lit], za[lit], sel[lit], a.hn_field) if (sel & lit).sum() >= 10 \
                else dict(rhn_sel=np.nan, rhn_field=np.nan)
            rows.append(dict(mcl=mcl, sigma=sigma, eps_ff=e, run=run, age_myr=float(age),
                             n_sel=int(sel.sum()), n_total=n_tot, m_sel=float(m[sel].sum()),
                             m_total=float(m[np.isfinite(m) & (m > 0)].sum()),
                             **radii(x, y, z, m[sel]), **hn))
    out = os.path.join(a.work, f"half_mass.csv.shard{a.shard_index}")
    pd.DataFrame(rows).to_csv(out, index=False)
    print("wrote", out, len(rows), "rows")


def plot(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from boot import boot_stat
    f = sorted(glob.glob(os.path.join(a.work, "half_mass.csv.shard*")))
    if not f:
        raise SystemExit(f"no half_mass.csv.shard* in {a.work}; run the table step first")
    h = pd.concat([pd.read_csv(x, dtype={"run": str}) for x in f])
    h.to_csv(os.path.join(a.work, "half_mass.csv"), index=False)
    m = pd.read_csv(os.path.join(a.work, "master_params_spisea_cassum26.csv"), dtype={"run": str})
    m = m[m.band == a.band]
    base = a.col.rsplit("_", 1)[0] if a.col.endswith(("_median", "_mean")) else a.col
    for d in (h, m):
        d["age_myr"] = d.age_myr.round(3)
        d["run"] = d.run.astype(str).str.zfill(2)
    j = m.merge(h, on=["mcl", "sigma", "eps_ff", "run", "age_myr"])
    print(f"{len(j)} matched (run, age) rows of {len(m)} in the {a.band} table")
    if base in ("gamma", "a_pc", "r_core_pc", "r_eff_efffit_pc"):
        j = j[j.reliable.astype(bool)]                 # as Doga's averaging does
    j["ratio"] = j[base] / j.rhm_xy
    out = os.path.join(a.work, "plots_halfmass")
    os.makedirs(out, exist_ok=True)
    keys = ["sigma", "eps_ff", "age_myr"]
    for mcl in sorted(j.mcl.unique()):
        jm = j[j.mcl == mcl]
        sig = sorted(jm.sigma.unique())
        fig, ax = plt.subplots(2, len(sig), figsize=(6.2 * len(sig), 8), sharex=True,
                               sharey="row", squeeze=False)
        for c, s in enumerate(sig):
            js = jm[jm.sigma == s]
            for i, e in enumerate(sorted(js.eps_ff.unique())):
                je = js[js.eps_ff == e]
                for r, (col, src) in enumerate((("ratio", je), ("rhm_xy", je.drop_duplicates(
                        ["run", "age_myr"])))):
                    q = src.groupby("age_myr")[col].median()
                    b = boot_stat(src.assign(reliable=True), col + "_median", keys).set_index("age_myr")
                    b = b.reindex(q.index)
                    ax[r][c].fill_between(q.index, b.lo, b.hi, color=COL[i % len(COL)], alpha=0.15, lw=0)
                    ax[r][c].plot(q.index, q, "-o", ms=3.5, color=COL[i % len(COL)],
                                  label=r"$\varepsilon_{\rm ff}$ = %.2f" % (int(e[6:]) / 100))
            ax[0][c].set_title(r"$M_{\rm cl}$=%d, $\Sigma_{\rm cloud}$=%s g cm$^{-2}$"
                               % (mcl, s.replace("sigma", "").replace("p", ".")))
            ax[0][c].axhline(1, color="0.6", lw=0.8, ls="--")
            ax[1][c].set_xlabel("Age (Myr)")
            for r in range(2):
                for sp in ("top", "right"):
                    ax[r][c].spines[sp].set_visible(False)
        what = "EFF fit" if "efffit" in base else "half-light"
        ax[0][0].set_ylabel(r"$R_{\rm eff}$ (%s, %s) / $R_{\rm hm}$ (projected)" % (what, a.band))
        ax[1][0].set_ylabel(r"$R_{\rm hm}$ (projected, pc)")
        ax[0][-1].legend(frameon=False, fontsize=9)
        fig.tight_layout()
        p = os.path.join(out, f"reff_over_rhm_M{mcl}_{a.band}_{base}.png")
        fig.savefig(p, dpi=150)
        print("wrote", p)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", choices=("table", "plot"))
    ap.add_argument("--data", default="/scratch/nyd2jp/multiples/", type=no_standard)
    ap.add_argument("--work", default="/scratch/nyd2jp/clusterlight/repro/", type=no_standard)
    ap.add_argument("--mcl", nargs="*", type=int, default=list(SETS))
    ap.add_argument("--eps", nargs="*")
    ap.add_argument("--ages", default="1:20:1")
    ap.add_argument("--all-stars", action="store_true", help="table: all stars, not only bound")
    ap.add_argument("--hn-mmin", type=float, default=0.1, help="table: star-count radii use stars >= this mass")
    ap.add_argument("--hn-field", type=float, default=5.0, help="table: rhn_field aperture radius (pc)")
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--band", default="R")
    ap.add_argument("--col", default="r_eff_pc_median")
    a = ap.parse_args()
    os.makedirs(a.work, exist_ok=True)
    table(a) if a.what == "table" else plot(a)


if __name__ == "__main__":
    main()
