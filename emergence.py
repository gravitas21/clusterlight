#!/usr/bin/env python
"""How long stars stay hidden by the residual gas, per run, for every mass.

    python emergence.py table [--data D] [--work W] [--mcl 3000] [--eps sfe_ff003 ...]
                              [--ages 0.25:10:0.25] [--proj xy] [--scale 1] [--mmin 0.1]
                              [--shard-index I --n-shards N]
    python emergence.py plot  [--work W]

table  reads the snapshots in the simulation (gas) frame, takes every star >= --mmin Msun
       (bound or not: an observer sees them all), and gets the A_V in front of each from
       gas_dust.py (the smooth nbody6SF gas sphere, x --scale). Writes, per run and age,
       the fraction of stars dimmed by < 1 mag in F160W / F814W / F555W (A/A_V = 0.2 /
       0.6 / 1.0), the median A_V, the residual gas mass, the number of stars and their
       median age from gradual.97 (stars without a birth line are present at t = 0):
       W/emergence.csv.shard<I>. Needs no images.
plot   joins the shards (W/emergence.csv) and draws W/plots_emergence/:
       curves_M<mcl>.png  fraction seen vs time by eps_ff (median over runs, 16-84 per
                          cent of runs), one column per Sigma_cloud, F555W solid, F160W
                          dashed;
       summary.png        per (mass, Sigma_cloud, eps_ff): time since formation began
                          until 99 per cent of stars are seen in F555W, and the median
                          stellar age at that moment, against the stellar mass, with the
                          HST/JWST emergence times of Pedrini et al. 2026 (arXiv:2603.09867:
                          tau_TOT ~7-8 Myr for ~1e3 Msun clusters, ~5 Myr for the most
                          massive bin, counted from the onset of ionization) and the
                          PHANGS-JWST cloud-scale limit (< 4 Myr, Ramambason et al. 2026).
The smooth sphere has no cleared cavities: with --scale 1 this is the longest the gas
can hide the stars; the observed clocks also start at different moments (see the note in
the figure), so compare trends with mass first.
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from doga_run import SETS, find_runs, no_standard, parse_ages  # noqa: E402

BANDS = {"f160": 0.20, "f814": 0.60, "f555": 1.00}     # A_band / A_V (Cardelli+89, R_V = 3.1)
COL = ["#08306b", "#2878b5", "#2ca02c", "#f28e2b", "#d62728"]
EPS_ORDER = ["sfe_ff001", "sfe_ff003", "sfe_ff010", "sfe_ff030", "sfe_ff100"]


def ecol(e):
    """Colour follows the eps_ff value, not its position among the runs present."""
    return COL[EPS_ORDER.index(e) % len(COL)] if e in EPS_ORDER else "0.4"


def birth_times(run):
    """{NAME: birth time [Myr]} from gradual.97 (column 3 is TIME[MYR])."""
    tb = {}
    p = os.path.join(run, "gradual.97")
    if not os.path.exists(p):
        return tb
    for line in open(p):
        w = line.split()
        if len(w) < 5 or w[1] == "TIME":
            continue
        if w[0] == "SINGLE":
            tb[int(w[3])] = float(w[2])
        elif w[0] == "BINARY":
            tb[int(w[3])] = tb[int(w[4])] = float(w[2])
    return tb


def seen_fractions(av):
    """Fraction of stars dimmed by < 1 mag in each band, given their A_V."""
    av = np.asarray(av, float)
    return {k: float(np.mean(a * av < 1.0)) if len(av) else np.nan for k, a in BANDS.items()}


def emergence_time(t, f, level=0.99):
    """First time the (running-max) seen fraction reaches `level`; NaN if never."""
    f = np.maximum.accumulate(np.asarray(f, float))
    i = np.nonzero(f >= level)[0]
    if not len(i):
        return np.nan
    i = i[0]
    if i == 0:
        return float(t[0])
    return float(np.interp(level, [f[i - 1], f[i]], [t[i - 1], t[i]]))


def table(a):
    from nbody6tools import Reader
    import gas_dust as gd
    jobs = []
    for mcl in a.mcl:
        root = os.path.join(a.data, SETS[mcl])
        eps = a.eps or sorted({p for d, s, _ in os.walk(root) for p in s if p.startswith("sfe_ff") and p[6:].isdigit()})
        for e in eps:
            for sigma, runs in find_runs(a.data, mcl, e).items():
                for run, folder in sorted(runs.items()):
                    jobs.append((mcl, sigma, e, run, folder))
    jobs = jobs[a.shard_index::a.n_shards]
    ages = parse_ages(a.ages)
    print(f"emergence table: {len(jobs)} runs x {len(ages)} ages (shard {a.shard_index}/{a.n_shards})", flush=True)
    rows = []
    for mcl, sigma, e, run, folder in jobs:
        try:
            tmax = max(Reader.get_times(folder, nbody=False))
            gm = gd.gas_model(folder, Reader)
        except (Exception, SystemExit) as ex:
            print(f"  skip {folder}: {ex}")
            continue
        tb = birth_times(folder)
        for age in ages:
            if age > tmax + 0.5:
                break
            sn = Reader.read_snapshot(folder, time=age)
            sn.to_physical()
            st = sn.stars
            m = np.asarray(st.mass, float)
            sel = np.isfinite(m) & (m >= a.mmin)
            if sel.sum() < 10:
                continue
            pos = [np.asarray(v, float)[sel] for v in (st.x, st.y, st.z)]
            av, mgas = gd.column_av(pos, gm, age, proj=a.proj, scale=a.scale)
            names = np.asarray(st.name, int)[sel]
            born = np.array([tb.get(int(n), 0.0) for n in names])
            rows.append(dict(mcl=mcl, sigma=sigma, eps_ff=e, run=run, age_myr=float(age), n_stars=int(sel.sum()),
                             m_stars=float(m[sel].sum()), m_gas=float(mgas), av_median=float(np.median(av)),
                             star_age_median=float(np.median(age - born)), **seen_fractions(av)))
    out = os.path.join(a.work, f"emergence.csv.shard{a.shard_index}")
    pd.DataFrame(rows).to_csv(out, index=False)
    print("wrote", out, len(rows), "rows")


def summarise(d):
    """Per run: t99 in F555W (since formation began), median stellar age then, final stellar mass.
    Runs not 99% seen by the last time analysed get t99 = inf (hidden = True), so medians count them
    as late rather than dropping them; t_end, star_age_end and f555_end record where they stopped."""
    out = []
    for key, g in d.sort_values("age_myr").groupby(["mcl", "sigma", "eps_ff", "run"]):
        t99 = emergence_time(g.age_myr.to_numpy(), g.f555.to_numpy())
        hidden = not np.isfinite(t99)          # not 99% seen by the last time analysed: t99 > t_end
        sa = np.inf if hidden else float(np.interp(t99, g.age_myr, g.star_age_median))
        out.append(dict(zip(["mcl", "sigma", "eps_ff", "run"], key), t99_f555=np.inf if hidden else t99,
                        star_age_at_t99=sa, hidden=hidden, t_end=float(g.age_myr.max()),
                        star_age_end=float(g.star_age_median.iloc[-1]), f555_end=float(g.f555.iloc[-1]),
                        t50_f555=emergence_time(g.age_myr.to_numpy(), g.f555.to_numpy(), 0.5),
                        m_stars=float(g.m_stars.max())))
    return pd.DataFrame(out)


def plot(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    f = sorted(glob.glob(os.path.join(a.work, "emergence.csv.shard*")))
    if not f:
        raise SystemExit(f"no emergence.csv.shard* in {a.work}; run the table step first")
    d = pd.concat([pd.read_csv(x, dtype={"run": str}) for x in f])
    d["age_myr"] = d.age_myr.round(3)
    d.to_csv(os.path.join(a.work, "emergence.csv"), index=False)
    out = os.path.join(a.work, "plots_emergence")
    os.makedirs(out, exist_ok=True)
    for mcl in sorted(d.mcl.unique()):
        dm = d[d.mcl == mcl]
        sig = sorted(dm.sigma.unique())
        fig, axs = plt.subplots(1, len(sig), figsize=(6.2 * len(sig), 4.8), squeeze=False, sharey=True)
        for ax, s in zip(axs[0], sig):
            for i, e in enumerate(sorted(dm[dm.sigma == s].eps_ff.unique())):
                g = dm[(dm.sigma == s) & (dm.eps_ff == e)].groupby("age_myr")
                for band, ls in (("f555", "-"), ("f160", "--")):
                    med = g[band].median()
                    if band == "f555":
                        ax.fill_between(med.index, g[band].quantile(0.16), g[band].quantile(0.84),
                                        color=ecol(e), alpha=0.12, lw=0)
                    ax.plot(med.index, med, ls, color=ecol(e), lw=2 if band == "f555" else 1.3,
                            label=(r"$\varepsilon_{\rm ff}$ = %.2f" % (int(e[6:]) / 100)) if band == "f555" else None)
            ax.set_title(r"$M_{\rm cl}$ = %d $M_\odot$, $\Sigma_{\rm cloud}$ = %s g cm$^{-2}$" % (mcl, s[5:].replace("p", ".")),
                         fontsize=11)
            ax.set_xlabel("time since formation began (Myr)")
            ax.tick_params(direction="in", top=True, right=True)
        axs[0][0].set_ylabel("fraction of stars dimmed < 1 mag\n(solid F555W, dashed F160W)")
        axs[0][0].legend(frameon=False, fontsize=9, loc="lower right")
        fig.tight_layout()
        p = os.path.join(out, f"curves_M{mcl}.png")
        fig.savefig(p, dpi=160)
        plt.close(fig)
        print("wrote", p)
    s = summarise(d)
    s.to_csv(os.path.join(a.work, "emergence_summary.csv"), index=False)
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.8), sharey=True)
    for ax, (col, lab, lim) in zip(axs, (("t99_f555", "time since formation began", "t_end"),
                                         ("star_age_at_t99", "median stellar age at emergence", "star_age_end"))):
        ax.fill_between([700, 2500], 7, 8, color="#7a0177", alpha=0.25, lw=0, label=r"Pedrini+26, $\sim10^3\,M_\odot$: 7–8 Myr")
        ax.fill_between([6000, 25000], 4.6, 5.2, color="#7a0177", alpha=0.45, lw=0, label=r"Pedrini+26, most massive: ~5 Myr")
        ax.axhspan(0, 4, color="0.85", alpha=0.5, lw=0, label="PHANGS-JWST cloud scale: < 4 Myr")
        for j, sg in enumerate(sorted(s.sigma.unique())):
            for i, e in enumerate(sorted(s.eps_ff.unique())):
                q = s[(s.sigma == sg) & (s.eps_ff == e)].groupby("mcl").agg(
                    m=("m_stars", "median"), y=(col, "median"), lo=(col, lambda v: v.quantile(0.16)),
                    hi=(col, lambda v: v.quantile(0.84)), floor=(lim, "median"))
                if not len(q):
                    continue
                q["m"] = q.m * (1 + 0.06 * (EPS_ORDER.index(e) - 2 if e in EPS_ORDER else 0))
                up = ~np.isfinite(q.y)                        # most runs still hidden: lower limit
                q["y"] = np.where(up, q.floor, q.y)
                q["lo"] = np.where(up, q.floor, q.lo)
                q["hi"] = np.where(np.isfinite(q.hi), q.hi, q.y)   # upper error unknown past t_end
                kw = dict(color=ecol(e), ms=6, mfc=ecol(e) if j == 0 else "w")
                ax.plot(q.m, q.y, "-" if j == 0 else "--", color=ecol(e), lw=1.3)
                ok = q[~up]
                ax.errorbar(ok.m, ok.y, yerr=[ok.y - ok.lo, ok.hi - ok.y], fmt="o" if j == 0 else "^",
                            capsize=2, lw=1.3, **kw,
                            label=(r"$\varepsilon_{\rm ff}$ = %.2f" % (int(e[6:]) / 100)) if j == 0 else None)
                if up.any():
                    lw_ = q[up]
                    ax.errorbar(lw_.m, lw_.y, yerr=0.9, lolims=True, fmt="o" if j == 0 else "^", capsize=3,
                                lw=1.3, **kw)
        ax.set_xscale("log")
        ax.set_xlabel(r"stellar mass [$M_\odot$]")
        ax.set_title(lab, fontsize=12)
        ax.tick_params(which="both", direction="in", top=True, right=True)
    axs[0].set_ylabel("time until 99% of stars are seen in F555W (Myr)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=9, loc="center right")
    t_end = s.t_end.max()
    fig.text(0.01, 0.01, r"circles/solid: $\Sigma_{\rm cloud}$ = 0.1, triangles/dashed: 1.0; arrows: most runs still hidden "
             "at %g Myr, the last time analysed (lower limits)\nPedrini clocks start at the onset of ionization "
             "(+≲1–2 Myr deeply embedded before); smooth gas sphere" % t_end, ha="left", fontsize=8, color="0.4")
    fig.tight_layout(rect=(0, 0.06, 0.83, 1))
    p = os.path.join(out, "summary.png")
    fig.savefig(p, dpi=160)
    print("wrote", p)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", choices=("table", "plot"))
    ap.add_argument("--data", default="/scratch/nyd2jp/multiples/", type=no_standard)
    ap.add_argument("--work", default="/scratch/nyd2jp/clusterlight/emergence/", type=no_standard)
    ap.add_argument("--mcl", nargs="*", type=int, default=list(SETS))
    ap.add_argument("--eps", nargs="*")
    ap.add_argument("--ages", default="0.25:10:0.25")
    ap.add_argument("--proj", default="xy", choices=("xy", "yz", "zx"))
    ap.add_argument("--scale", type=float, default=1.0, help="gas column scale (< 1: clumpy or cleared gas)")
    ap.add_argument("--mmin", type=float, default=0.1)
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    a = ap.parse_args()
    os.makedirs(a.work, exist_ok=True)
    table(a) if a.what == "table" else plot(a)


if __name__ == "__main__":
    main()
