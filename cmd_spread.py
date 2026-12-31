#!/usr/bin/env python
"""CMD magnitude spreads of the N-body runs vs cluster time (synthetic F555W/F814W from MIST isochrones).

    python cmd_spread.py table --mcl 3000 [--data DIR] [--work DIR] [--times 1:20:0.5] [--shard-index I --n-shards N]
    python cmd_spread.py plot  [--work DIR] [--onc onc.json]

In 6 equal F555W-F814W bins from 2.39 to 3.74 (the bins of Zhang et al. in prep, slide 8) three spreads of F814W:
  qt   quartile-tail: mean of the faintest 25% minus mean of the brightest 25% (Zhang's measure; reproduced to
       ~0.05 mag on a local eps_ff = 0.03 run with single stars and ages floored at 1 Myr)
  iqr  inter-quartile range P75 - P25 (insensitive to the outer tails)
  clip quartile-tail after removing stars > 3 robust sigma (1.4826 MAD) from each bin's median
Each for 'intrinsic' (every star separately) and 'obs' (ONC-like: stars < 400 au apart in projection merged,
dereddening errors drawn from Da Rio+12 e_Av: colour += 0.40 dA, mag += 0.60 dA; photometric errors 0.03/0.02 mag;
median of NDRAW draws). Ages = time - birth time (gradual.97; stars present at t = 0 have birth 0), floored at 1 Myr.
Isochrones: data/iso_mist_hst (SPISEA MIST v1.2, solar, logAge 5.5-7.6 in 0.05 steps). Output: WORK/cmd_spread/.
"""
import argparse, glob, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
EDGES = np.linspace(2.39, 3.74, 7)
ISO = os.path.join(HERE, "data", "iso_mist_hst")
EAV = os.path.join(HERE, "data", "onc_dario12_eAv.txt")
PC_AU = 206264.806


# ---------------------------------------------------------------- spreads
def _bins(color, mag, edges=EDGES, nmin=8):
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        v = np.sort(mag[(color >= a) & (color < b)])
        if len(v) < nmin:
            return None
        out.append(v)
    return out

def _qt(v):
    q = max(1, len(v) // 4)
    return v[-q:].mean() - v[:q].mean()

def spread_qt(color, mag, edges=EDGES):
    v = _bins(color, mag, edges)
    return np.nan if v is None else float(np.mean([_qt(x) for x in v]))

def spread_iqr(color, mag, edges=EDGES):
    v = _bins(color, mag, edges)
    return np.nan if v is None else float(np.mean([np.percentile(x, 75) - np.percentile(x, 25) for x in v]))

def spread_clip(color, mag, edges=EDGES, k=3.0):
    v = _bins(color, mag, edges)
    if v is None:
        return np.nan
    s = []
    for x in v:
        med = np.median(x); sig = 1.4826 * np.median(np.abs(x - med))
        s.append(_qt(np.sort(x[np.abs(x - med) <= k * sig])))
    return float(np.mean(s))

METRICS = {"qt": spread_qt, "iqr": spread_iqr, "clip": spread_clip}


# ---------------------------------------------------------------- isochrones
class Grid:
    """MIST isochrone grid, linear in log age, interpolated in log mass. log10 flux = -0.4 * absolute mag."""
    def __init__(self, iso_dir=ISO):
        from astropy.table import Table
        files = sorted(glob.glob(os.path.join(iso_dir, "iso_*.fits")))
        self.la = np.array([float(os.path.basename(f).split("_")[1]) for f in files])
        self.dla = float(np.diff(self.la).mean())
        self.lm, self.l5, self.l8, self.mmax = [], [], [], []
        for f in files:
            t = Table.read(f); m = np.array(t["mass"], float)
            self.lm.append(np.log10(m)); self.mmax.append(m.max())
            self.l5.append(-0.4 * np.array(t["m_hst_f555w"], float)); self.l8.append(-0.4 * np.array(t["m_hst_f814w"], float))
        self.mmax = np.array(self.mmax)

    def _one(self, k, lm):
        g = self.lm[k]; ok = (lm >= g[0]) & (lm <= g[-1])
        return (np.where(ok, np.interp(lm, g, self.l5[k]), np.nan), np.where(ok, np.interp(lm, g, self.l8[k]), np.nan))

    def phot(self, m0, age_myr):
        m0 = np.atleast_1d(np.asarray(m0, float))
        la = np.clip(np.log10(np.maximum(np.asarray(age_myr, float), 1e-12) * 1e6) * np.ones_like(m0), self.la[0], self.la[-1])
        i = np.clip(((la - self.la[0]) / self.dla).astype(int), 0, len(self.la) - 2); w = (la - self.la[i]) / self.dla
        lm = np.log10(m0); f5 = np.full(m0.shape, np.nan); f8 = f5.copy()
        alive = (m0 >= 0.1) & (m0 <= (1 - w) * self.mmax[i] + w * self.mmax[i + 1])
        for k in np.unique(i):
            s = np.where((i == k) & alive)[0]
            if len(s):
                a5, a8 = self._one(k, lm[s]); b5, b8 = self._one(k + 1, lm[s]); ww = w[s]
                f5[s] = np.where(np.isfinite(b5), (1 - ww) * a5 + ww * b5, a5)
                f8[s] = np.where(np.isfinite(b8), (1 - ww) * a8 + ww * b8, a8)
        return f5, f8


# ---------------------------------------------------------------- one run
def births(run, m_t0, names_t0):
    """{name: (birth Myr, initial mass Msun)}: gradual.97 for stars born later, the t = 0 snapshot otherwise."""
    pop = {int(n): (0.0, float(m)) for n, m in zip(names_t0, m_t0)}
    p = os.path.join(run, "gradual.97")
    if os.path.exists(p):
        for line in open(p):
            w = line.split()
            if len(w) < 5 or w[1] == "TIME":
                continue
            if w[0] == "SINGLE":
                pop[int(w[3])] = (float(w[2]), float(w[4]))
            elif w[0] == "BINARY" and len(w) >= 7:
                pop[int(w[3])] = (float(w[2]), float(w[5])); pop[int(w[4])] = (float(w[2]), float(w[6]))
    return pop

def merge_close(x, y, f5, f8, au=400.0):
    """Unresolved pairs: mutual closest neighbours closer than AU in projection are summed into one source."""
    from scipy.spatial import cKDTree
    if len(x) < 2:
        return f5, f8, np.ones(len(x), bool)
    xy = np.c_[x, y]; d, j = cKDTree(xy).query(xy, k=2); d, j = d[:, 1], j[:, 1]
    keep = np.ones(len(x), bool); f5, f8 = f5.copy(), f8.copy()
    for i in np.argsort(d):
        k = j[i]
        if d[i] * PC_AU > au: break
        if keep[i] and keep[k] and j[k] == i and i < k:
            f5[i] += f5[k]; f8[i] += f8[k]; keep[k] = False
    return f5, f8, keep

def run_spreads(run, times, grid, eav, rng, ndraw=30):
    from nbody6tools import Reader
    s0 = Reader.read_snapshot(run, time=0.0); s0.to_physical()
    pop = births(run, np.asarray(s0.stars.mass, float), np.asarray(s0.stars.name, int))
    rows = []
    for t in times:
        sn = Reader.read_snapshot(run, time=float(t)); sn.to_physical(); st = sn.stars
        nm = np.asarray(st.name, int); x, y = np.asarray(st.x, float), np.asarray(st.y, float)
        ok = np.array([n in pop for n in nm]); nm, x, y = nm[ok], x[ok], y[ok]
        tb = np.array([pop[n][0] for n in nm]); m0 = np.array([pop[n][1] for n in nm])
        age = float(t) - tb; l5, l8 = grid.phot(m0, np.maximum(age, 1.0)); lit = np.isfinite(l5)
        row = dict(time_myr=float(t), median_age_myr=float(np.median(age[lit])) if lit.any() else np.nan, n_lit=int(lit.sum()))
        c, mg = -2.5 * (l5 - l8)[lit], -2.5 * l8[lit]
        for k, fn in METRICS.items():
            row[f"{k}_intrinsic"] = fn(c, mg)
        f5, f8, keep = merge_close(x[lit], y[lit], 10 ** l5[lit], 10 ** l8[lit])
        cb, mb = -2.5 * np.log10(f5[keep] / f8[keep]), -2.5 * np.log10(f8[keep])
        draws = {k: [] for k in METRICS}
        for _ in range(ndraw):
            dA = rng.normal(0, rng.choice(eav, len(cb)))
            cc = cb + 0.40 * dA + rng.normal(0, 0.03, len(cb)); mm = mb + 0.60 * dA + rng.normal(0, 0.02, len(cb))
            for k, fn in METRICS.items():
                draws[k].append(fn(cc, mm))
        for k in METRICS:
            row[f"{k}_obs"] = float(np.nanmedian(draws[k])) if np.isfinite(draws[k]).any() else np.nan
        rows.append(row)
    return rows


# ---------------------------------------------------------------- steps
EPS = ["sfe_ff001", "sfe_ff003", "sfe_ff010", "sfe_ff030", "sfe_ff100"]

def parse_times(spec):
    a, b, s = (float(v) for v in spec.split(":"))
    return np.round(np.arange(a, b + 1e-9, s), 3)

def table(a):
    import pandas as pd
    from doga_run import find_runs
    tasks = [(sig, e, r, p) for e in EPS for sig, runs in sorted(find_runs(a.data, a.mcl, e).items()) for r, p in sorted(runs.items())]
    if a.sigma:
        tasks = [t for t in tasks if t[0] == a.sigma]
    mine = tasks[a.shard_index::a.n_shards]
    print(f"{len(tasks)} runs found, shard {a.shard_index}/{a.n_shards}: {len(mine)}", flush=True)
    grid, eav = Grid(), np.loadtxt(EAV); rng = np.random.default_rng(1000 + a.shard_index)
    out = os.path.join(a.work, "cmd_spread"); os.makedirs(out, exist_ok=True)
    rows = []
    for sig, e, r, p in mine:
        try:
            for row in run_spreads(p, parse_times(a.times), grid, eav, rng, a.ndraw):
                rows.append(dict(mcl=a.mcl, sigma=sig, eps_ff=e, run=r, **row))
            print(f"  {sig} {e} run {r}: ok", flush=True)
        except Exception as ex:                      # one bad run must not kill the shard
            print(f"  {sig} {e} run {r}: FAILED {ex!r}", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(out, f"spread_M{a.mcl}_shard{a.shard_index}.csv"), index=False)

def plot(a):
    import json, pandas as pd
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    out = os.path.join(a.work, "cmd_spread")
    d = pd.concat([pd.read_csv(f, dtype={"run": str}) for f in sorted(glob.glob(os.path.join(out, "spread_M*_shard*.csv")))])
    d.to_csv(os.path.join(out, "spread_all.csv"), index=False)
    onc = json.load(open(a.onc)) if a.onc else None
    COL = dict(zip(EPS, ["#08306b", "#2b7bba", "#2ca02c", "#f28e2b", "#d62728"]))
    LAB = dict(zip(EPS, ["0.01", "0.03", "0.10", "0.30", "1.00"]))
    TIT = {"qt": "quartile-tail (Zhang)", "iqr": "inter-quartile range", "clip": "clipped quartile-tail (3σ)"}
    for (mcl, sig), g in d.groupby(["mcl", "sigma"]):
        fig, axs = plt.subplots(2, 3, figsize=(15, 8.4), sharex=True)
        for col, kind in enumerate(METRICS):
            for row, ver in enumerate(["intrinsic", "obs"]):
                ax = axs[row, col]; c = f"{kind}_{ver}"
                for e in EPS:
                    q = g[g.eps_ff == e].groupby("time_myr")[c]
                    if not len(q): continue
                    md, lo, hi = q.median(), q.quantile(0.16), q.quantile(0.84)
                    ax.fill_between(md.index, lo, hi, color=COL[e], alpha=0.15, lw=0)
                    ax.plot(md.index, md, color=COL[e], lw=2, label=rf"$\varepsilon_{{\rm ff}}$ = {LAB[e]} (n={g[g.eps_ff == e].run.nunique()})")
                if onc and ver == "obs" and kind in onc:
                    v, l, h = onc[kind]
                    ax.fill_between([1.5, 4.5], l, h, color="#c51b8a", alpha=0.25, lw=0); ax.plot([1.5, 4.5], [v, v], color="#c51b8a", lw=2.5, label="ONC")
                ax.set_title(f"{TIT[kind]}, {'intrinsic' if ver == 'intrinsic' else 'ONC-like errors + unresolved pairs'}", fontsize=11)
                ax.tick_params(top=True, right=True, direction="in")
                if row == 1: ax.set_xlabel("Cluster time [Myr]")
                if col == 0: ax.set_ylabel("spread in F814W [mag]")
        axs[0, 0].legend(frameon=False, fontsize=9)
        if onc: axs[1, 0].legend(frameon=False, fontsize=9, loc="upper right")
        fig.suptitle(rf"$M_{{\rm cl}}$ = {mcl} $M_\odot$, $\Sigma_{{\rm cloud}}$ = {sig[5:].replace('p', '.')} g cm$^{{-2}}$: median of runs, band = 16–84% of runs", fontsize=13)
        fig.tight_layout(); f = os.path.join(out, f"spread_M{mcl}_{sig}.png"); fig.savefig(f, dpi=150); print("wrote", f)

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    t = sp.add_parser("table"); t.add_argument("--mcl", type=int, default=3000); t.add_argument("--sigma", default=None)
    t.add_argument("--data", default="/scratch/nyd2jp/multiples/"); t.add_argument("--times", default="1:20:0.5")
    t.add_argument("--shard-index", type=int, default=0); t.add_argument("--n-shards", type=int, default=1); t.add_argument("--ndraw", type=int, default=30)
    p = sp.add_parser("plot"); p.add_argument("--onc", default=None, help="JSON {metric: [value, p16, p84]} for the ONC")
    for q in (t, p):
        q.add_argument("--work", default="/scratch/nyd2jp/clusterlight/repro/")
    a = ap.parse_args()
    if "/standard/" in os.path.abspath(a.work) or "/standard/" in os.path.abspath(getattr(a, "data", "")):
        sys.exit("never read or write /standard: use the /scratch copies")
    table(a) if a.cmd == "table" else plot(a)

if __name__ == "__main__":
    main()
