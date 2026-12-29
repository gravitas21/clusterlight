"""Bootstrap over runs for the medians in Doga's averaged table.

boot_stat(master, col, keys)   16-84 per cent range of the median (or mean) over runs
boot_ratio(master, col, keys, band, ref)   same for stat(band) / stat(ref), runs paired
`col` may carry Doga's suffix (r_eff_pc_median): the suffix picks the statistic and
the EFF-fit columns use reliable fits only, as in dt_average_spisea_cassum26.py.
With a 'phys_run' column (combine_projections.py) whole physical runs are resampled,
so the three views of one run move together (block bootstrap).
"""
import numpy as np
import pandas as pd

RELIABLE = {"gamma", "a_pc", "r_core_pc", "r_eff_efffit_pc"}


def _split(col):
    for suf, f in (("_median", np.median), ("_mean", np.mean)):
        if col.endswith(suf):
            return col[: -len(suf)], f
    return col, np.median


def _rows(master, base):
    return master[master["reliable"].astype(bool)] if base in RELIABLE else master


def _block(g, cols):
    """values per physical run: list of arrays (one block per run)."""
    return [b[cols].to_numpy(float) for _, b in g.groupby("phys_run")]


def boot_stat(master, col, keys, nboot=1000, seed=0, q=(16, 84)):
    base, f = _split(col)
    rng = np.random.default_rng(seed)
    out = []
    for k, g in _rows(master, base).groupby(keys[0] if len(keys) == 1 else keys):
        g = g[np.isfinite(g[base].to_numpy(float))]
        v = g[base].to_numpy(float)
        lo = hi = np.nan
        if "phys_run" in g and g.phys_run.nunique() >= 2:
            bl = _block(g, base)
            m = [f(np.concatenate([bl[i] for i in rng.integers(0, len(bl), len(bl))]))
                 for _ in range(nboot)]
            lo, hi = np.percentile(m, q)
        elif len(v) >= 2 and "phys_run" not in g:
            m = f(v[rng.integers(0, len(v), (nboot, len(v)))], axis=1)
            lo, hi = np.percentile(m, q)
        out.append({**dict(zip(keys, k if isinstance(k, tuple) else (k,))), "lo": lo, "hi": hi, "n": len(v)})
    return pd.DataFrame(out)


def boot_ratio(master, col, keys, band, ref="R", nboot=1000, seed=0, q=(16, 84)):
    """keys without 'band'; runs that have both bands are resampled together."""
    base, f = _split(col)
    d = _rows(master, base)
    rng = np.random.default_rng(seed)
    out = []
    for k, g in d[d.band.isin([band, ref])].groupby(keys[0] if len(keys) == 1 else keys):
        p = g.pivot_table(index="run", columns="band", values=base).dropna()
        lo = hi = np.nan
        if band in p and ref in p and len(p) >= 2:
            a, b = p[band].to_numpy(), p[ref].to_numpy()
            if "phys_run" in g:                            # resample physical runs
                phys = g.drop_duplicates("run").set_index("run").phys_run.reindex(p.index).to_numpy()
                runs = np.unique(phys)
                blocks = [np.flatnonzero(phys == r) for r in runs]
                r = []
                for _ in range(nboot):
                    i = np.concatenate([blocks[j] for j in rng.integers(0, len(blocks), len(blocks))])
                    r.append(f(a[i]) / f(b[i]))
            else:
                i = rng.integers(0, len(p), (nboot, len(p)))
                r = f(a[i], axis=1) / f(b[i], axis=1)
            lo, hi = np.percentile(r, q)
        out.append({**dict(zip(keys, k if isinstance(k, tuple) else (k,))), "lo": lo, "hi": hi})
    return pd.DataFrame(out)
