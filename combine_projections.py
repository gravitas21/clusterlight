#!/usr/bin/env python
"""Count the xy, yz and zx views of each run as separate realizations.

    python combine_projections.py --out /scratch/nyd2jp/clusterlight/proj3 \
        [--works /scratch/nyd2jp/clusterlight/repro:xy .../proj_yz:yz .../proj_zx:zx]
    then:  python doga_run.py avg --work OUT   (Doga's average over the tripled set)

Reads each WORK's per-run table (master_params_spisea_cassum26.csv), relabels run
NN as NNxy / NNyz / NNzx, keeps the physical run in a 'phys_run' column, and writes
OUT/master_params_spisea_cassum26.csv. Only (mcl, sigma, eps_ff, run, age) present
in every view are kept, so each run contributes all three or none.
The views of one run are not independent: n_realizations triples but the error does
not shrink by sqrt(3). boot.py resamples whole physical runs when 'phys_run' is present.
The WORKs must differ only in --proj (same ages, selection, dust).
"""
import argparse
import os

import pandas as pd

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
C = "/scratch/nyd2jp/clusterlight/"
ap.add_argument("--works", nargs="+", default=[C + "repro:xy", C + "proj_yz:yz", C + "proj_zx:zx"],
                help="WORK:tag pairs")
ap.add_argument("--out", required=True)
a = ap.parse_args()
keys = ["mcl", "sigma", "eps_ff", "run", "age_myr", "band"]
parts = []
for wt in a.works:
    w, tag = wt.rsplit(":", 1)
    if os.path.realpath(w).startswith("/standard"):
        raise SystemExit("refusing /standard (Rivanna rule)")
    d = pd.read_csv(os.path.join(w, "master_params_spisea_cassum26.csv"), dtype={"run": str})
    d["age_myr"] = d.age_myr.round(3)
    d["proj"] = tag
    parts.append(d)
    print(f"{tag}: {len(d)} rows from {w}")
common = None
for d in parts:
    k = set(map(tuple, d[keys].to_numpy()))
    common = k if common is None else common & k
out = []
for d in parts:
    d = d[[tuple(r) in common for r in d[keys].to_numpy()]].copy()
    d["phys_run"] = d.run
    d["run"] = d.run + d.proj
    out.append(d)
res = pd.concat(out, ignore_index=True)
if os.path.abspath(a.out).rstrip("/") == os.path.abspath(C + "repro"):
    raise SystemExit("--out must not be the reproduction")
os.makedirs(a.out, exist_ok=True)
f = os.path.join(a.out, "master_params_spisea_cassum26.csv")
res.to_csv(f, index=False)
n = res.groupby(["mcl", "sigma", "eps_ff", "age_myr", "band"]).run.nunique()
print(f"wrote {f}: {len(res)} rows, {len(common)} (run, age, band) keys in all views; "
      f"realizations per group {n.min()}-{n.max()}")
