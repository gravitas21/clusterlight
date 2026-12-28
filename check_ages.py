#!/usr/bin/env python
"""Per-star ages in Doga's image step vs the birth log, for one or more runs.

    python check_ages.py RUN_DIR [RUN_DIR ...] [--ages 2 5 10 20]

For each run and snapshot age it compares three per-star ages:
  as-written  Doga's attach_epoch: sev.83 column 9 (epoch), stars matched on
              sev.83 column 1, binary members -> snapshot age, then her
              "physically impossible" fallback;
  col-fixed   the same, but matched on sev.83 column 2;
  birth log   t - birth time from gradual.97 (every star born after t=0 has a
              SINGLE or BINARY line; stars without one are present at t=0).
sev.83 rows are "TTOT  I  NAME  KW  ..." (checked on a local M3000 run: masses
agree with conf.3 for 802/802 stars matched on column 2, 260/802 on column 1),
so column 1 is the array index, not the star's name.
Uses nbody6tools.Reader like Doga's script; reads only the run folders.
"""
import argparse
import glob
import os

import numpy as np
from nbody6tools import Reader


def birth_times(run):
    tb = {}
    for line in open(os.path.join(run, "gradual.97")):
        w = line.split()
        if len(w) < 5 or w[1] == "TIME":
            continue
        if w[0] == "SINGLE":
            tb[int(w[3])] = float(w[2])
        elif w[0] == "BINARY":
            tb[int(w[3])] = tb[int(w[4])] = float(w[2])
    return tb


def sev_epochs(run, t_nbody, col):
    files = glob.glob(os.path.join(run, "sev.83_*"))
    times = np.array([int(f.split("_")[-1]) for f in files])
    tev = int(np.ceil(t_nbody))
    k = np.where(times == tev)[0]
    k = k[0] if len(k) else int(np.argmin(np.abs(times - tev)))
    s = np.loadtxt(files[k], skiprows=1)
    return dict(zip(s[:, col].astype(int), s[:, 9])), files[k]


def doga_age(names, t_myr, ep):
    e = np.array([ep.get(int(n), np.nan) for n in names])
    has = ~np.isnan(e)
    e[~has] = 0.0
    age = t_myr - e
    bad = (age < 0) | (age > t_myr)
    return np.where(bad, t_myr, age), has.mean(), bad.mean()


ap = argparse.ArgumentParser()
ap.add_argument("runs", nargs="+")
ap.add_argument("--ages", nargs="*", type=float, default=[2, 5, 10, 20])
a = ap.parse_args()
for run in a.runs:
    run = os.path.join(run, "")
    if os.path.realpath(run).startswith("/standard"):
        raise SystemExit("refusing /standard (Rivanna rule)")
    tb = birth_times(run)
    print(f"\n{run}\n  gradual.97: {len(tb)} births logged")
    print("   t(Myr)     N | as-written: real, impossible, |err| | col-fixed: real, impossible, |err|"
          " | no birth line | birth-log age 16/50/84%")
    for age in a.ages:
        try:
            sn = Reader.read_snapshot(run, time=age)
        except Exception as e:
            print(f"  {age:5.1f}: no snapshot ({e})")
            continue
        sn.to_nbody()
        t_nb = sn.time
        names = np.asarray(sn.stars.name).astype(int)
        sn.to_physical()
        t = float(sn.time)
        true = np.array([t - tb.get(int(n), 0.0) for n in names])
        nolog = np.mean([int(n) not in tb for n in names])
        row = []
        for col in (1, 2):
            ep, f = sev_epochs(run, t_nb, col)
            ag, real, bad = doga_age(names, t, ep)
            row.append(f"{real:.2f}, {bad:.2f}, {np.median(np.abs(ag - true)):.2f}")
        q = np.percentile(true, [16, 50, 84])
        print(f"  {t:7.2f} {len(names):5d} | {row[0]:>22} | {row[1]:>21} | {nolog:13.3f} |"
              f" {q[0]:.2f}/{q[1]:.2f}/{q[2]:.2f}   [{os.path.basename(f)}, t_nbody={t_nb:.2f}]")
