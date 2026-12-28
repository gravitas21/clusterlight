#!/usr/bin/env python
"""Write the image-step task list: one line per (mcl, eps_ff, shard).

    python make_tasks.py [--data DIR] [--runs-per-task 5] [--eps sfe_ff003 ...]
        [--sets 300 3000 30000] > tasks_image.txt
Each line: MCL EPS_FF SHARD_INDEX N_SHARDS. One task renders up to
~RUNS_PER_TASK runs x 20 ages x 3 bands.
"""
import argparse
import math
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from doga_run import SETS, find_runs, no_standard  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="/scratch/nyd2jp/multiples/", type=no_standard)
ap.add_argument("--runs-per-task", type=int, default=5)
ap.add_argument("--eps", nargs="*", help="default: every sfe_ffNNN folder found")
ap.add_argument("--sets", nargs="*", type=int, default=list(SETS))
a = ap.parse_args()
for mcl in a.sets:
    root = os.path.join(a.data, SETS[mcl])
    eps = set(a.eps or [])
    if not a.eps:
        for d, sub, _ in os.walk(root):
            depth = os.path.relpath(d, root).count(os.sep) + (d != root)
            eps |= {x for x in sub if re.fullmatch(r"sfe_ff\d+", x)}
            sub[:] = [x for x in sub if not re.fullmatch(r"\d{2,3}", x) and depth < 3]
    for e in sorted(eps):
        n = sum(len(v) * 1 for v in find_runs(a.data, mcl, e).values())
        if n == 0:
            continue
        k = max(1, math.ceil(n / a.runs_per_task))
        for i in range(k):
            print(mcl, e, i, k)
