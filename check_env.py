#!/usr/bin/env python
"""Check the Rivanna environment for Doga's pipeline and list the runs found.

    python check_env.py [--data /scratch/nyd2jp/multiples] [--doga ~/dogacassum/cassum26]
"""
import argparse
import importlib
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from doga_run import SETS, find_runs, no_standard  # noqa: E402

ap = argparse.ArgumentParser()
import sys as _s
print(("  ok   " if "/envs/doga/" in _s.executable else "  FAIL ")+"python "+_s.executable+" "+_s.version.split()[0])
ap.add_argument("--data", default="/scratch/nyd2jp/multiples/", type=no_standard)
ap.add_argument("--doga", default=os.path.expanduser("~/dogacassum/cassum26"))
a = ap.parse_args()
ok = True
for m in ["numpy", "scipy", "astropy", "pandas", "matplotlib", "natsort",
          "pysynphot", "spisea.synthetic", "nbody6tools.Reader",
          "nbody6tools.snowballing", "synthetic_cluster.instrument.psf"]:
    try:
        mod = importlib.import_module(m)
        print(f"  ok   {m} {getattr(mod, '__version__', '')}")
    except Exception as e:
        ok = False
        print(f"  FAIL {m}: {type(e).__name__}: {e}")
for v in ["PYSYN_CDBS", "SPISEA_MODELS"]:
    p = os.environ.get(v, "")
    good = bool(p) and os.path.isdir(p)
    ok &= good
    print(f"  {'ok  ' if good else 'FAIL'} ${v} = {p or '(unset)'}")
good = os.path.isfile(os.path.join(a.doga, "dt_make_image_spisea_cassum26.py"))
ok &= good
print(f"  {'ok  ' if good else 'FAIL'} Doga's scripts in {a.doga}")

print("\nRun folders found (set, eps_ff, sigma: n runs):")
for mcl, name in SETS.items():
    root = os.path.join(a.data, name)
    if not os.path.isdir(root):
        print(f"  {name}: missing ({root})")
        continue
    eps = set()
    for d, sub, _ in os.walk(root):
        depth = os.path.relpath(d, root).count(os.sep) + (d != root)
        eps |= {x for x in sub if re.fullmatch(r"sfe_ff\d+", x)}
        sub[:] = [x for x in sub if not re.fullmatch(r"\d{2,3}", x) and depth < 3]
    for e in sorted(eps):
        n = {s: len(r) for s, r in find_runs(a.data, mcl, e).items()}
        print(f"  {name:9s} {e:10s} {n}")
print("\nALL OK" if ok else "\nfix the FAIL lines first")
