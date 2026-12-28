#!/usr/bin/env python
"""Turn a TRILEGAL (or Besancon) field-star query into the CSV that
`doga_run.py image --field` draws from.

    python field_from_trilegal.py trilegal_output.dat --area 8.2 -o field_l209_b-19.csv \
        [--map m_hst_f814w=F814W m_hst_f435w=F438W m_hst_f275w=F275W]

Query TRILEGAL (http://stev.oapd.inaf.it/cgi-bin/trilegal) at the line of sight
you want, over an area at least the image field of view at the cluster distance:
(FOV_pc / 400 pc, in degrees)^2, e.g. 20 pc -> 8.2 deg^2, 10 pc -> 2.05 deg^2.
Photometric system "HST/WFC3 UVIS" gives F275W, F438W and F814W, the closest set
to the pipeline's WFC3 F275W + ACS F435W/F814W: F438W stands in for ACS F435W and
UVIS F814W for ACS F814W (a few hundredths of a mag apart). Magnitudes are
apparent and include TRILEGAL's extinction model. Any whitespace table with a
'#'-prefixed header line works (Besancon too, with --map).
"""
import argparse

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("table")
ap.add_argument("--area", type=float, required=True, help="query area, deg^2")
ap.add_argument("-o", "--out", required=True)
ap.add_argument("--map", nargs="*", default=["m_hst_f814w=F814W", "m_hst_f435w=F438W",
                                              "m_hst_f275w=F275W"],
                help="pipeline_column=input_column pairs")
a = ap.parse_args()

header = None
with open(a.table) as f:
    for line in f:
        if line.startswith("#") and len(line.split()) > 3:
            header = line.lstrip("#").split()
        elif not line.startswith("#"):
            break
if header is None:
    raise SystemExit("no '#' header line with column names found")
d = pd.read_csv(a.table, sep=r"\s+", comment="#", names=header)
out = pd.DataFrame()
for pair in a.map:
    dst, src = pair.split("=")
    if src not in d:
        raise SystemExit(f"column {src} not in {a.table}; columns: {' '.join(header)}")
    out[dst] = d[src].astype(float)
with open(a.out, "w") as f:
    f.write(f"# area_deg2={a.area}\n# from {a.table}; map {' '.join(a.map)}\n")
    out.to_csv(f, index=False, float_format="%.4f")
print(f"wrote {a.out}: {len(out)} stars over {a.area} deg^2 ({len(out) / a.area:.0f} per deg^2)")
