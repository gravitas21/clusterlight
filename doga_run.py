#!/usr/bin/env python
"""Run one step of Doga Tamel's cassum26 SPISEA pipeline, unmodified, on our data.

    python doga_run.py STEP [--doga ~/dogacassum/cassum26] [--work DIR]
                            [--data DIR] [--dry-run] -- [args for Doga's script]

STEP: iso | image | center | fit | avg | plot | diag
  iso    dt_build_isochrone_grid_rgu.py    (SPISEA grid, ~45 min, once)
  image  dt_make_image_spisea_cassum26.py  (--mcl/--sigma/--eps-ff/--run/--shard-index/--n-shards)
  center dt_find_center_spisea_cassum26.py
  fit    dt_fit_spisea_cassum26.py         (--shard-index/--n-shards; then cat the shards)
  avg    dt_average_spisea_cassum26.py
  plot   dt_plot_spisea_cassum26.py
  diag   dt_eff_fit_diagnostic_spisea.py

Doga's repository is only read, never written: the script's source is read
as text, its hard-coded paths are swapped for ours, and it is exec'd here
(no import, so no __pycache__ in their folder). Changes, all outside their file:
  * '/storage1/users/dtamel/cassum26/' -> WORK (outputs, isochrone caches);
  * image step: MASS_CONFIGS rebuilt from the run folders that exist under
    DATA/{M300,M3000new,M30000}; a missing (Mcl, sigma, eps_ff, run) folder is
    skipped instead of crashing.
Run folders are numeric folders (NN or NNN) at most 4 levels below the set
folder with a path component equal to eps_ff; 'sigma1p0' anywhere in the
path sets sigma, else sigma0p1. Exact
folder-name match on eps_ff, so sfe_ff003_sebug is never picked up.
"""
import argparse
import os
import re
import sys
import textwrap

STEPS = {
    "iso": "dt_build_isochrone_grid_rgu.py",
    "image": "dt_make_image_spisea_cassum26.py",
    "center": "dt_find_center_spisea_cassum26.py",
    "fit": "dt_fit_spisea_cassum26.py",
    "avg": "dt_average_spisea_cassum26.py",
    "plot": "dt_plot_spisea_cassum26.py",
    "diag": "dt_eff_fit_diagnostic_spisea.py",
}
DOGA_OUT = "/storage1/users/dtamel/cassum26/"
SETS = {300: "M300", 3000: "M3000new", 30000: "M30000"}
RUN_RE = re.compile(r"^\d{2,3}$")


def no_standard(path):
    """Rivanna rule: jobs never read/write /standard (use the /scratch copy)."""
    if os.path.realpath(os.path.expanduser(path)).startswith("/standard"):
        raise SystemExit("refusing %s: Rivanna asks not to read/write /standard; "
                         "copy the runs to /scratch/$USER/multiples first" % path)
    return path


def find_runs(data, mcl, eps_ff, maxdepth=4):
    """{sigma: {run: folder/}} for one mass set and eps_ff.

    Walks at most MAXDEPTH levels below the set folder and never lists the
    inside of a run folder (they hold thousands of files)."""
    root = os.path.join(data, SETS[mcl])
    out = {}
    for d, sub, _ in os.walk(root):
        rel = os.path.relpath(d, root)
        parts = [] if rel == "." else rel.split(os.sep)
        runs = [x for x in sub if RUN_RE.match(x)]
        sub[:] = [x for x in sub if not RUN_RE.match(x)
                  and len(parts) + 1 < maxdepth]
        if eps_ff not in parts:
            continue
        sigma = "sigma1p0" if "sigma1p0" in parts else "sigma0p1"
        for r in runs:
            out.setdefault(sigma, {})[r] = os.path.join(d, r, "")
    return out


def mass_configs(data, eps_ff):
    cfgs = {}
    for mcl in SETS:
        runs = find_runs(data, mcl, eps_ff)
        if not runs:
            continue
        cfgs[mcl] = {
            "base": {s: s for s in runs},
            "sigmas": sorted(runs),
            "folder": (lambda base, sigma, eps, run, _r=runs:
                       _r.get(sigma, {}).get(run, "/nonexistent/")),
            "runs": sorted({r for v in runs.values() for r in v}),
        }
    return cfgs


# ---------------------------------------------------------------- extensions
# Opt-in changes to the image step, applied as text patches to Doga's source at
# exec time (her file is never edited). Each anchor must occur exactly once, so
# a change on her side stops the run instead of silently skipping a patch.
PROJ_AXES = {"xy": ("x", "y"), "yz": ("y", "z"), "zx": ("z", "x")}


def _patch(src, old, new, what):
    n = src.count(old)
    if n != 1:
        raise SystemExit(f"[doga_run] extension '{what}': anchor found {n}x in "
                         "Doga's image script (expected 1); her code changed, "
                         "update the patch in doga_run.py")
    return src.replace(old, new)


def apply_extensions(head, dark_remnants=False, proj="xy", wcs_cat=False):
    if dark_remnants:   # her own TODO (comment above the line): kstar>=10 emit no light
        head = _patch(head, "is_remnant = np.zeros_like(mass, dtype=bool)",
                      "is_remnant = kstar >= 10   # [doga_run --dark-remnants]",
                      "dark-remnants")
        head = _patch(head, "-- currently still included in photometry (known issue, see comment above)",
                      "-- excluded from photometry ([doga_run --dark-remnants])",
                      "dark-remnants message")
    if proj != "xy":    # project along a different axis (centring/bound cut stay 3-D)
        h, v = PROJ_AXES[proj]
        head = _patch(head,
                      "x, y = np.asarray(stars.x)[valid_mass], np.asarray(stars.y)[valid_mass]",
                      f"x, y = np.asarray(stars.{h})[valid_mass], np.asarray(stars.{v})[valid_mass]"
                      f"   # [doga_run --proj {proj}]",
                      "proj")
    if proj != "xy" or dark_remnants or wcs_cat:
        tags = (f"        hdr['PROJ'] = ('{proj}', 'Projection plane (image x, y axes)')\n"
                f"        hdr['DARKREM'] = ({bool(dark_remnants)}, 'kstar>=10 excluded from light')\n")
        if wcs_cat:     # sky WCS (tangent plane at an arbitrary RA=Dec=0) + physical pc WCS 'A'
            tags += (
                "        _deg = np.degrees(pixel_scale / DISTANCE)\n"
                "        for _k, _v in (('WCSAXES', 2), ('CTYPE1', 'RA---TAN'), ('CTYPE2', 'DEC--TAN'),\n"
                "                       ('CUNIT1', 'deg'), ('CUNIT2', 'deg'),\n"
                "                       ('CRPIX1', GRID_SIZE / 2 + 0.5), ('CRPIX2', GRID_SIZE / 2 + 0.5),\n"
                "                       ('CRVAL1', 0.0), ('CRVAL2', 0.0), ('CDELT1', -_deg), ('CDELT2', _deg),\n"
                "                       ('CTYPE1A', 'X'), ('CTYPE2A', 'Y'), ('CUNIT1A', 'pc'), ('CUNIT2A', 'pc'),\n"
                "                       ('CRPIX1A', GRID_SIZE / 2 + 0.5), ('CRPIX2A', GRID_SIZE / 2 + 0.5),\n"
                "                       ('CRVAL1A', 0.0), ('CRVAL2A', 0.0),\n"
                "                       ('CDELT1A', pixel_scale), ('CDELT2A', pixel_scale),\n"
                "                       ('BUNIT', 'arbitrary flux (SPISEA flux0 units)')):\n"
                "            hdr[_k] = _v\n"
                "        hdr['COMMENT'] = 'WCS: sky axes at an arbitrary RA=Dec=0; +x maps to -RA. WCS A: projected pc from the cluster mass centre.'\n")
        head = _patch(head,
                      "        hdul.append(fits.ImageHDU(data=img.astype(np.float32), header=hdr, name=band_name))",
                      tags + "        hdul.append(fits.ImageHDU(data=img.astype(np.float32), header=hdr, name=band_name))",
                      "fits header")
    if wcs_cat:         # per-star sidecar: what went into the image
        head = _patch(head,
                      '    print(f"    SPISEA FITS saved: {fits_path}")',
                      '    print(f"    SPISEA FITS saved: {fits_path}")\n'
                      '    _cat = {"x_pc": x, "y_pc": y, "mass_msun": mass, "age_myr": age_myr,\n'
                      '            "kstar": np.asarray(kstar)[valid_mass],\n'
                      '            "px": (x + boxsize / 2.0) / boxsize * GRID_SIZE + 0.5,\n'
                      '            "py": (y + boxsize / 2.0) / boxsize * GRID_SIZE + 0.5}\n'
                      '    for _f, _c in FILTER_MAG_COL.items():\n'
                      '        if _c in photo:\n'
                      '            _cat["mag_" + BAND_NAME[_f]] = np.asarray(photo[_c])\n'
                      '    import pandas as _pd\n'
                      '    _pd.DataFrame(_cat).to_csv(fits_path.replace("_SPISEA.fits", "_stars.csv.gz"),\n'
                      '                               index=False, float_format="%.5g")\n',
                      "star catalogue")
    return head


def split_main(src):
    m = re.search(r"^if __name__ == ['\"]__main__['\"]:\s*\n", src, re.M)
    if not m:
        return src, ""
    return src[:m.start()], textwrap.dedent(src[m.end():])


def main():
    argv = sys.argv[1:]
    rest = []
    if "--" in argv:
        k = argv.index("--")
        argv, rest = argv[:k], argv[k + 1:]
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=STEPS)
    ap.add_argument("--doga", default=os.path.expanduser("~/dogacassum/cassum26"))
    ap.add_argument("--work", default="/scratch/nyd2jp/clusterlight/repro/", type=no_standard)
    ap.add_argument("--data", default="/scratch/nyd2jp/multiples/", type=no_standard)
    ap.add_argument("--dry-run", action="store_true",
                    help="image step: list the run folders found, render nothing")
    g = ap.add_argument_group("extensions (image step; need a --work other than the reproduction's)")
    g.add_argument("--dark-remnants", action="store_true",
                   help="WD/NS/BH (kstar>=10) give no light (Doga's own TODO)")
    g.add_argument("--proj", choices=PROJ_AXES, default="xy",
                   help="projection plane: xy (Doga's), yz or zx")
    g.add_argument("--wcs-cat", action="store_true",
                   help="WCS headers (sky + pc) and a per-star catalogue <label>_stars.csv.gz")
    ap.add_argument("--iso-from", default="/scratch/nyd2jp/clusterlight/repro/",
                    help="reuse this work folder's isochrone cache when --work has none")
    a = ap.parse_args(argv)
    work = os.path.join(os.path.abspath(a.work), "")
    os.makedirs(work, exist_ok=True)
    ext = a.dark_remnants or a.proj != "xy" or a.wcs_cat
    repro = os.path.join(os.path.abspath("/scratch/nyd2jp/clusterlight/repro/"), "")
    if ext and work == repro:
        raise SystemExit("[doga_run] extensions write to their own --work, e.g. "
                         "/scratch/nyd2jp/clusterlight/proj_yz/; the reproduction stays as Doga's method")
    iso_src = os.path.join(os.path.abspath(a.iso_from), "isochrones_rbuv")
    iso_dst = os.path.join(work, "isochrones_rbuv")
    if a.step != "iso" and not os.path.exists(iso_dst) and os.path.isdir(iso_src) \
            and os.path.abspath(iso_src) != os.path.abspath(iso_dst):
        os.symlink(iso_src, iso_dst)
        print(f"[doga_run] isochrone cache: {iso_dst} -> {iso_src}", flush=True)

    path = os.path.join(a.doga, STEPS[a.step])
    src = open(path).read().replace(DOGA_OUT, work)
    head, body = split_main(src)
    if a.step == "image":
        head = apply_extensions(head, a.dark_remnants, a.proj, a.wcs_cat)
        if ext:
            print(f"[doga_run] extensions: dark_remnants={a.dark_remnants} "
                  f"proj={a.proj} wcs_cat={a.wcs_cat}", flush=True)

    sys.dont_write_bytecode = True
    sys.path.insert(0, a.doga)  # diag imports dt_fit_* by name
    sys.argv = [path] + rest
    ns = {"__name__": "__doga__", "__file__": path}
    exec(compile(head, path, "exec"), ns)

    if a.step == "image":
        eps = ns["EPS_FF"]
        if "--eps-ff" in rest:
            eps = rest[rest.index("--eps-ff") + 1]
        ns["MASS_CONFIGS"] = mass_configs(a.data, eps)
        for mcl, c in ns["MASS_CONFIGS"].items():
            n = {s: len(find_runs(a.data, mcl, eps)[s]) for s in c["sigmas"]}
            print(f"[doga_run] M{mcl} {eps}: runs per sigma {n}", flush=True)
        if a.dry_run:
            return
        orig = ns["discover_available_ages"]

        def safe(folder, _orig=orig):
            if not os.path.isdir(folder):
                raise SystemExit(f"no run folder {folder}")
            return _orig(folder)
        ns["discover_available_ages"] = safe

    ns["__name__"] = "__main__"
    print(f"[doga_run] {STEPS[a.step]} with OUTDIR -> {work}", flush=True)
    exec(compile(body, path, "exec"), ns)


if __name__ == "__main__":
    main()
