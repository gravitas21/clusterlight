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
Options that change the method (own --work; see --help): --dark-remnants, --proj,
--wcs-cat, --all-stars, --fov, --pm-cut/--pm-err, --field, --fit-bg, --ages,
--sev-name-fix, --birth-ages, --av/--av-sigma/--rv, --gas-dust.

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

HERE = os.path.dirname(os.path.abspath(__file__))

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


def apply_selection(head, proj="xy", all_stars=False, fov=None, pm_cut=None,
                    pm_err=0.0, field=None):
    """Which stars go into the image, and the frame (all before the other patches).

    all_stars  every star in the snapshot, not only the snowballing-bound ones;
    fov        fixed field of view in pc (Doga: 2 x 1.15 x r(99% bound mass));
    pm_cut     keep stars whose sky-plane velocity is within PM_CUT robust sigma of
               the bound stars' (Gaia-like proper-motion membership), after adding
               Gaussian errors of PM_ERR km/s per axis;
    field      CSV of Galactic field stars (apparent mags in Doga's m_hst_* columns,
               '# area_deg2=X' comment), drawn at their sky density over the frame."""
    if not (all_stars or fov or pm_cut or field):
        return head
    h, v = PROJ_AXES[proj]
    head = "import zlib\n" + head
    if all_stars or pm_cut:
        head = _patch(head, "    stars = stars_all[bound_mask]\n",
                      f"    stars = stars_all if {bool(all_stars)} else stars_all[bound_mask]"
                      "   # [doga_run --all-stars]\n"
                      f"    _ref_bound = np.asarray(bound_mask, bool) if {bool(all_stars)} "
                      "else np.ones(n_bound, bool)\n",
                      "all-stars")
    if pm_cut:
        head = _patch(
            head, "    valid_mass = (mass > 0) & np.isfinite(mass) & ~is_remnant\n",
            f"    _vh = np.asarray(stars.v{h}, float); _vv = np.asarray(stars.v{v}, float)\n"
            f"    if {float(pm_err)} > 0:\n"
            "        _rp = np.random.default_rng(zlib.crc32(label.encode()) + 1)\n"
            f"        _vh = _vh + _rp.normal(0.0, {float(pm_err)}, _vh.size)\n"
            f"        _vv = _vv + _rp.normal(0.0, {float(pm_err)}, _vv.size)\n"
            "    _v0h, _v0v = np.median(_vh[_ref_bound]), np.median(_vv[_ref_bound])\n"
            "    _sh = 1.4826 * np.median(np.abs(_vh[_ref_bound] - _v0h))\n"
            "    _sv = 1.4826 * np.median(np.abs(_vv[_ref_bound] - _v0v))\n"
            f"    _pm_member = np.hypot((_vh - _v0h) / _sh, (_vv - _v0v) / _sv) < {float(pm_cut)}\n"
            "    print(f\"    [doga_run] proper-motion members: {int(_pm_member.sum())}/{len(_pm_member)} \"\n"
            f"          f\"(within {float(pm_cut)} robust sigma of the bound stars, errors {float(pm_err)} km/s)\")\n"
            "    valid_mass = (mass > 0) & np.isfinite(mass) & ~is_remnant & _pm_member\n",
            "pm-cut")
    if fov:
        head = _patch(head, "    boxsize = adaptive_boxsize(x, y, mass)\n",
                      f"    boxsize = {float(fov)}   # [doga_run --fov] fixed field of view, pc\n",
                      "fov")
        head = _patch(head, 'print(f"    Adaptive box: {boxsize:.2f} pc,',
                      'print(f"    Fixed box ([doga_run --fov]): {boxsize:.2f} pc,', "fov log")
        head = _patch(head, "'Physical box size [pc] (adaptive, per-snapshot)'",
                      "'Physical box size [pc] (fixed, doga_run --fov)'", "fov header")
    if field:
        head += (
            "\n\n_FIELD_CACHE = {}\n\n\n"
            "def _field_catalog(path):\n"
            "    if path not in _FIELD_CACHE:\n"
            "        import pandas as _pd\n"
            "        area = None\n"
            "        for line in open(path):\n"
            "            if not line.startswith('#'):\n"
            "                break\n"
            "            if 'area_deg2=' in line:\n"
            "                area = float(line.split('area_deg2=')[1].split()[0])\n"
            "        if not area:\n"
            "            raise SystemExit(f'{path}: needs a \"# area_deg2=X\" header line')\n"
            "        _FIELD_CACHE[path] = (_pd.read_csv(path, comment='#'), area)\n"
            "    return _FIELD_CACHE[path]\n")
        head = _patch(
            head,
            "    psf_kw = hubble_psf_scale(1.0)\n"
            "    images = render_bands(x, y, flux_by_band, GRID_SIZE, boxsize, psf_kw)\n",
            f"    _fld, _fld_area = _field_catalog({field!r})\n"
            "    _area = np.degrees(boxsize / DISTANCE) ** 2\n"
            "    _rf = np.random.default_rng(zlib.crc32(label.encode()))\n"
            "    _nf = int(_rf.poisson(len(_fld) * _area / _fld_area))\n"
            "    _pick = _rf.integers(0, len(_fld), _nf)\n"
            "    _xr = np.concatenate([x, _rf.uniform(-boxsize / 2, boxsize / 2, _nf)])\n"
            "    _yr = np.concatenate([y, _rf.uniform(-boxsize / 2, boxsize / 2, _nf)])\n"
            "    for _f, _c in FILTER_MAG_COL.items():\n"
            "        _b = BAND_NAME[_f]\n"
            "        if _b in flux_by_band:\n"
            "            _m = _fld[_c].to_numpy(float)[_pick] if _c in _fld else np.full(_nf, np.nan)\n"
            "            flux_by_band[_b] = np.concatenate([flux_by_band[_b], magnitudes_to_flux(_m, _f)])\n"
            "    print(f\"    [doga_run] field stars: {_nf} over {_area:.3f} deg2\")\n"
            "    psf_kw = hubble_psf_scale(1.0)\n"
            "    images = render_bands(_xr, _yr, flux_by_band, GRID_SIZE, boxsize, psf_kw)\n",
            "field")
    tags = (f"        hdr['ALLSTARS'] = ({bool(all_stars)}, 'all stars, not only bound')\n"
            f"        hdr['FOVFIX'] = ({float(fov or 0)}, 'fixed field of view [pc], 0 = Doga adaptive')\n"
            f"        hdr['PMCUT'] = ({float(pm_cut or 0)}, 'proper-motion cut [robust sigma], 0 = none')\n"
            f"        hdr['PMERR'] = ({float(pm_err)}, 'velocity error per axis [km/s]')\n"
            + ("        hdr['NFIELD'] = (_nf, 'Galactic field stars added')\n" if field else ""))
    return _patch(head,
                  "        hdul.append(fits.ImageHDU(data=img.astype(np.float32), header=hdr, name=band_name))",
                  tags + "        hdul.append(fits.ImageHDU(data=img.astype(np.float32), header=hdr, name=band_name))",
                  "selection header")


def apply_fit_background(head, body):
    """--fit-bg: EFF plus a constant sky term mu_bg (mag/arcsec^2), fitted in flux."""
    head = _patch(head, "FIT_P0     = lambda mu_min, r_med: [mu_min, r_med, 2.0]",
                  "FIT_P0     = lambda mu_min, r_med: [mu_min, r_med, 2.0, mu_min + 8.0]   # [doga_run --fit-bg]",
                  "fit-bg p0")
    head = _patch(head, "FIT_BOUNDS = ([-30, 1e-3, 0.1], [60, 50, 10])",
                  "FIT_BOUNDS = ([-30, 1e-3, 0.1, -30], [60, 50, 10, 90])   # [doga_run --fit-bg]",
                  "fit-bg bounds")
    head = _patch(head,
                  "def eff_profile_mag(r, mu_0, a, gamma):\n"
                  "    return mu_0 + 1.25 * gamma * np.log10(1.0 + (r / a) ** 2)\n",
                  "def eff_profile_mag(r, mu_0, a, gamma, mu_bg):   # [doga_run --fit-bg]\n"
                  "    f = 10.0 ** (-0.4 * (mu_0 + 1.25 * gamma * np.log10(1.0 + (r / a) ** 2)))\n"
                  "    return -2.5 * np.log10(f + 10.0 ** (-0.4 * mu_bg))\n",
                  "fit-bg model")
    head = _patch(head, "(mu_lo, a_lo, gamma_lo), (mu_hi, a_hi, gamma_hi) = FIT_BOUNDS",
                  "(mu_lo, a_lo, gamma_lo, *_), (mu_hi, a_hi, gamma_hi, *_) = FIT_BOUNDS",
                  "fit-bg bound check")
    body = _patch(body, "mu_0, a_eff, gamma_val = popt",
                  "mu_0, a_eff, gamma_val, mu_bg_fit = popt", "fit-bg popt")
    body = _patch(body, "'mu_0': mu_0, 'gamma': gamma_val,",
                  "'mu_0': mu_0, 'mu_bg': mu_bg_fit, 'gamma': gamma_val,", "fit-bg row")
    return head, body


def parse_ages(spec):
    """'0.5:20:0.5', '0.5:5:0.5,6:20:1' or '1,2,3.5' -> sorted ages in Myr
    (start:stop:step includes stop). Whole numbers stay ints, so their labels
    (t1Myr ... t20Myr) are the same as Doga's."""
    out = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" in part:
            lo, hi, st = (float(x) for x in part.split(":"))
            if st <= 0 or hi < lo:
                raise SystemExit(f"--ages: bad range {part}")
            n = int(round((hi - lo) / st))
            out |= {round(lo + i * st, 3) for i in range(n + 1)}
        else:
            out.add(round(float(part), 3))
    if not out or min(out) <= 0:
        raise SystemExit(f"--ages: need ages > 0 Myr, got {spec}")
    return [int(x) if x == int(x) else x for x in sorted(out)]


def apply_ages_body(body):
    """Labels t{age:g}Myr: identical to Doga's t{age:.0f}Myr for whole Myr, and
    t0.5Myr, t1.5Myr ... for half Myr (her centre/fit regexes accept decimals)."""
    return _patch(body, '_t{age:.0f}Myr"', '_t{age:g}Myr"', "age labels")


def apply_age_source(head, sev_name_fix=False, birth_ages=False):
    """Per-star ages (see check_ages.py).

    sev_name_fix  match sev.83 rows on column 2 (NAME) instead of column 1 (the
                  row index), which mismatches most stars in Doga's version;
                  binary components still fall back to the snapshot age;
    birth_ages    every star's age from its gradual.97 birth line (SINGLE, or
                  both BINARY members); stars with no line were present at t=0.
                  Ignores BSE rejuvenation of merger products (Doga's reason for
                  the sev.83 epoch); that is the trade-off to test."""
    if not (sev_name_fix or birth_ages):
        return head
    if sev_name_fix:
        head = _patch(head,
                      "extract_star_data(sevfiles[ind[0]], snap.stars.name, names_column=1, extract_columns=[9])",
                      "extract_star_data(sevfiles[ind[0]], snap.stars.name, names_column=2, extract_columns=[9])"
                      "  # [doga_run --sev-name-fix] col 2 = NAME",
                      "sev-name-fix")
    if birth_ages:
        head = _patch(head,
                      "    stars.epoch = data[:, 0]\n"
                      '    print(f"    Real per-star age (single stars): {n_single}/{len(stars.x)}; "\n'
                      '          f"rest fall back to snapshot age (binary components)")\n',
                      "    _tb = _birth_times(folder)   # [doga_run --birth-ages]\n"
                      "    _nm = np.asarray(stars.name).astype(int)\n"
                      "    stars.epoch = np.array([_tb.get(n, 0.0) for n in _nm])\n"
                      '    print(f"    [doga_run --birth-ages] gradual.97 birth time for "\n'
                      '          f"{sum(n in _tb for n in _nm)}/{len(_nm)} stars; rest present at t=0")\n',
                      "birth-ages")
        # the nearest snapshot can be up to half a snapshot step past `time`: a star
        # born in between is newborn (age 0), not Doga's snapshot-age fallback
        head = _patch(head, "    age_myr = time - np.asarray(stars.epoch, dtype=float)\n",
                      "    age_myr = np.maximum(time - np.asarray(stars.epoch, dtype=float), 0.0)"
                      "   # [doga_run --birth-ages]\n", "birth-ages clamp")
        head += (
            "\n\n_BIRTH_CACHE = {}\n\n\n"
            "def _birth_times(folder):   # [doga_run --birth-ages]\n"
            "    if folder not in _BIRTH_CACHE:\n"
            "        tb = {}\n"
            "        for line in open(os.path.join(folder, 'gradual.97')):\n"
            "            w = line.split()\n"
            "            if len(w) < 5 or w[1] == 'TIME':\n"
            "                continue\n"
            "            if w[0] == 'SINGLE':\n"
            "                tb[int(w[3])] = float(w[2])\n"
            "            elif w[0] == 'BINARY':\n"
            "                tb[int(w[3])] = tb[int(w[4])] = float(w[2])\n"
            "        _BIRTH_CACHE[folder] = tb\n"
            "    return _BIRTH_CACHE[folder]\n")
    src = "birth" if birth_ages else "sevname"
    return _patch(head,
                  "        hdul.append(fits.ImageHDU(data=img.astype(np.float32), header=hdr, name=band_name))",
                  f"        hdr['AGESRC'] = ('{src}', 'per-star ages: birth=gradual.97, sevname=sev.83 col 2')\n"
                  "        hdul.append(fits.ImageHDU(data=img.astype(np.float32), header=hdr, name=band_name))",
                  "age-source header")


PIVOT_UM = {"m_hst_f814w": 0.8045, "m_hst_f435w": 0.4330, "m_hst_f275w": 0.2710,
            "m_hst_f555w": 0.5308}


def ccm89(lam_um, rv=3.1):
    """A_lambda / A_V, Cardelli, Clayton & Mathis (1989), 0.125-3.3 micron."""
    x = 1.0 / lam_um
    if 0.3 <= x < 1.1:
        a, b = 0.574 * x ** 1.61, -0.527 * x ** 1.61
    elif 1.1 <= x < 3.3:
        y = x - 1.82
        a = (1 + 0.17699 * y - 0.50447 * y ** 2 - 0.02427 * y ** 3 + 0.72085 * y ** 4
             + 0.01979 * y ** 5 - 0.77530 * y ** 6 + 0.32999 * y ** 7)
        b = (1.41338 * y + 2.28305 * y ** 2 + 1.07233 * y ** 3 - 5.38434 * y ** 4
             - 0.62251 * y ** 5 + 5.30260 * y ** 6 - 2.09002 * y ** 7)
    elif 3.3 <= x <= 8.0:
        fa = fb = 0.0
        if x >= 5.9:
            fa = -0.04473 * (x - 5.9) ** 2 - 0.009779 * (x - 5.9) ** 3
            fb = 0.2130 * (x - 5.9) ** 2 + 0.1207 * (x - 5.9) ** 3
        a = 1.752 - 0.316 * x - 0.104 / ((x - 4.67) ** 2 + 0.341) + fa
        b = -3.090 + 1.825 * x + 1.206 / ((x - 4.62) ** 2 + 0.263) + fb
    else:
        raise ValueError(f"CCM89 undefined at {lam_um} micron")
    return a + b / rv


def apply_extinction(head, av=0.0, av_sigma=0.0, rv=3.1):
    """Dust on the cluster stars (Doga's isochrones are built with A_Ks = 0).

    av        mean A_V [mag];
    av_sigma  differential extinction: per-star A_V log-normal with mean AV and
              log-scatter AV_SIGMA (dex-like, natural log), seeded per image;
    rv        R_V for CCM89, evaluated at each filter's pivot wavelength (a few
              per cent off for very blue or red spectra in the wide filters).
    Field stars from --field are not reddened again (TRILEGAL includes foreground dust)."""
    if not av:
        return head
    ratios = {c: round(ccm89(l, rv), 4) for c, l in PIVOT_UM.items()}
    head = "import zlib\n" + head
    head = _patch(head, "    photo = iso_grid.query(age_myr, mass)\n",
                  "    photo = iso_grid.query(age_myr, mass)\n"
                  f"    _av = np.full(len(mass), {float(av)})   # [doga_run --av]\n"
                  f"    if {float(av_sigma)} > 0:\n"
                  "        _rg = np.random.default_rng(zlib.crc32(label.encode()) + 2)\n"
                  f"        _av = {float(av)} * np.exp({float(av_sigma)} * _rg.standard_normal(len(mass))"
                  f" - 0.5 * {float(av_sigma)} ** 2)\n"
                  f"    for _c, _r in {ratios!r}.items():\n"
                  "        if _c in photo:\n"
                  "            photo[_c] = photo[_c] + _r * _av\n"
                  "    print(f\"    [doga_run] extinction: A_V mean {_av.mean():.2f}, \"\n"
                  f"          f\"16-84% {{np.percentile(_av, 16):.2f}}-{{np.percentile(_av, 84):.2f}} (R_V {float(rv)})\")\n",
                  "extinction")
    return _patch(head,
                  "        hdul.append(fits.ImageHDU(data=img.astype(np.float32), header=hdr, name=band_name))",
                  f"        hdr['AV'] = ({float(av)}, 'mean A_V of cluster stars [mag]')\n"
                  f"        hdr['AVSIG'] = ({float(av_sigma)}, 'log-normal scatter of per-star A_V')\n"
                  f"        hdr['RV'] = ({float(rv)}, 'R_V (CCM89 at pivot wavelengths)')\n"
                  "        hdul.append(fits.ImageHDU(data=img.astype(np.float32), header=hdr, name=band_name))",
                  "extinction header")


STAR_CACHE_CODE = """

class _CachedStars:   # [doga_run --star-cache] stand-in for nbody6tools' particle set
    def __init__(self, **cols):
        self.__dict__.update(cols)

    def __getitem__(self, m):
        return _CachedStars(**{k: np.asarray(v)[m] for k, v in self.__dict__.items()})


_STAR_COLS = ("x", "y", "z", "vx", "vy", "vz", "mass", "kstar", "epoch", "name")


def _star_cache_file(label):
    return os.path.join(STAR_CACHE_DIR, label + ".npz")


def _atomic_savez(path, **arrs):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "wb") as fh:
        np.savez(fh, **arrs)
    os.replace(tmp, path)


def _load_star_cache(path):
    z = dict(np.load(path))
    st = _CachedStars(**{k: z[k] for k in z if k != "bound" and not k.startswith("photo_")},
                      idx=np.arange(len(z["x"])))
    return st, z["bound"].astype(bool)


def _save_star_cache(path, st, bound):
    cols = [k for k in _STAR_COLS + ("gx", "gy", "gz") if hasattr(st, k)]
    _atomic_savez(path, bound=np.asarray(bound, bool),
                  **{k: np.asarray(getattr(st, k), float if k != "name" else np.int64) for k in cols})


def _cached_photo(path, idx, age_myr, mass, iso_grid):
    z = dict(np.load(path))
    n = len(z["x"])
    done = z.get("photo_done", np.zeros(n, bool))
    miss = ~done[idx]
    if miss.any():
        q = iso_grid.query(age_myr[miss], mass[miss])
        for c, v in q.items():
            col = z.get("photo_" + c, np.full(n, np.nan))
            col[idx[miss]] = v
            z["photo_" + c] = col
        done[idx[miss]] = True
        z["photo_done"] = done
        _atomic_savez(path, **z)
    print(f"    [doga_run --star-cache] photometry: {int((~miss).sum())} cached, {int(miss.sum())} computed")
    return {k[6:]: z[k][idx] for k in z if k.startswith("photo_") and k != "photo_done"}
"""


def apply_star_cache(head, cache_dir, agesrc="doga"):
    """Per-snapshot cache of the star table (positions, velocities, mass, kstar,
    per-star epoch, bound flag) and of the SPISEA photometry, filled lazily per star.
    Keyed by image label and age source; projection, selection, field, dust and the
    frame do not change it, so variants share it. Outputs are identical with or without."""
    if not cache_dir:
        return head
    head = apply_gas_frame(head)          # so later --gas-dust variants can share the cache
    d = os.path.join(os.path.abspath(cache_dir), agesrc)
    head = _patch(head,
                  "    sn = Reader.read_snapshot(folder, time=time)\n"
                  "    n_total = len(sn.stars.x)\n\n"
                  "    stars_all = attach_epoch(sn, folder)\n"
                  "    stars_all.to_center()\n"
                  "    stars_all.to_center_velocity()\n\n"
                  "    bound_mask = stars_all.bound_indexes()\n",
                  "    _cf = _star_cache_file(label)   # [doga_run --star-cache]\n"
                  "    if os.path.exists(_cf):\n"
                  "        stars_all, bound_mask = _load_star_cache(_cf)\n"
                  "        n_total = len(stars_all.x)\n"
                  "        print(f\"    [doga_run --star-cache] stars from {_cf}\")\n"
                  "    else:\n"
                  "        sn = Reader.read_snapshot(folder, time=time)\n"
                  "        n_total = len(sn.stars.x)\n"
                  "        stars_all = attach_epoch(sn, folder)\n"
                  "        stars_all.to_center()\n"
                  "        stars_all.to_center_velocity()\n"
                  "        bound_mask = np.asarray(stars_all.bound_indexes(), bool)\n"
                  "        _save_star_cache(_cf, stars_all, bound_mask)\n"
                  "        stars_all, bound_mask = _load_star_cache(_cf)\n",
                  "star-cache stars")
    head = _patch(head, "photo = iso_grid.query(age_myr, mass)",
                  "photo = _cached_photo(_cf, np.asarray(stars.idx)[valid_mass], age_myr, mass, iso_grid)",
                  "star-cache photometry")
    return head + f"\n\nSTAR_CACHE_DIR = {d!r}\n" + STAR_CACHE_CODE


def apply_gas_frame(head):
    """Keep each star's simulation-frame position (gx, gy, gz) before Doga's to_center:
    nbody6SF's gas sphere sits at the simulation origin (KZ(31)=0, no c.m. shifts)."""
    if "stars.gx = " in head:
        return head
    return _patch(head, "    stars = snap.stars\n",
                  "    stars = snap.stars\n"
                  "    stars.gx = np.asarray(stars.x, float).copy()   # [doga_run] gas frame\n"
                  "    stars.gy = np.asarray(stars.y, float).copy()\n"
                  "    stars.gz = np.asarray(stars.z, float).copy()\n",
                  "gas frame")


def apply_gas_dust(head, proj="xy", core_pc=0.005, scale=1.0, rv=3.1):
    """Differential extinction by the run's residual gas (gas_dust.py): per-star A_V from the
    column of nbody6SF's power-law gas sphere between the star and the observer (+ line of
    sight of the projection), with the gas mass of that snapshot; CCM89 per band."""
    head = "import sys\n" + apply_gas_frame(head)
    ratios = {c: round(ccm89(l, rv), 4) for c, l in PIVOT_UM.items()}
    head = _patch(head, "    photo = iso_grid.query(age_myr, mass)\n",
                  "    photo = iso_grid.query(age_myr, mass)\n"
                  f"    sys.path.insert(0, {HERE!r})   # [doga_run --gas-dust]\n"
                  "    import gas_dust as _gd\n"
                  "    _gm = _gd.gas_model(folder, Reader)\n"
                  "    _avgas, _mgas = _gd.column_av((np.asarray(stars.gx)[valid_mass], "
                  "np.asarray(stars.gy)[valid_mass], np.asarray(stars.gz)[valid_mass]),\n"
                  f"                                  _gm, time, {proj!r}, {float(core_pc)}, {float(scale)})\n"
                  f"    for _c, _r in {ratios!r}.items():\n"
                  "        if _c in photo:\n"
                  "            photo[_c] = photo[_c] + _r * _avgas\n"
                  "    print(f\"    [doga_run --gas-dust] gas {_mgas:.0f} Msun ({_gm['src']}); A_V median \"\n"
                  "          f\"{np.median(_avgas) if len(_avgas) else 0:.2f}, >10 mag for \"\n"
                  "          f\"{np.mean(_avgas > 10) if len(_avgas) else 0:.0%} of stars\")\n",
                  "gas dust")
    return _patch(head,
                  "        hdul.append(fits.ImageHDU(data=img.astype(np.float32), header=hdr, name=band_name))",
                  "        hdr['GASDUST'] = (True, 'A_V from residual nbody6SF gas (gas_dust.py)')\n"
                  "        hdr['GASMASS'] = (_mgas, 'residual gas mass this snapshot [Msun]')\n"
                  "        hdr['GASAVMED'] = (float(np.median(_avgas)) if len(_avgas) else 0.0, 'median per-star A_V [mag]')\n"
                  f"        hdr['GASCORE'] = ({float(core_pc)}, 'core radius of the gas column [pc]')\n"
                  f"        hdr['GASSCALE'] = ({float(scale)}, 'dust scale factor (1 = smooth sphere)')\n"
                  "        hdr['GASSRC'] = (_gm['src'], 'gas history source')\n"
                  "        hdul.append(fits.ImageHDU(data=img.astype(np.float32), header=hdr, name=band_name))",
                  "gas dust header")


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


def link_whole_myr(src_work, fits_dir, ages):
    """Only the age grid changed: whole-Myr images are identical to the reproduction's,
    so link them (Doga's loop skips a FITS that exists)."""
    src_dir = os.path.join(os.path.abspath(no_standard(src_work)), "fits_images_spisea")
    if not os.path.isdir(src_dir) or os.path.abspath(src_dir) == os.path.abspath(fits_dir):
        return
    os.makedirs(fits_dir, exist_ok=True)
    whole = {f"_t{x}Myr_SPISEA.fits" for x in ages if isinstance(x, int)}
    n = 0
    for f in os.listdir(src_dir):
        if any(f.endswith(w) for w in whole) and not os.path.exists(os.path.join(fits_dir, f)):
            try:
                os.symlink(os.path.join(src_dir, f), os.path.join(fits_dir, f))
                n += 1
            except FileExistsError:   # another array task got there first
                pass
    print(f"[doga_run] linked {n} whole-Myr images from {src_dir}", flush=True)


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
    s = ap.add_argument_group("star selection and frame (image step)")
    s.add_argument("--all-stars", action="store_true",
                   help="every star, not only the bound ones (sets --fov 20 if not given)")
    s.add_argument("--fov", type=float, default=None,
                   help="fixed field of view in pc (default: Doga's adaptive box)")
    s.add_argument("--pm-cut", type=float, default=None,
                   help="proper-motion membership: keep stars within N robust sigma "
                        "of the bound stars' sky-plane velocity")
    s.add_argument("--pm-err", type=float, default=0.0,
                   help="Gaussian velocity error per axis before the cut, km/s "
                        "(0.2 mas/yr at 400 pc = 0.38 km/s)")
    s.add_argument("--field", default=None,
                   help="Galactic field-star CSV (field_from_trilegal.py) drawn over the frame")
    x = ap.add_argument_group("extinction (image step)")
    x.add_argument("--av", type=float, default=0.0, help="mean A_V of the cluster stars [mag]")
    x.add_argument("--av-sigma", type=float, default=0.0,
                   help="differential extinction: log-normal scatter of per-star A_V")
    x.add_argument("--rv", type=float, default=3.1, help="R_V for CCM89")
    x.add_argument("--gas-dust", action="store_true",
                   help="per-star A_V from the run's residual gas sphere (gas_dust.py)")
    x.add_argument("--gas-core", type=float, default=0.005, help="--gas-dust core radius [pc]")
    x.add_argument("--gas-dust-scale", type=float, default=1.0,
                   help="--gas-dust: dust scale (1 = smooth sphere; <1 for clumpy/cleared gas)")
    ap.add_argument("--star-cache", default=None,
                    help="image step: cache star tables and photometry per snapshot here "
                         "(e.g. /scratch/nyd2jp/clusterlight/star_cache); shared by variants, "
                         "outputs unchanged")
    t = ap.add_argument_group("ages (image step)")
    t.add_argument("--ages", default=None,
                   help="ages to render in Myr, e.g. 0.5:20:0.5 or 0.5:5:0.5,6:20:1 "
                        "(default Doga's 1-20 Myr in 1 Myr steps)")
    t.add_argument("--sev-name-fix", action="store_true",
                   help="per-star ages: match sev.83 on NAME (col 2), not the row index")
    t.add_argument("--birth-ages", action="store_true",
                   help="per-star ages from gradual.97 birth times (binaries included)")
    t.add_argument("--reuse-from", default="/scratch/nyd2jp/clusterlight/repro/",
                   help="with --ages and no other change: link this folder's whole-Myr "
                        "FITS instead of re-rendering them")
    ap.add_argument("--fit-bg", action="store_true",
                    help="fit step: EFF + constant background (use with --all-stars/--field)")
    ap.add_argument("--iso-from", default="/scratch/nyd2jp/clusterlight/repro/",
                    help="reuse this work folder's isochrone cache when --work has none")
    a = ap.parse_args(argv)
    if a.all_stars and not a.fov:
        a.fov = 20.0
    if a.field:
        a.field = os.path.abspath(no_standard(a.field))
        if not os.path.isfile(a.field):
            raise SystemExit(f"--field: no file {a.field}")
    work = os.path.join(os.path.abspath(a.work), "")
    os.makedirs(work, exist_ok=True)
    sel = a.all_stars or a.fov or a.pm_cut or a.field
    ages = parse_ages(a.ages) if a.ages else None
    method = (a.dark_remnants or a.proj != "xy" or a.wcs_cat or sel or a.sev_name_fix
              or a.birth_ages or a.av or a.gas_dust)
    ext = method or a.fit_bg or bool(ages)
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
        head = apply_selection(head, a.proj, a.all_stars, a.fov, a.pm_cut, a.pm_err, a.field)
        head = apply_extensions(head, a.dark_remnants, a.proj, a.wcs_cat)
        head = apply_age_source(head, a.sev_name_fix, a.birth_ages)
        head = apply_extinction(head, a.av, a.av_sigma, a.rv)
        if a.gas_dust:
            head = apply_gas_dust(head, a.proj, a.gas_core, a.gas_dust_scale, a.rv)
        head = apply_star_cache(head, a.star_cache and no_standard(a.star_cache),
                                "birth" if a.birth_ages else "sevname" if a.sev_name_fix else "doga")
        if ages:
            body = apply_ages_body(body)
        if ext:
            print(f"[doga_run] extensions: dark_remnants={a.dark_remnants} proj={a.proj} "
                  f"wcs_cat={a.wcs_cat} all_stars={a.all_stars} fov={a.fov} "
                  f"pm_cut={a.pm_cut} pm_err={a.pm_err} field={a.field} "
                  f"sev_name_fix={a.sev_name_fix} birth_ages={a.birth_ages} "
                  f"av={a.av} av_sigma={a.av_sigma} rv={a.rv} gas_dust={a.gas_dust} "
                  f"ages={ages if ages else 'Doga 1-20'}", flush=True)
    elif a.step in ("fit", "diag") and a.fit_bg:
        if a.step == "diag":
            raise SystemExit("--fit-bg is for the fit step only")
        head, body = apply_fit_background(head, body)
        print("[doga_run] fit: EFF + constant background", flush=True)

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
        if ages:
            ns["AGES_TO_RENDER"] = ages
            print(f"[doga_run] ages: {len(ages)} from {ages[0]} to {ages[-1]} Myr", flush=True)
            if not method and "--overwrite" not in rest:   # never write through a link
                link_whole_myr(a.reuse_from, ns["FITS_DIR"], ages)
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
