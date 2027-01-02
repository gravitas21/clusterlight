"""Checks that every clusterlight patch still applies to Doga's current scripts,
plus unit checks of the pieces that do arithmetic.

    python -m pytest -q tests/          or          python tests/test_clusterlight.py
Doga's repository: $DOGA, else ~/dogacassum/cassum26, else ~/Desktop/cac/dogacassum/cassum26.
It is only read (sources are compiled from text; no bytecode is written).
If her code changes, the failing test names the patch whose anchor moved.
"""
import itertools
import os
import sys

import numpy as np

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import doga_run as d  # noqa: E402

DOGA = next((p for p in (os.environ.get("DOGA"), os.path.expanduser("~/dogacassum/cassum26"),
                         os.path.expanduser("~/Desktop/cac/dogacassum/cassum26"))
             if p and os.path.isdir(p)), None)


def _src(step):
    assert DOGA, "Doga's repository not found; set DOGA=/path/to/cassum26"
    return d.split_main(open(os.path.join(DOGA, d.STEPS[step])).read())


def test_image_patches_every_combination():
    head, _ = _src("image")
    n = 0
    for (proj, al, fov, pm, fld, dr, wc, sv, ba, av, sc, gas) in itertools.product(
            d.PROJ_AXES, [0, 1], [None, 15.0], [None, 3.0], [None, "/x.csv"], [0, 1], [0, 1],
            [0, 1], [0, 1], [(0, 0), (1.0, 0.3)], [None, "/tmp/cache"], [0, 1]):
        h = d.apply_selection(head, proj, al, fov, pm, 0.4, fld)
        h = d.apply_extensions(h, dr, proj, wc)
        h = d.apply_age_source(h, sv, ba)
        h = d.apply_extinction(h, av[0], av[1], 3.1)
        if gas:
            h = d.apply_gas_dust(h, proj)
        h = d.apply_star_cache(h, sc)
        compile(h, "image", "exec")
        n += 1
    assert n == 3 * 2 ** 11


def test_image_body_age_labels():
    _, body = _src("image")
    b = d.apply_ages_body(body)
    compile(b, "image-body", "exec")
    assert "_t{age:g}Myr" in b


def test_fit_background_patch_recovers_profile():
    from scipy.optimize import curve_fit
    head, body = _src("fit")
    h, b = d.apply_fit_background(head, body)
    compile(b, "fit-body", "exec")
    ns = {"__name__": "t"}
    exec(compile(h.replace(d.DOGA_OUT, "/nonexistent/"), "fit", "exec"), ns)
    r = np.logspace(-1.3, 1, 15)
    true = (18.0, 0.4, 3.0, 24.0)
    mu = ns["eff_profile_mag"](r, *true) + np.random.default_rng(1).normal(0, 0.02, r.size)
    p0 = ns["FIT_P0"](mu.min(), np.median(r))
    p0 = [min(max(v, lo + 1e-6), hi - 1e-6) for v, lo, hi in zip(p0, *ns["FIT_BOUNDS"])]
    popt, _ = curve_fit(ns["eff_profile_mag"], r, mu, p0=p0, bounds=ns["FIT_BOUNDS"], maxfev=10000)
    assert abs(ns["eff_r_eff_pc"](popt[1], popt[2]) / ns["eff_r_eff_pc"](0.4, 3.0) - 1) < 0.03


def test_other_steps_compile():
    for step in ("center", "fit", "avg", "plot"):
        head, body = _src(step)
        compile(head, step, "exec")
        compile(body, step + "-body", "exec")


def test_parse_ages():
    assert d.parse_ages("0.5:2:0.5") == [0.5, 1, 1.5, 2]
    assert d.parse_ages("0.5:5:0.5,6:8:1")[-3:] == [6, 7, 8]
    for bad in ("0:5:1", "5:1:1", ""):
        try:
            d.parse_ages(bad)
        except SystemExit:
            continue
        raise AssertionError(f"accepted {bad!r}")


def test_ccm89_matches_published_hst_ratios():
    got = {c: d.ccm89(l) for c, l in d.PIVOT_UM.items()}
    for c, ref in {"m_hst_f814w": 0.59, "m_hst_f435w": 1.34, "m_hst_f275w": 2.0}.items():
        assert abs(got[c] - ref) < 0.05, (c, got[c])


def test_noise_matches_analytic_sigma():
    import add_noise as an
    from astropy.io import fits
    h = fits.Header()
    h["PIXSCALE"], h["DISTANCE"] = 0.003, 400.0
    img, hh = an.noisy_band(np.zeros((256, 256)), h, "R", 1000.0, 2, None, "keep",
                            np.random.default_rng(0))
    p = an.DET["R"]
    sig = np.sqrt((p["sky"] + p["dark"]) * hh["NATPIX"] * 1000 + 2 * hh["NATPIX"] * p["rn"] ** 2)
    assert abs(img.std() / (sig / hh["E_PER_F"]) - 1) < 0.02
    assert abs(img.mean()) < 0.01 * img.std()


def test_per_star_saturation_recovers_flux0_and_excess():
    import add_noise as an
    import pandas as pd
    rng = np.random.default_rng(5)
    n, f0 = 128, 3e-7
    st = pd.DataFrame(dict(px=rng.uniform(20, 108, 300), py=rng.uniform(20, 108, 300),
                           mag_R=rng.uniform(3, 20, 300)))
    psf, _ = an.doga_psf(n, 1.5)
    flux = f0 * 10 ** (-0.4 * (st.mag_R.to_numpy() - an.SPISEA_MAG0))
    img = an.render_like_doga(st.px.to_numpy(), st.py.to_numpy(), flux, n, psf)
    conv = an.electrons_per_flux("R") * 1000.0
    out, nsat, rec = an.star_saturation(img, st, "R", conv, 1.0, 2, "cap", psf)
    cap = an.DET["R"]["fw"] * 2 / an.DET["R"]["peak"]
    e = flux * conv
    assert abs(rec / f0 - 1) < 1e-6 and nsat == int((e > cap).sum()) > 0
    assert abs((img.sum() - out.sum()) / (np.clip(e - cap, 0, None).sum() / conv) - 1) < 1e-6


def test_block_bootstrap_keeps_views_together():
    import pandas as pd
    from boot import boot_stat
    rng = np.random.default_rng(6)
    v = rng.lognormal(0, 0.3, 20)
    rows = [dict(g="a", run=f"{i:02d}{p}", phys_run=f"{i:02d}", r_eff_pc=v[i], reliable=True)
            for i in range(20) for p in ("xy", "yz", "zx")]
    m = pd.DataFrame(rows)
    blk = boot_stat(m, "r_eff_pc_mean", ["g"]).iloc[0]
    one = boot_stat(m[m.run.str.endswith("xy")].drop(columns="phys_run"), "r_eff_pc_mean", ["g"]).iloc[0]
    naive = boot_stat(m.drop(columns="phys_run"), "r_eff_pc_mean", ["g"]).iloc[0]
    w = lambda b: b.hi - b.lo
    assert abs(w(blk) / w(one) - 1) < 0.35 and w(naive) < 0.75 * w(blk)


def _toy_gas():
    return dict(k=1.5, ap_pc=1.2, mstar=1500.0, tstar=0.27, src="toy",
                t_myr=np.array([0.0, 6.0]), mgas=np.array([3000.0, 0.0]))


def test_gas_column_closed_form_matches_quadrature():
    import gas_dust as gd
    from scipy.integrate import quad
    m, rng = _toy_gas(), np.random.default_rng(7)
    pos = rng.uniform(-1.0, 1.0, (3, 25))
    av, mg = gd.column_av(pos, m, 1.0, core_pc=0.005)
    ap, k = m["ap_pc"], m["k"]
    rho0 = mg / (4 * np.pi * ap ** 3 * gd._shape_integral(k, 0.005 / ap))
    for i in range(25):
        R2 = pos[0, i] ** 2 + pos[1, i] ** 2
        if R2 >= ap ** 2:
            assert av[i] == 0
            continue
        zm = np.sqrt(ap ** 2 - R2)
        z0 = min(max(pos[2, i], -zm), zm)
        ref = quad(lambda s: rho0 * ((R2 + s * s + 0.005 ** 2) / ap ** 2) ** (-k / 2), z0, zm,
                   limit=400, points=[0] if z0 < 0 else None)[0] * gd.MSUN_PC2_TO_G_CM2 * gd.AV_PER_G_CM2
        assert (av[i] == 0) if ref == 0 else abs(av[i] / ref - 1) < 1e-6   # in front of the gas: 0


def test_gas_column_conserves_mass_and_follows_depletion():
    import gas_dust as gd
    m = _toy_gas()
    ap, n = m["ap_pc"], 800
    xs = (np.arange(n) + 0.5) / n * 2 * ap - ap
    X, Y = np.meshgrid(xs, xs)
    for t, mexp in ((0.0, 3000.0), (3.0, 1500.0), (6.5, 0.0)):
        av, mg = gd.column_av((X.ravel(), Y.ravel(), np.full(X.size, -10 * ap)), m, t)
        mass = (av / gd.AV_PER_G_CM2 / gd.MSUN_PC2_TO_G_CM2).sum() * (2 * ap / n) ** 2
        assert abs(mg - mexp) < 1e-9 and abs(mass - mexp) < 0.01 * max(mexp, 1)


def test_bootstrap_band_brackets_median():
    import pandas as pd
    from boot import boot_stat
    rng = np.random.default_rng(3)
    m = pd.DataFrame(dict(g=np.repeat(["a", "b"], 20), run=np.tile(np.arange(20), 2),
                          r_eff_pc=rng.lognormal(0, 0.3, 40), reliable=True))
    b = boot_stat(m, "r_eff_pc_median", ["g"]).set_index("g")
    med = m.groupby("g").r_eff_pc.median()
    assert ((b.lo <= med) & (med <= b.hi)).all() and (b.n == 20).all()


def test_half_mass_radius_of_uniform_disc():
    from half_mass import half_radius
    rng = np.random.default_rng(4)
    r = np.sqrt(rng.uniform(0, 1, 200000))          # uniform disc of radius 1
    assert abs(half_radius(r, np.ones_like(r)) - 1 / np.sqrt(2)) < 0.005


def test_star_count_radius_of_uniform_disc_with_field_and_offset():
    from half_mass import number_radius
    rng = np.random.default_rng(5)
    n = 200000
    r, th = np.sqrt(rng.uniform(0, 1, n)), rng.uniform(0, 2 * np.pi, n)
    p = np.c_[r * np.cos(th), r * np.sin(th)] + [3.0, -2.0]      # disc of radius 1, off-centre
    assert abs(number_radius(p) - 1 / np.sqrt(2)) < 0.01          # median distance, centre found
    assert abs(number_radius(p, field=0.5) - 0.5 / np.sqrt(2)) < 0.01   # only stars inside the field


def test_emergence_fractions_and_time():
    from emergence import emergence_time, seen_fractions
    f = seen_fractions([0.5, 1.2, 2.0, 6.0])       # A/A_V = 0.2 / 0.6 / 1.0
    assert f == {"f160": 0.75, "f814": 0.5, "f555": 0.25}     # A_V = 6 is 1.2 mag in F160W
    t = np.array([0, 1, 2, 3, 4.0])
    assert abs(emergence_time(t, [0, 0.2, 0.5, 1.0, 1.0], 0.99) - 2.98) < 1e-9
    assert np.isnan(emergence_time(t, [0, 0.1, 0.2, 0.3, 0.4]))
    assert emergence_time(t, [0, 0.6, 0.4, 0.7, 1.0], 0.5) < 1.0    # running maximum: dips ignored


def test_observed_cluster_tables():
    from plot_obs_sizes import load_obs
    bg, ku = load_obs()
    assert len(bg) == 5105 and (bg.r_eff_pc > 0).all() and bg.age_myr.max() > 100
    young = bg[(bg.age_myr >= 1) & (bg.age_myr <= 10)]
    assert 1300 < len(young) < 1600
    assert len(ku) == 17 and abs(ku.r_hm_pc.min() - 0.708) < 0.01
    onc = ku.iloc[(ku.r_hm_pc - 0.9).abs().argmin()]                # adopted 0.9 pc in the paper
    assert abs(onc.r_hm_pc - 0.9) < 0.02 and 3000 < onc.Mcl < 5000


def test_emergence_summary_keeps_hidden_runs_as_late():
    import pandas as pd
    from emergence import summarise
    t = np.arange(1, 11.0)
    rows = [dict(mcl=3000, sigma="sigma0p1", eps_ff="sfe_ff001", run=r, age_myr=a, m_stars=1.0,
                 star_age_median=a / 2, f555=min(1.0, a / k)) for r, k in (("01", 4), ("02", 50)) for a in t]
    s = summarise(pd.DataFrame(rows)).set_index("run")
    assert abs(s.t99_f555["01"] - 3.96) < 1e-9 and not s.hidden["01"]
    assert np.isinf(s.t99_f555["02"]) and s.hidden["02"] and s.t_end["02"] == 10 and s.star_age_end["02"] == 5
    assert np.isinf(s.t99_f555.median())             # a hidden run counts as late, not dropped


if __name__ == "__main__":
    fails = 0
    for name, f in sorted(globals().items()):
        if name.startswith("test_") and callable(f):
            try:
                f()
                print("ok  ", name)
            except Exception as e:      # noqa: BLE001
                fails += 1
                print("FAIL", name, "--", type(e).__name__, e)
    print(f"{fails} failed" if fails else "all passed")
    sys.exit(1 if fails else 0)


def test_cmd_spreads_on_known_bins():
    """Quartile-tail = top-quartile mean - bottom-quartile mean; IQR = P75 - P25; clipping drops a far outlier."""
    import cmd_spread as cs
    rng = np.random.default_rng(0)
    c = np.repeat(cs.EDGES[:-1] + 0.1, 400)
    m = np.tile(np.linspace(0, 1, 400), 6)                     # uniform 0..1 in every bin
    assert abs(cs.spread_qt(c, m) - 0.75) < 0.01                # 0.875 - 0.125
    assert abs(cs.spread_iqr(c, m) - 0.5) < 0.01
    m2 = m.copy(); m2[::400] = 50.0                              # one huge outlier per bin
    assert cs.spread_qt(c, m2) > 0.8 and abs(cs.spread_clip(c, m2) - cs.spread_qt(c, m)) < 0.02
    assert np.isnan(cs.spread_qt(c[:10], m[:10]))               # too few stars per bin
    f5, f8, keep = cs.merge_close(np.array([0, 1e-3, 5.0]), np.zeros(3), np.ones(3), np.ones(3))  # 206 au pair + loner
    assert keep.sum() == 2 and f5[keep].max() == 2.0
