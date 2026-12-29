#!/usr/bin/env python
"""Detector and noise model for Doga's noiseless SPISEA images (post-processing).

    python add_noise.py --src WORK_IN --work WORK_OUT [--exptime 1000] [--nexp 2]
        [--distance PC] [--saturation cap|keep] [--param UV.sky=0.001 ...] [--only GLOB]

Reads WORK_IN/fits_images_spisea/*_SPISEA.fits and writes the same files, with
noise, to WORK_OUT/fits_images_spisea/, so Doga's centre/fit/avg/plot steps run
on WORK_OUT unchanged (submit_all.sh with SKIP_ISO=1 and ONLY_AFTER_IMAGE=1).

Pixel values: Doga's flux = SPISEA flux0 * 10^(-0.4 (m - mag0)), and SPISEA's
flux0 is the band-integrated Vega flux, int F_lambda T dlambda over the full HST
system throughput T. So a pixel holds erg/s/cm^2 through the system, and
    electrons/s = flux * A_HST * lambda_pivot / (h c)
(Vega then gives ACS F814W ZP ~25.4, close to STScI's 25.5; the pivot
approximation is good to a few per cent for these filters).

Per Doga pixel, which spans n_nat = (PIXSCALE / native pixel in pc)^2 detector
pixels at the given distance, over nexp exposures of exptime/nexp each:
    counts = signal + sky + dark  (Poisson)  + read noise N(0, sqrt(nexp n_nat) RN)
then sky and dark are subtracted, as in a reduced image, and the result goes back
to Doga's flux units. Cosmic rays are assumed rejected; CTE and bleeding ignored.
Saturation per star (default when the image has a --wcs-cat catalogue): each
star's electrons follow from its catalogue magnitude, with SPISEA's flux0 recovered
from the clean image (Doga renormalises it to the summed flux of the stars in the
frame); a star saturates when counts x PEAK / nexp exceed the full well. 'cap'
removes its excess light, rendered with Doga's PSF (synthetic_cluster, else a
Gaussian; header PSFSRC). Headers NSATSTAR, FLUX0, SATMETH=star.
Saturation per pixel (no catalogue): a Doga pixel whose brightest detector pixel would exceed the full
well in one exposure (counts x PEAK / nexp, i.e. one star dominates the Doga
pixel) is counted in NSATPIX. 'keep' (default) leaves its value, as for photometry
recovered from short exposures; 'cap' caps it at the full-well level, as for a
saturated star without bleed recovery. 'cap' is crude: a star whose light spans
several Doga pixels is capped in each. At 400 pc nearly every star saturates in
long exposures (brighter than ~18 mag in F814W at 1000 s), so 'cap' then decides
the profile; per-star saturation from the --wcs-cat catalogue would be better.

--distance moves the cluster: flux x (DISTANCE_hdr / d)^2 and native pixels of
d x scale; when a Doga pixel would be smaller than a detector pixel the image is
block-summed by the smallest power of 2 that makes it at least one (PIXSCALE and
the grid change, BOXSIZE does not). Doga's PSF is not rescaled with distance.

Detector numbers are approximate handbook values (ACS/WFC and WFC3/UVIS
instrument handbooks; average zodiacal sky); override with --param BAND.key=value.
"""
import argparse
import fnmatch
import os
import zlib

import numpy as np
from astropy.io import fits

H_C = 6.62607015e-27 * 2.99792458e10        # erg cm
A_HST = 45239.0                             # cm^2, 2.4 m with obscuration
ARCSEC_RAD = np.pi / 180 / 3600
DET = {   # band: camera, filter, scale ["/pix], pivot [A], sky & dark [e-/s/pix], RN [e-], full well [e-],
          # PEAK = fraction of a star's light in its brightest pixel
    "R":  dict(cam="ACS/WFC", filt="F814W", scale=0.05, pivot=8045.0, sky=0.09, dark=0.01,
               rn=4.0, fw=80000.0, peak=0.16),
    "B":  dict(cam="ACS/WFC", filt="F435W", scale=0.05, pivot=4330.0, sky=0.03, dark=0.01,
               rn=4.0, fw=80000.0, peak=0.22),
    "UV": dict(cam="WFC3/UVIS", filt="F275W", scale=0.04, pivot=2710.0, sky=0.0006, dark=0.002,
               rn=3.1, fw=63000.0, peak=0.18),
    "V":  dict(cam="WFC3/UVIS", filt="F555W", scale=0.04, pivot=5308.0, sky=0.06, dark=0.002,
               rn=3.1, fw=63000.0, peak=0.20),
}


def electrons_per_flux(band):
    return A_HST * DET[band]["pivot"] * 1e-8 / H_C


def rebin_factor(pix_pc, native_pc, n):
    k = 1
    while pix_pc * k < native_pc and n % (2 * k) == 0:
        k *= 2
    return k


def block_sum(img, k):
    if k == 1:
        return img
    n = img.shape[0] // k
    return img[:n * k, :n * k].reshape(n, k, n, k).sum(axis=(1, 3))


SPISEA_MAG0 = 0.03     # SPISEA's Vega magnitude zero point (synthetic.get_filter_info)


def doga_psf(n, sigma_pix):
    """Doga's PSF kernel (render_bands: select_psf('HST', grid_size=2n, **hubble_psf_scale(1.0)))
    when synthetic_cluster imports, else a unit Gaussian of sigma_pix pixels."""
    try:
        from synthetic_cluster.instrument.psf import select_psf, hubble_psf_scale
        return select_psf("HST", grid_size=2 * n, **hubble_psf_scale(1.0)), "synthetic_cluster HST"
    except Exception:
        yy, xx = np.mgrid[-n:n, -n:n]
        g = np.exp(-(xx ** 2 + yy ** 2) / (2 * sigma_pix ** 2))
        return g / g.sum(), f"gaussian sigma={sigma_pix} pix (synthetic_cluster not importable)"


def render_like_doga(px, py, flux, n, psf):
    """Delta sources at catalogue pixels, convolved as in Doga's render_bands."""
    from scipy.signal import fftconvolve
    ix, iy = np.floor(px - 0.5).astype(int), np.floor(py - 0.5).astype(int)
    ok = (ix >= 0) & (ix < n) & (iy >= 0) & (iy < n)
    g = np.zeros((n, n))
    np.add.at(g, (iy[ok], ix[ok]), flux[ok])
    pad = np.pad(g, ((n, n), (n, n)))
    c = fftconvolve(pad, psf, mode="same")[n:-n, n:-n]
    return c * (g.sum() / c.sum()) if c.sum() > 0 else c


def star_saturation(img, stars, band, conv, scale, nexp, saturation, psf):
    """Per-star saturation from the --wcs-cat catalogue. flux0 is recovered from the
    clean image itself (Doga renormalises it to the summed flux of the stars in the frame).
    Returns (image with the excess light of saturated stars removed if 'cap', n saturated)."""
    p = DET[band]
    n = img.shape[0]
    m = stars["mag_" + band].to_numpy(float)
    px, py = stars.px.to_numpy(float), stars.py.to_numpy(float)
    inside = np.isfinite(m) & (px >= 0.5) & (px < n + 0.5) & (py >= 0.5) & (py < n + 0.5)
    rel = np.where(inside, 10 ** (-0.4 * (np.where(np.isfinite(m), m, 99) - SPISEA_MAG0)), 0.0)
    flux0 = float(np.clip(img, 0, None).sum()) / rel.sum() if rel.sum() > 0 else 0.0
    e = rel * flux0 * scale * conv                              # electrons per star
    cap = p["fw"] * nexp / p["peak"]
    sat = e > cap
    if saturation == "cap" and sat.any():
        excess = np.where(sat, (e - cap) / conv / scale, 0.0)     # back to Doga flux units
        img = img - render_like_doga(px[sat], py[sat], excess[sat], n, psf)
    return img, int(sat.sum()), flux0


def noisy_band(img, hdr, band, exptime, nexp, distance, saturation, rng, stars=None, psf=None):
    p = DET[band]
    d_hdr = float(hdr.get("DISTANCE", 400.0))
    d = distance or d_hdr
    pix_pc = float(hdr["PIXSCALE"])
    native_pc = d * p["scale"] * ARCSEC_RAD
    conv = electrons_per_flux(band) * exptime                  # flux -> electrons
    scale = (d_hdr / d) ** 2
    img = img.astype(float)
    nsatstar = flux0 = None
    if stars is not None and "mag_" + band in stars:
        img, nsatstar, flux0 = star_saturation(img, stars, band, conv, scale, nexp, saturation, psf)
    k = rebin_factor(pix_pc, native_pc, img.shape[0])
    sig = block_sum(np.clip(img, 0, None), k) * scale
    pix_pc *= k
    n_nat = (pix_pc / native_pc) ** 2
    s = sig * conv
    cap = p["fw"] * nexp / p["peak"]
    sat = s > cap
    if saturation == "cap" and nsatstar is None:
        s = np.where(sat, cap, s)
    bg = (p["sky"] + p["dark"]) * n_nat * exptime
    counts = rng.poisson(s + bg).astype(float)
    counts += rng.normal(0.0, np.sqrt(nexp * n_nat) * p["rn"], counts.shape)
    out = (counts - bg) / conv
    h = hdr.copy()
    h["PIXSCALE"] = (pix_pc, "Pixel scale [pc/pixel] (after rebinning)")
    h["NOISE"] = (True, "add_noise.py detector model")
    h["CAMERA"] = (f"{p['cam']} {p['filt']}", "detector model")
    h["EXPTIME"] = (exptime, "total exposure [s]")
    h["NEXP"] = (nexp, "exposures (read noise per exposure)")
    h["DISTNOIS"] = (d, "distance used for the noise model [pc]")
    h["REBIN"] = (k, "block-sum factor applied to Doga's grid")
    h["NATPIX"] = (n_nat, "detector pixels per image pixel")
    h["SKYE"] = (bg, "sky+dark electrons per image pixel (subtracted)")
    h["E_PER_F"] = (conv, "electrons per unit of Doga flux")
    h["NSATPIX"] = (int(sat.sum()), f"pixels over full well ({saturation})")
    h["SATMODE"] = (saturation, "cap: capped at full well; keep: flagged only")
    h["SATMETH"] = ("star" if nsatstar is not None else "pixel", "saturation per catalogue star or per pixel")
    if nsatstar is not None:
        h["NSATSTAR"] = (nsatstar, "catalogue stars over full well")
        h["FLUX0"] = (flux0, "SPISEA flux0 recovered from image + catalogue")
    return out.astype(np.float32), h


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", default="/scratch/nyd2jp/clusterlight/repro/")
    ap.add_argument("--work", required=True)
    ap.add_argument("--exptime", type=float, default=1000.0, help="total exposure per band [s]")
    ap.add_argument("--nexp", type=int, default=2)
    ap.add_argument("--distance", type=float, default=None, help="pc (default: the header's)")
    ap.add_argument("--saturation", choices=["keep", "cap"], default="keep",
                    help="keep (default): flag only; cap: cap at the full well (crude, see doc)")
    ap.add_argument("--param", nargs="*", default=[], help="override, e.g. UV.sky=0.001 R.rn=3.5")
    ap.add_argument("--catalog", choices=["auto", "off"], default="auto",
                    help="auto: per-star saturation from <label>_stars.csv.gz (doga_run --wcs-cat) "
                         "when it exists; off: per-pixel")
    ap.add_argument("--psf-sigma-pix", type=float, default=1.5,
                    help="Gaussian PSF for removing saturated light when synthetic_cluster is missing")
    ap.add_argument("--only", default="*", help="glob on file names, e.g. 'M3000_*_t10Myr_*'")
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    for path in (a.src, a.work):
        if os.path.realpath(path).startswith("/standard"):
            raise SystemExit("refusing /standard (Rivanna rule)")
    src = os.path.join(os.path.abspath(a.src), "fits_images_spisea")
    dst = os.path.join(os.path.abspath(a.work), "fits_images_spisea")
    repro = os.path.abspath("/scratch/nyd2jp/clusterlight/repro/fits_images_spisea")
    if os.path.abspath(dst) in (os.path.abspath(src), repro):
        raise SystemExit("--work must be a new folder, not the source or the reproduction")
    for kv in a.param:
        key, val = kv.split("=")
        band, name = key.split(".")
        if band not in DET or name not in DET[band]:
            raise SystemExit(f"--param {kv}: unknown band or key")
        DET[band][name] = float(val)
    os.makedirs(dst, exist_ok=True)
    files = sorted(f for f in os.listdir(src) if f.endswith("_SPISEA.fits") and fnmatch.fnmatch(f, a.only))
    files = files[a.shard_index::a.n_shards]
    if a.distance:
        p = DET["R"]
        print(f"add_noise: at {a.distance:.3g} pc an ACS pixel is "
              f"{a.distance * p['scale'] * ARCSEC_RAD:.3g} pc; images coarser than 64 pixels "
              "across leave Doga's fit too few radial bins", flush=True)
    print(f"add_noise: {len(files)} images {src} -> {dst}; exptime {a.exptime}s in {a.nexp}, "
          f"distance {a.distance or 'header'}, saturation {a.saturation}", flush=True)
    nsat, ndone = {}, 0
    for f in files:
        out = os.path.join(dst, f)
        if os.path.exists(out) and not a.overwrite:
            continue
        rng = np.random.default_rng(zlib.crc32(f.encode()))       # reproducible per image
        stars, psf, psf_src = None, None, None
        cat = os.path.join(src, f.replace("_SPISEA.fits", "_stars.csv.gz"))
        if a.catalog == "auto" and os.path.exists(cat):
            import pandas as pd
            stars = pd.read_csv(cat)
            with fits.open(os.path.join(src, f)) as _h:
                psf, psf_src = doga_psf(_h[1].data.shape[0], a.psf_sigma_pix)
        with fits.open(os.path.join(src, f)) as hdul:
            new = [fits.PrimaryHDU(header=hdul[0].header)]
            for hdu in hdul[1:]:
                band = hdu.name
                if band not in DET:
                    print(f"  {f}: band {band} has no detector model, copied without noise")
                    new.append(hdu.copy())
                    continue
                img, h = noisy_band(hdu.data, hdu.header, band, a.exptime, a.nexp,
                                    a.distance, a.saturation, rng, stars, psf)
                if psf_src and stars is not None:
                    h["PSFSRC"] = (psf_src[:60], "PSF used to remove saturated light")
                nsat[band] = nsat.get(band, 0) + (h["NSATPIX"] > 0)
                new.append(fits.ImageHDU(data=img, header=h, name=band))
        fits.HDUList(new).writeto(out + ".tmp", overwrite=True)
        os.replace(out + ".tmp", out)
        ndone += 1
    print(f"add_noise: wrote {ndone}; images with saturated pixels per band: {nsat}", flush=True)


if __name__ == "__main__":
    main()
