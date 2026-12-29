# clusterlight

Synthetic images and light profiles of nbody6SF clusters: runs Doga Tamel's
cassum26 SPISEA pipeline unmodified on our runs, plus opt-in extensions.
(Formerly `doga_repro`; outputs from before the rename live in /scratch/nyd2jp/doga_repro
until moved with `mv /scratch/nyd2jp/doga_repro /scratch/nyd2jp/clusterlight/repro`.)

## Reproducing Doga Tamel's SPISEA R_eff figures on our runs

Doga's code (github.com/dogatamel/dogacassum, `cassum26/dt_*.py`) is run
**unmodified**: `doga_run.py` reads each script as text, swaps
`/storage1/users/dtamel/cassum26/` for `/scratch/nyd2jp/clusterlight/repro/`, replaces
`MASS_CONFIGS` with the run folders found under `/scratch/nyd2jp/multiples/`
and execs it. Nothing is ever written inside Doga's repository.

Pipeline: iso (SPISEA grid, F814W/F435W/F275W at 400 pc) -> image (bound stars,
1024^2, HST PSF) -> center -> fit (EFF, clipped mean) -> merge shards -> avg
(median over runs) -> plot (Doga's cross-mass figures) -> sweep
(`plot_eff_sweep.py`: R_eff vs age by eps_ff, the AAS slide 11 figure, not in
Doga's repo).

## One-time setup on Rivanna
nbody6tools builds with `numpy.distutils`, so it needs Python <= 3.11 and numpy < 2.
The current SPISEA release wants Python >= 3.11, so instead we use the pure-Python
SPISEA copy from astr-leo, which matches our local model grids (grid 1.1). Doga's
isochrones are solar metallicity (MIST v1.2 `z014`), so only that grid folder is copied.
```bash
# from astr-leo (about 2.6 GB in total)
S=~/Documents/projects/synthetichr
scp -r ~/Desktop/cac/scripts/clusterlight rivanna:~/clusterlight
ssh rivanna 'mkdir -p ~/SPISEA_local ~/spisea_data/cdbs ~/spisea_data/models/evolution'
rsync -a --exclude=__pycache__ $S/SPISEA/spisea/ rivanna:~/SPISEA_local/spisea/
rsync -a --exclude=grid/phoenix/ $S/cdbs/ rivanna:~/spisea_data/cdbs/
rsync -aR $S/evolution/./grid_version.txt $S/evolution/./MISTv1/v1.2/iso/z014 rivanna:~/spisea_data/models/evolution/
# on Rivanna
git clone https://github.com/dogatamel/dogacassum ~/dogacassum   # read only, never edit
module load miniforge gcc
conda create -y -n doga python=3.10 "numpy<2" scipy "astropy=5.3" pandas matplotlib natsort   # astropy 6 breaks the 2023 SPISEA copy
cp ~/clusterlight/env.sh.example ~/clusterlight/env.sh
source ~/clusterlight/env.sh          # always this, never a bare `module load` inside (doga)
which python                        # must be ~/.conda/envs/doga/bin/python
python -m pip install "setuptools<60" wheel setuptools_scm h5py tqdm
python -m pip install --no-build-isolation "numpy<2" pysynphot git+https://github.com/juanfariaso/synthetic_cluster git+https://github.com/juanfariaso/nbody6tools
source ~/clusterlight/env.sh && python ~/clusterlight/check_env.py
```

## Run (after the copy to /scratch/nyd2jp/multiples finishes)
```bash
source ~/clusterlight/env.sh
python ~/clusterlight/check_env.py                    # all ok + run counts per set/eps/sigma
python ~/clusterlight/make_tasks.py > ~/clusterlight/tasks_image.txt
bash ~/clusterlight/submit_all.sh                     # chain of jobs, logs in /scratch/nyd2jp/clusterlight/logs
```
Restrict with e.g. `make_tasks.py --sets 3000 --eps sfe_ff003` for a quick test.
Outputs: `fits_images_spisea/`, `centers_lum_spisea_cassum26.csv`,
`master_params_spisea_cassum26[_avg].csv`, `plots_spisea[_png]/`, `plots_sweep/`.

## Known differences from Doga's figures
- M300 sigma = 1.0: ours is M300/sigma1p0/fiducial; Doga used a separate `M300_high_density` set, which may or may not be the same runs.
- M300 here = plain (fixed-SE) `sfe_ff{}`; `_sebug` folders are never picked up.
- M30000 runs used the old (SE-bug) code.
- Image step's V band is skipped (no F555W grid; Doga's code allows that).

## Extensions (ours, opt-in; Doga's method stays the default)
Image-step options of `doga_run.py`, applied as checked text patches when her
script is run: if her code changes so that an anchor no longer occurs exactly
once, the run stops instead of silently skipping the patch. Her files are never written.
- `--dark-remnants`: WD/NS/BH (kstar >= 10) give no light; this is the TODO in her own code
  (matters for M30000 black holes).
- `--proj yz|zx`: project along x or y instead of z. Centring and the bound cut stay 3-D.
- `--wcs-cat`: FITS gets a sky WCS (tangent plane at an arbitrary RA=Dec=0, +x maps to -RA)
  plus a pc WCS 'A', and each image gets `<label>_stars.csv.gz` (x, y, pixel, mass, age, kstar, mags).
  A `PROJ`/`DARKREM` header card is added whenever any extension is on.

Extensions must write to their own `WORK`; the isochrone cache is symlinked from
the reproduction, so use `SKIP_ISO=1`. Bound-star selection is unchanged.
```bash
source ~/clusterlight/env.sh
python ~/clusterlight/make_tasks.py > ~/clusterlight/tasks_image.txt
WORK=/scratch/nyd2jp/clusterlight/ext_xy      EXT="--dark-remnants --wcs-cat"           SKIP_ISO=1 bash ~/clusterlight/submit_all.sh
WORK=/scratch/nyd2jp/clusterlight/proj_yz EXT="--dark-remnants --wcs-cat --proj yz" SKIP_ISO=1 bash ~/clusterlight/submit_all.sh
WORK=/scratch/nyd2jp/clusterlight/proj_zx EXT="--dark-remnants --wcs-cat --proj zx" SKIP_ISO=1 bash ~/clusterlight/submit_all.sh
```
Colour gradients (`plot_color_gradients.py`, run as the last `color` step of the chain,
or alone with `ONLY_COLOR=1`): `ratio` = R_eff(F275W)/R_eff(F814W) and
R_eff(F435W)/R_eff(F814W) vs age; `profile` = radial Delta(F275W - F814W) and
Delta(F435W - F814W) relative to the innermost annulus, median over runs. Output: `WORK/plots_color/`.

Comparing variants: `compare_variants.py --mcl 3000 --sigma sigma0p1 --variants
"Doga (xy)=/scratch/nyd2jp/clusterlight/repro" "dark remnants=/scratch/nyd2jp/clusterlight/ext_xy"
"yz=/scratch/nyd2jp/clusterlight/proj_yz" "zx=/scratch/nyd2jp/clusterlight/proj_zx"`.
It overlays R_eff vs age per eps_ff and prints the median spread between variants,
which for the three projections is the orientation scatter.

## Per-star ages (investigation, 2026-12-28)
`check_ages.py RUN_DIR ...` compares, per snapshot, Doga's per-star ages with the
birth log `gradual.97` (a SINGLE/BINARY line for every star born after t=0, NAME
unique; stars without a line are present at t=0). Findings on a local M3000,
Sigma_cloud 0.1, eps_ff 0.03 run:
- `sev.83` rows are `TTOT I NAME KW ...`. Doga's `extract_star_data(..., names_column=1)`
  matches on the array index `I`, not `NAME`: masses agree with conf.3 for 260/802
  stars that way vs 802/802 on column 2. Most single-star epochs go to the wrong stars
  (median age error 0.6-1.7 Myr).
- With column 2, sev epochs equal the gradual.97 birth times for single stars
  (99.4% within 0.1 Myr at 10 Myr).
- Binary members (~55% of stars) are not in sev.83 and get the snapshot age:
  at 10 Myr they are given 10 Myr while their median true age is 7 Myr.
- gradual.97 covers every star, binaries included, so the planned `--birth-ages`
  option reads birth times from it.
- Locally no star hits Doga's "physically impossible age" fallback, but on Rivanna
  (M3000new) about half did; run check_ages.py there to see why.

## Bound vs all stars, membership and field stars (opt-in)
Doga's default renders only snowballing-bound stars in an adaptive box. The
options below build the observer's view instead; each writes to its own `WORK`.

| option | what it does |
|---|---|
| `--all-stars` | every star in the snapshot, bound or not (sets `--fov 20` unless given) |
| `--fov PC` | fixed field of view in pc instead of 2 x 1.15 x r(99% bound mass) |
| `--pm-cut N [--pm-err KMS]` | Gaia-like proper-motion membership: keep stars whose sky-plane velocity is within N robust sigma of the bound stars', after Gaussian errors (0.2 mas/yr at 400 pc = 0.38 km/s) |
| `--field CSV` | Galactic field stars drawn at their sky density over the frame (CSV from `field_from_trilegal.py`) |
| `FIT_EXT="--fit-bg"` | fit step: EFF + constant background `mu_bg`, the usual treatment of field contamination; R_eff from the EFF part only |

FITS headers record `ALLSTARS`, `FOVFIX`, `PMCUT`, `PMERR`, `NFIELD`.
`plot_bound_fraction.py` (the `bound` step, or `ONLY_BOUND=1`) plots NBOUND/NTOTAL vs age
from the headers, and NSTARS/NTOTAL for selection variants; it works on the reproduction too.

```bash
source ~/clusterlight/env.sh
python ~/clusterlight/make_tasks.py --sets 3000 > ~/clusterlight/tasks_image.txt
C=/scratch/nyd2jp/clusterlight
WORK=$C/allstars  EXT="--all-stars --fov 20"                    FIT_EXT="--fit-bg" SKIP_ISO=1 bash ~/clusterlight/submit_all.sh
WORK=$C/pm3       EXT="--all-stars --fov 20 --pm-cut 3 --pm-err 0.4" FIT_EXT="--fit-bg" SKIP_ISO=1 bash ~/clusterlight/submit_all.sh
WORK=$C/field     EXT="--all-stars --fov 20 --field $HOME/clusterlight/field_l209_b-19.csv" FIT_EXT="--fit-bg" SKIP_ISO=1 bash ~/clusterlight/submit_all.sh
ONLY_BOUND=1 bash ~/clusterlight/submit_all.sh          # bound fraction of the reproduction
```
Field catalogue: query TRILEGAL (photometric system HST/WFC3 UVIS) at the chosen
line of sight over >= the frame area (20 pc at 400 pc = 8.2 deg^2), then
`python field_from_trilegal.py out.dat --area 8.2 -o field_l209_b-19.csv`.
Tested locally on a mock cluster (70% bound, fast escapers): all 128 option
combinations patch and compile; EFF+background recovers R_eff to 1% on a synthetic profile.

## Ages: finer grid and per-star age source (opt-in)
| option | what it does |
|---|---|
| `--ages SPEC` | ages to render in Myr: `0.5:20:0.5`, `0.5:5:0.5,6:20:1` or `1,2,3.5` (default Doga's 1-20). Labels become `t0.5Myr`; whole Myr keep Doga's `t1Myr`. The nearest snapshot is used (every 0.054 Myr in the local run). With no other method change, whole-Myr images are linked from `--reuse-from` (default the reproduction), so only the new ages are rendered |
| `--sev-name-fix` | per-star ages: match sev.83 rows on NAME (column 2) instead of the row index (column 1) |
| `--birth-ages` | per-star ages from the gradual.97 birth line, binary members included; stars with no line were present at t=0. Ignores BSE rejuvenation of merger products |

Header tag `AGESRC` = `sevname` or `birth`. With `--fov` the log reads "Fixed box" and the BOXSIZE comment says fixed.

Local check (M3000 Sigma0.1 eps0.03, real Reader; true age = t - gradual.97 birth):

| t (Myr) | Doga: median error, within 0.1 Myr | --sev-name-fix | --birth-ages |
|---|---|---|---|
| 0.5 | 0.00, 82% | 0.00, 82% | 0.00, 100% |
| 1.5 | 0.37, 39% | 0.00, 56% | 0.00, 100% |
| 3 | 0.88, 29% | 0.03, 52% | 0.00, 100% |
| 10 | 1.65, 24% | 0.52, 48% | 0.00, 100% |

```bash
C=/scratch/nyd2jp/clusterlight
WORK=$C/ages_half EXT="--ages 0.5:20:0.5"                        SKIP_ISO=1 bash ~/clusterlight/submit_all.sh
WORK=$C/sevname   EXT="--sev-name-fix"                           SKIP_ISO=1 bash ~/clusterlight/submit_all.sh
WORK=$C/birth     EXT="--birth-ages --ages 0.5:20:0.5"           SKIP_ISO=1 bash ~/clusterlight/submit_all.sh
```

## Detector and noise (post-processing, opt-in)
`add_noise.py` turns noiseless images into HST-like ones in a new WORK: sky, dark,
read noise per exposure and Poisson noise for an exposure time, per band
(R = ACS/WFC F814W, B = ACS/WFC F435W, UV = WFC3/UVIS F275W; approximate handbook
numbers, override with `--param UV.sky=0.001`). Flux to electrons from SPISEA's
band-integrated `flux0` units: `e-/s = flux * A_HST * lambda_pivot / hc`.
Saturation is flagged (`NSATPIX`), or capped with `--saturation cap`.
`--distance` moves the cluster (block-sums the grid when an image pixel is smaller than a detector pixel).

```bash
C=/scratch/nyd2jp/clusterlight
WORK=$C/noise_1000s NOISE_SRC=$C/repro NOISE_EXT="--exptime 1000 --nexp 2" bash ~/clusterlight/submit_all.sh
WORK=$C/noise_30s   NOISE_SRC=$C/repro NOISE_EXT="--exptime 30"            bash ~/clusterlight/submit_all.sh
```
Local test (real snapshot positions, rough main-sequence magnitudes; test only):
pure-noise pixels match the analytic sigma; empirical R_eff is unchanged (0.58 pc in R);
the EFF-fit R_eff is biased low by the noisy outskirts (0.33 -> 0.21 pc at 1000 s,
0.07 pc at 30 s; UV fits fail). At 400 pc nearly every star saturates a long exposure
(brighter than ~18 mag in F814W at 1000 s). At M83's 4.5 Mpc the cluster spans ~16
ACS pixels and Doga's fit has too few radial bins: that comparison needs a
PSF-convolved forward-model fit instead.

## Half-mass radius, extinction, error bands, tests
**R_eff vs R_hm.** `half_mass.py table` reads the snapshots (Doga's stars: bound, mass > 0,
nbody6tools centre) and writes projected half-mass radii (xy/yz/zx) and the 3D one;
`half_mass.py plot` joins them with Doga's per-run table and plots R_eff/R_hm vs age.
No images needed, so it runs on the reproduction: `ONLY_HALFMASS=1 bash ~/clusterlight/submit_all.sh`.

**Extinction** (image step, own WORK): `--av 1.0` uniform A_V; `--av-sigma 0.5` per-star
log-normal scatter around it; `--rv 3.1`. CCM89 at the pivot wavelengths
(A/A_V = 0.59 F814W, 1.35 F435W, 2.03 F275W). Doga's isochrones have A_Ks = 0, so this is the only dust.
Headers AV, AVSIG, RV. Field stars from `--field` are not reddened again.
```bash
WORK=/scratch/nyd2jp/clusterlight/av1   EXT="--av 1"                 SKIP_ISO=1 bash ~/clusterlight/submit_all.sh
WORK=/scratch/nyd2jp/clusterlight/av1d  EXT="--av 1 --av-sigma 0.5"  SKIP_ISO=1 bash ~/clusterlight/submit_all.sh
```
**Error bands.** `plot_eff_sweep.py` and `plot_color_gradients.py ratio` shade the 16-84 per cent
bootstrap range of the median over runs (`boot.py`; `--boot 0` turns it off). On the M3000
reproduction the band is typically +-13 per cent of R_eff(EFF).

**Tests.** `python -m pytest -q tests/` (or `python tests/test_clusterlight.py`): every patch
against Doga's current scripts (1536 image-option combinations), the fit-background recovery,
age parsing, CCM89, the noise sigma, the bootstrap and the half-mass radius. Run after
Doga changes her code: a failure names the patch whose anchor moved.

## Per-star saturation, three projections, star cache, size-mass
**Per-star saturation.** When an image has a `--wcs-cat` catalogue, `add_noise.py` decides
saturation star by star (SPISEA flux0 recovered from the clean image; exact on tests) and
`--saturation cap` removes each saturated star's excess light with Doga's PSF
(synthetic_cluster; Gaussian fallback offline, header PSFSRC). Headers NSATSTAR, FLUX0, SATMETH.
On the stand-in: empirical R_eff 0.58 -> 0.60 pc with per-star capping (the per-pixel cap gave 2.4 pc).

**Three projections as realizations.** After the `proj_yz` and `proj_zx` runs:
`ONLY_PROJ3=1 bash ~/clusterlight/submit_all.sh` combines xy/yz/zx into `clusterlight/proj3`
(runs NNxy/NNyz/NNzx, column phys_run), runs Doga's average and the plots. Error bands
resample whole physical runs (block bootstrap), so they are not understated.

**Star cache.** `--star-cache /scratch/nyd2jp/clusterlight/star_cache` (in EXT) caches each
snapshot's star table (positions, velocities, mass, kstar, epoch, bound flag) and the SPISEA
photometry, filled per star as needed, keyed by label and age source. Projections, selection,
field, dust and frame variants share it; images are identical with and without (tested).
Allowed on the reproduction too.

**Size-mass.** `plot_size_mass.py --work W`: R_eff vs mass (bound stellar mass from
`half_mass.csv` if present, else the M_cl label) at 3/10/20 Myr, by eps_ff, with bootstrap
error bars and the PHANGS/LEGUS relation (Brown & Gnedin 2021; check A, B in the paper).

## Differential reddening by the residual gas (`--gas-dust`)
nbody6SF's gas is an analytic sphere at the simulation origin, rho ~ r^-KRHO inside AP,
whose mass falls linearly to zero as stars form (KZ(14)=5; `xtrnl0.F`, `intgrt.F`).
`gas_dust.py` reads each run's gas history (output.txt 'GAS EXPULSION' lines, else the
input file) and gives every star the A_V of the gas column between it and the observer
(+line of sight of `--proj`), from its simulation-frame position and the snapshot's gas
mass: exact closed form, N_H/A_V = 2.21e21 (193 mag per g cm^-2), CCM89 per band.
`--gas-core` (0.005 pc) keeps the centre finite; `--gas-dust-scale` (1) < 1 for clumpy or
cleared gas: the smooth sphere has no feedback cavities, so scale 1 is an upper bound.
Headers GASDUST, GASMASS, GASAVMED, GASCORE, GASSCALE, GASSRC. Combines with `--av`.

Local M3000 Sigma0.1 eps0.03 run (gas gone at ~6 Myr): median per-star A_V 12.6 mag at
1 Myr, 6.7 at 3 Myr, 1.8 at 5 Myr, 0 at 6 Myr; at 1 Myr essentially no light escapes.
Tests: closed form = quadrature to 1e-14, column integrated over the sky = gas mass.
```bash
WORK=/scratch/nyd2jp/clusterlight/gasdust     EXT="--gas-dust"                        SKIP_ISO=1 bash ~/clusterlight/submit_all.sh
WORK=/scratch/nyd2jp/clusterlight/gasdust_0p3 EXT="--gas-dust --gas-dust-scale 0.3"   SKIP_ISO=1 bash ~/clusterlight/submit_all.sh
```
