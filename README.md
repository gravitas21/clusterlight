# clusterlight

Synthetic HST images and light profiles of nbody6SF star clusters. Runs Doga Tamel's
cassum26 SPISEA pipeline **unmodified** on our runs, plus opt-in extensions.
(Formerly `doga_repro`; outputs from before the rename live in /scratch/nyd2jp/doga_repro
until moved with `mv /scratch/nyd2jp/doga_repro /scratch/nyd2jp/clusterlight/repro`.)

Contents: 1 How it works · 2 Setup · 3 Data · 4 Reproduction run · 5 Outputs and checks ·
6 Options (selection, frame, ages, dust, cache) · 7 Detector noise · 8 Analysis steps ·
9 Job modes · 10 Tests · 11 Findings · 12 Known differences from Doga's figures

## 1. How it works
Doga's code (github.com/dogatamel/dogacassum, `cassum26/dt_*.py`) is never edited.
`doga_run.py` reads each script as text, swaps `/storage1/users/dtamel/cassum26/` for
the work folder, replaces `MASS_CONFIGS` with the runs found under
`/scratch/nyd2jp/multiples/`, applies any opt-in option as a checked text patch and execs it.
A patch whose anchor no longer occurs exactly once stops the run (it never silently skips).

| step | what it does | code |
|---|---|---|
| iso | SPISEA isochrone grid, F814W / F435W / F275W at 400 pc (MIST v1.2, solar, A_Ks = 0) | Doga |
| image | bound stars (snowballing), 1024^2 pixels, HST PSF, ages 1-20 Myr, projection xy | Doga |
| center | luminosity-weighted centre per image | Doga |
| fit | EFF profile, clipped mean; R_eff empirical and from the fit (8 shards) | Doga |
| merge | join the fit shards | ours |
| avg | median over runs per (mass, Sigma_cloud, eps_ff, age) | Doga |
| plot | Doga's cross-mass figures | Doga |
| sweep | R_eff vs age by eps_ff (AAS slide 11 figure) | `plot_eff_sweep.py` |
| color | colour gradients | `plot_color_gradients.py` |

Method-changing options must write to their own `WORK`; the reproduction folder
`/scratch/nyd2jp/clusterlight/repro` stays Doga's method (`submit_all.sh` refuses otherwise).

Rules: never write inside Doga's repository; no reading or writing on /standard
(process /scratch copies only); nbody6SF is read only.

## 2. Setup (once, on Rivanna)
nbody6tools builds with `numpy.distutils`, so it needs Python <= 3.11 and numpy < 2.
The current SPISEA release wants Python >= 3.11, so we use the pure-Python SPISEA copy
from astr-leo, which matches our model grids (grid 1.1). Doga's isochrones are solar
metallicity (MIST v1.2 `z014`), so only that grid folder is copied.
```bash
# from astr-leo (about 2.6 GB in total)
S=~/Documents/projects/synthetichr
ssh rivanna 'mkdir -p ~/SPISEA_local ~/spisea_data/cdbs ~/spisea_data/models/evolution'
rsync -a --exclude=__pycache__ $S/SPISEA/spisea/ rivanna:~/SPISEA_local/spisea/
rsync -a --exclude=grid/phoenix/ $S/cdbs/ rivanna:~/spisea_data/cdbs/
rsync -aR $S/evolution/./grid_version.txt $S/evolution/./MISTv1/v1.2/iso/z014 rivanna:~/spisea_data/models/evolution/
# on Rivanna
git clone https://github.com/gravitas21/clusterlight ~/clusterlight
git clone https://github.com/dogatamel/dogacassum ~/dogacassum   # read only, never edit
module load miniforge gcc
conda create -y -n doga python=3.10 "numpy<2" scipy "astropy=5.3" pandas matplotlib natsort   # astropy 6 breaks the 2023 SPISEA copy
cp ~/clusterlight/env.sh.example ~/clusterlight/env.sh
source ~/clusterlight/env.sh          # always this, never a bare `module load` inside (doga)
which python                          # must be ~/.conda/envs/doga/bin/python
python -m pip install "setuptools<60" wheel setuptools_scm h5py tqdm
python -m pip install --no-build-isolation "numpy<2" pysynphot git+https://github.com/juanfariaso/synthetic_cluster git+https://github.com/juanfariaso/nbody6tools
python ~/clusterlight/check_env.py    # every line "ok"
```
Update later with `cd ~/clusterlight && git pull`.

## 3. Data
Simulations: `/scratch/nyd2jp/multiples/` (copied once from /standard; /scratch purges
files unused for 90 days). Sets: M300 (plain `sfe_ff{}` = fixed stellar evolution;
`_sebug` folders are never used), M3000, M30000 (old SE-bug code).
`check_env.py` lists the run counts per set, eps_ff and Sigma_cloud.

## 4. Reproduction run
```bash
source ~/clusterlight/env.sh
python ~/clusterlight/check_env.py
python ~/clusterlight/make_tasks.py > ~/clusterlight/tasks_image.txt   # --sets 3000 --eps sfe_ff003 for a quick test
bash ~/clusterlight/submit_all.sh       # iso -> image -> center -> fit -> merge -> avg -> plot -> sweep -> color
squeue -u $USER                         # logs in /scratch/nyd2jp/clusterlight/logs
```
Each step waits for the previous one. `SKIP_ISO=1` once the isochrone grid exists.

## 5. Outputs and checks
In `WORK`: `fits_images_spisea/` (one FITS per run and age, extensions R / B / UV;
`<label>_stars.csv.gz` with `--wcs-cat`), `centers_lum_spisea_cassum26.csv`,
`master_params_spisea_cassum26.csv` (per run) and `_avg.csv` (median), `plots_spisea[_png]/`,
`plots_sweep/`, `plots_color/`. Labels: `M{mcl}_{sigma}_{eps}_run{run}_t{age}Myr`.
Checks: the merge log prints the fraction of reliable fits; `sacct -j <id>` for failed
array tasks; FITS headers record every option used (section 6).

## 6. Options (image step, `EXT="..."`, each in its own WORK, usually `SKIP_ISO=1`)
### Selection and frame
| option | what it does | header |
|---|---|---|
| `--all-stars` | every star, bound or not (sets `--fov 20` unless given) | ALLSTARS |
| `--fov PC` | fixed field of view instead of 2 x 1.15 x r(99% bound mass) | FOVFIX |
| `--pm-cut N [--pm-err KMS]` | Gaia-like proper-motion membership: within N robust sigma of the bound stars' sky velocity, after errors (0.2 mas/yr at 400 pc = 0.38 km/s) | PMCUT, PMERR |
| `--field CSV` | Galactic field stars at their sky density (from `field_from_trilegal.py`) | NFIELD |
| `--dark-remnants` | WD/NS/BH (kstar >= 10) give no light (the TODO in Doga's code) | DARKREM |
| `--proj yz\|zx` | project along x or y instead of z; centring and the bound cut stay 3-D | PROJ |
| `--wcs-cat` | sky WCS (tangent plane at RA = Dec = 0) + pc WCS 'A', and a per-star catalogue | |
| `FIT_EXT="--fit-bg"` | fit step: EFF + constant background; R_eff from the EFF part | |

Field catalogue: query TRILEGAL (HST/WFC3 UVIS) over >= the frame area (20 pc at 400 pc =
8.2 deg^2), then `python field_from_trilegal.py out.dat --area 8.2 -o field_l209_b-19.csv`.

### Ages
| option | what it does | header |
|---|---|---|
| `--ages SPEC` | `0.5:20:0.5`, `0.5:5:0.5,6:20:1` or `1,2,3.5` (default 1-20); nearest snapshot; labels `t0.5Myr`, whole Myr keep `t1Myr`. With no other method change, whole-Myr images are linked from `--reuse-from` (default the reproduction) | |
| `--sev-name-fix` | per-star ages: match sev.83 rows on NAME (column 2) instead of the row index | AGESRC=sevname |
| `--birth-ages` | per-star ages from gradual.97 birth lines, binaries included (ignores merger rejuvenation) | AGESRC=birth |

### Dust
| option | what it does | header |
|---|---|---|
| `--av A [--av-sigma S] [--rv 3.1]` | uniform A_V, optional per-star log-normal scatter; CCM89 (A/A_V = 0.59 F814W, 1.35 F435W, 2.03 F275W). Field stars are not reddened again | AV, AVSIG, RV |
| `--gas-dust [--gas-core 0.005] [--gas-dust-scale 1]` | each star dimmed by the column of nbody6SF's residual gas in front of it (below) | GASDUST, GASMASS, GASAVMED, GASCORE, GASSCALE, GASSRC |

nbody6SF's gas (KZ(14)=5) is an analytic sphere at the simulation origin, rho ~ r^-KRHO
inside AP, whose mass falls linearly to zero as stars form (`xtrnl0.F`, `intgrt.F`).
`gas_dust.py` reads each run's history (output.txt 'GAS EXPULSION' lines, else the input
file) and integrates the column from each star's simulation-frame position towards the
observer (+line of sight of `--proj`) in closed form; N_H/A_V = 2.21e21 (193 mag per g cm^-2).
The smooth sphere has no feedback cavities, so scale 1 is an upper bound.

### Star cache
`--star-cache /scratch/nyd2jp/clusterlight/star_cache` caches each snapshot's star table
and SPISEA photometry (filled per star), keyed by label and age source. Every variant
can share it, the reproduction too; images are identical with and without.

### Recipes
```bash
C=/scratch/nyd2jp/clusterlight; SC="--star-cache $C/star_cache"
WORK=$C/ext_xy      EXT="--dark-remnants --wcs-cat $SC"            SKIP_ISO=1 bash ~/clusterlight/submit_all.sh
WORK=$C/proj_yz     EXT="--dark-remnants --wcs-cat --proj yz $SC"  SKIP_ISO=1 bash ~/clusterlight/submit_all.sh
WORK=$C/proj_zx     EXT="--dark-remnants --wcs-cat --proj zx $SC"  SKIP_ISO=1 bash ~/clusterlight/submit_all.sh
WORK=$C/allstars    EXT="--all-stars --fov 20 $SC"                 FIT_EXT="--fit-bg" SKIP_ISO=1 bash ~/clusterlight/submit_all.sh
WORK=$C/pm3         EXT="--all-stars --fov 20 --pm-cut 3 --pm-err 0.4 $SC" FIT_EXT="--fit-bg" SKIP_ISO=1 bash ~/clusterlight/submit_all.sh
WORK=$C/field       EXT="--all-stars --fov 20 --field $HOME/clusterlight/field_l209_b-19.csv $SC" FIT_EXT="--fit-bg" SKIP_ISO=1 bash ~/clusterlight/submit_all.sh
WORK=$C/ages_half   EXT="--ages 0.5:20:0.5 $SC"                    SKIP_ISO=1 bash ~/clusterlight/submit_all.sh
WORK=$C/sevname     EXT="--sev-name-fix"                           SKIP_ISO=1 bash ~/clusterlight/submit_all.sh
WORK=$C/birth       EXT="--birth-ages --ages 0.5:20:0.5 $SC"       SKIP_ISO=1 bash ~/clusterlight/submit_all.sh
WORK=$C/av1         EXT="--av 1 $SC"                               SKIP_ISO=1 bash ~/clusterlight/submit_all.sh
WORK=$C/av1d        EXT="--av 1 --av-sigma 0.5 $SC"                SKIP_ISO=1 bash ~/clusterlight/submit_all.sh
WORK=$C/gasdust     EXT="--gas-dust $SC"                           SKIP_ISO=1 bash ~/clusterlight/submit_all.sh
WORK=$C/gasdust_0p3 EXT="--gas-dust --gas-dust-scale 0.3 $SC"      SKIP_ISO=1 bash ~/clusterlight/submit_all.sh
```

## 7. Detector noise (post-processing)
`add_noise.py` turns noiseless images into HST-like ones in a new WORK: sky, dark, read
noise per exposure and Poisson noise, per band (R = ACS/WFC F814W, B = ACS/WFC F435W,
UV = WFC3/UVIS F275W; approximate handbook numbers, override with `--param UV.sky=0.001`).
Flux to electrons: `e-/s = flux * A_HST * lambda_pivot / hc` (SPISEA flux0 units).
`--distance` moves the cluster (block-sums the grid when a detector pixel is larger).
Saturation is flagged by default (NSATPIX); `--saturation cap` removes the excess light,
star by star when the image has a `--wcs-cat` catalogue (Doga's PSF; Gaussian fallback,
header PSFSRC; NSATSTAR, FLUX0, SATMETH).
```bash
C=/scratch/nyd2jp/clusterlight
WORK=$C/noise_1000s NOISE_SRC=$C/repro NOISE_EXT="--exptime 1000 --nexp 2" bash ~/clusterlight/submit_all.sh
WORK=$C/noise_30s   NOISE_SRC=$C/repro NOISE_EXT="--exptime 30"            bash ~/clusterlight/submit_all.sh
```

## 8. Analysis steps
| script | what it shows | run |
|---|---|---|
| `plot_eff_sweep.py` | R_eff vs age by eps_ff, 16-84% bootstrap band (`--boot 0` off) | `sweep` step |
| `plot_color_gradients.py` | `ratio`: R_eff(F275W)/R_eff(F814W), R_eff(F435W)/R_eff(F814W); `profile`: radial colour change | `color` step, `ONLY_COLOR=1` |
| `plot_bound_fraction.py` | NBOUND/NTOTAL vs age from headers (NSTARS/NTOTAL for selection variants) | `ONLY_BOUND=1` |
| `half_mass.py table` / `plot` | projected (xy/yz/zx) and 3D half-mass radii from snapshots; star-count radii `rhn_sel` (bound stars ≥ 0.1 M☉) and `rhn_field` (all stars ≥ 0.1 M☉ inside a 5 pc field about the median centre, as Kuhn+19 measure r_hm); `m_total`; R_eff/R_hm vs age | `ONLY_HALFMASS=1` |
| `combine_projections.py` | xy/yz/zx as realizations in `proj3` (run NNxy..., column phys_run); bands resample whole runs | `ONLY_PROJ3=1` |
| `plot_dust_visibility.py` | fraction of light escaping the gas per band vs age (WORK over REF), and residual gas mass | `WORK=$C/gasdust ONLY_DUSTVIS=1` |
| `plot_size_mass.py --work W` | R_eff vs mass at 3/10/20 Myr with the LEGUS relation (Brown & Gnedin 2021, all ages: A = 2.548 pc, B = 0.242, checked in the paper) | by hand |
| `plot_obs_sizes.py --work W` | model sizes vs observed young clusters: R vs age per mass (light R_eff solid, star-count `rhn_field` dashed) with LEGUS clusters of matching stellar mass (age-binned) and Kuhn+19; mass–radius plane at `--age` with the Brown & Gnedin 1–10 Myr fit. Data in `data/obs/` (provenance in the file headers) | `obsplot` step, `ONLY_OBS=1`; also after `ONLY_HALFMASS=1` |
| `emergence.py table` / `plot` | how long the residual gas hides the stars (smooth gas sphere of `gas_dust.py`, `--scale`): fraction of stars ≥ 0.1 M☉ dimmed < 1 mag in F160W/F814W/F555W vs time, and the median stellar age when 99% are seen, vs stellar mass, with the HST/JWST emergence times of Pedrini+26 and PHANGS-JWST | `ONLY_EMERGENCE=1` (WORK `$C/emergence`, `EM_EXT`, `EM_WORK`) |
| `compare_variants.py` | overlays R_eff vs age of several WORKs; prints the spread between them | by hand |
| `check_ages.py RUN_DIR` | Doga's per-star ages vs gradual.97 birth times | by hand |
| `cmd_spread.py table` / `plot` | CMD magnitude spreads (F555W-F814W bins 2.39-3.74) per run vs time from snapshots + MIST isochrones (`data/iso_mist_hst`): quartile-tail (Zhang), inter-quartile range, 3σ-clipped; intrinsic and ONC-like (pairs < 400 au merged, Da Rio+12 A_V errors). `plot` adds the ONC (`data/onc_spread_dario.json`) | `sbatch -J spread --array=0-19 --export=ALL,STEP=spread clusterlight.slurm`, then `STEP=spreadplot` |

`compare_variants.py --mcl 3000 --sigma sigma0p1 --variants "Doga (xy)=$C/repro" "yz=$C/proj_yz" "zx=$C/proj_zx"`
gives the orientation scatter. `boot.py` holds the bootstrap used by the plots.

## 9. Job modes (`submit_all.sh` environment variables)
| variable | effect |
|---|---|
| `WORK` | output folder (default `$C/repro`) |
| `EXT` / `FIT_EXT` | image-step / fit-step options |
| `SKIP_ISO=1` | skip the isochrone step |
| `NOISE_SRC`, `NOISE_EXT` | noise step on NOISE_SRC instead of iso + image |
| `MEM` | memory per halfmass / emergence shard (default 32G) |
| `ONLY_COLOR`, `ONLY_BOUND`, `ONLY_HALFMASS`, `ONLY_PROJ3`, `ONLY_DUSTVIS`, `ONLY_OBS`, `ONLY_EMERGENCE` | just that analysis on existing outputs (`REF` = reference folder for dustvis; `OBS_EXT`, `EM_EXT`, `EM_WORK` for the last two) |
| `NFIT`, `NNOISE`, `NHM` | shard counts (8, 8, 16) |

## 10. Tests
`python -m pytest -q tests/` (or `python tests/test_clusterlight.py`): every patch against
Doga's current scripts (6144 image-option combinations), fit-background recovery, age
parsing, CCM89, noise sigma, per-star saturation, bootstrap, half-mass radius and the
gas column (closed form vs quadrature; column over the sky = gas mass). Run after any
change here or in Doga's code: a failure names the patch whose anchor moved.

## 11. Findings so far (local M3000, Sigma_cloud 0.1, eps_ff 0.03 run unless stated)
- **Per-star ages.** sev.83 rows are `TTOT I NAME KW ...`; Doga matches column 1 (index I),
  not NAME: masses agree for 260/802 stars vs 802/802 on column 2. Binary members (~55%)
  are not in sev.83 and get the snapshot age. Median age error vs gradual.97:

  | t (Myr) | Doga: median error, within 0.1 Myr | --sev-name-fix | --birth-ages |
  |---|---|---|---|
  | 0.5 | 0.00, 82% | 0.00, 82% | 0.00, 100% |
  | 1.5 | 0.37, 39% | 0.00, 56% | 0.00, 100% |
  | 3 | 0.88, 29% | 0.03, 52% | 0.00, 100% |
  | 10 | 1.65, 24% | 0.52, 48% | 0.00, 100% |

  On Rivanna (M3000new) about half the stars hit Doga's "physically impossible age" fallback; run `check_ages.py` there.
- **Residual gas.** Gas 2885 Msun -> 0 at ~6.1 Myr; median per-star A_V 12.6 mag at 1 Myr,
  6.7 at 3, 1.8 at 5, 0 at 6. Light escaping in F814W: ~0 at 1 Myr, 85% at 3, 71% at 5
  (the brightest stars' positions dominate), 100% after. Early-age R_eff may change strongly.
- **Noise.** Empirical R_eff unchanged (0.58 pc in R); EFF-fit R_eff biased low by noisy
  outskirts (0.33 -> 0.21 pc at 1000 s, 0.07 at 30 s; UV fits fail). At 400 pc nearly every
  star saturates a long exposure; per-star capping gives 0.60 pc (per-pixel cap 2.4 pc).
  At 4.5 Mpc the cluster spans ~16 ACS pixels: needs a PSF-convolved fit.
- **Error bands.** M3000 bootstrap band ~ +-13% of R_eff(EFF); proj3 block bootstrap is wider than naive (0.189 vs 0.114 pc).
- **Half-mass.** Projected/3D half-mass radius ratio 0.76.

## 12. Known differences from Doga's figures
- M300 Sigma_cloud = 1.0: ours is M300/sigma1p0/fiducial; Doga used a separate `M300_high_density` set, which may or may not be the same runs.
- M300 here = plain (fixed-SE) `sfe_ff{}`; M30000 runs used the old (SE-bug) code.
- The image step's V band is skipped (no F555W grid; Doga's code allows that).
