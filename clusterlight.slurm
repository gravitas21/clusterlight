#!/bin/bash
#SBATCH -A tan_jc -p standard -c 1 --mem=8G
#SBATCH -o /scratch/nyd2jp/clusterlight/logs/%x.%A_%a.log
# Usage (submit_all.sh does this):  sbatch -J <step> --export=ALL,STEP=<step> [--array=...] clusterlight.slurm
#   STEP = iso | image | noise | center | fit | merge | avg | plot | sweep | color | bound
#          | halfmass (array, NHM shards) | halfplot | combine (3 projections -> WORK) | dustvis (WORK vs REF)
#          | spread (array, NSP shards; CMD magnitude spreads per run) | spreadplot
#          | emergence (array, NEM shards; time hidden by the gas, all masses) | emplot
#          | obsplot (model sizes vs LEGUS / Kuhn+19; OBS_EXT e.g. "--age 3")
#   WORK = output folder (default: the reproduction, /scratch/nyd2jp/clusterlight/repro)
#   EXT  = image-step extensions, e.g. "--dark-remnants --proj yz --wcs-cat" or
#          "--all-stars --fov 20 --pm-cut 3 --pm-err 0.4 --field $HOME/clusterlight/field.csv" (needs its own WORK)
#   FIT_EXT = fit-step options, e.g. "--fit-bg" (EFF + constant background)
#   NOISE_SRC = noise step: noiseless images to read (WORK gets the noisy copies);
#   NOISE_EXT = add_noise.py options, e.g. "--exptime 1000 --nexp 2 --distance 2000"
set -eo pipefail
source ~/clusterlight/env.sh            # conda env + PYSYN_CDBS, SPISEA_MODELS
R=~/clusterlight
W=${WORK:-/scratch/nyd2jp/clusterlight/repro}; W=${W%/}
I=${SLURM_ARRAY_TASK_ID:-0}
DR="python $R/doga_run.py"
case $STEP in
  iso)    $DR iso --work $W ;;
  image)  read MCL EPS SH NSH < <(sed -n "$((I+1))p" $R/tasks_image.txt)
          $DR image --work $W $EXT -- --mcl $MCL --eps-ff $EPS --shard-index $SH --n-shards $NSH ;;
  noise)  python $R/add_noise.py --src $NOISE_SRC --work $W $NOISE_EXT --shard-index $I --n-shards ${NNOISE:-8} ;;
  center) $DR center --work $W ;;
  fit)    $DR fit --work $W $FIT_EXT -- --shard-index $I --n-shards ${NFIT:-8} ;;
  merge)  W=$W python - <<'P'
import glob, os, pandas as pd
W = os.environ["W"] + "/"
f = sorted(glob.glob(W + "master_params_spisea_cassum26.csv.shard*"))
d = pd.concat([pd.read_csv(x, dtype={"run": str}) for x in f])
d.to_csv(W + "master_params_spisea_cassum26.csv", index=False)
print(len(f), "shards,", len(d), "rows; reliable", d["reliable"].mean())
P
          ;;
  avg)    $DR avg --work $W ;;
  plot)   $DR plot --work $W ;;
  sweep)  for m in 3000 300 30000; do
            python $R/plot_eff_sweep.py --mcl $m --avg $W/master_params_spisea_cassum26_avg.csv --out $W/plots_sweep/ || true
          done ;;
  color)  for m in 3000 300 30000; do
            python $R/plot_color_gradients.py ratio --work $W --mcl $m || true
            for s in sigma0p1 sigma1p0; do
              python $R/plot_color_gradients.py profile --work $W --mcl $m --sigma $s || true
            done
          done ;;
  bound)  python $R/plot_bound_fraction.py --work $W --refresh ;;
  combine) C=/scratch/nyd2jp/clusterlight
           python $R/combine_projections.py --out $W --works $C/repro:xy $C/proj_yz:yz $C/proj_zx:zx ;;
  dustvis) python $R/plot_dust_visibility.py --work $W --ref ${REF:-/scratch/nyd2jp/clusterlight/repro} --refresh ;;
  halfmass) python $R/half_mass.py table --work $W $HM_EXT --shard-index $I --n-shards ${NHM:-16} ;;
  halfplot) for c in r_eff_pc_median r_eff_efffit_pc_median; do
              python $R/half_mass.py plot --work $W --col $c || true
            done ;;
  spread) python $R/cmd_spread.py table --work $W --mcl ${SP_MCL:-3000} $SP_EXT --shard-index $I --n-shards ${NSP:-20} ;;
  spreadplot) python $R/cmd_spread.py plot --work $W --onc $R/data/onc_spread_dario.json ;;
  emergence) python $R/emergence.py table --work $W $EM_EXT --shard-index $I --n-shards ${NEM:-16} ;;
  emplot) python $R/emergence.py plot --work $W ;;
  obsplot) python $R/plot_obs_sizes.py --work $W $OBS_EXT ;;
esac
