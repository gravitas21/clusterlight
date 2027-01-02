#!/bin/bash
# Submit the whole chain; each step waits for the previous one.
#   bash ~/clusterlight/submit_all.sh            (all steps, reproduction in /scratch/nyd2jp/clusterlight/repro)
#   SKIP_ISO=1 bash ~/clusterlight/submit_all.sh (isochrone grid already built)
#   WORK=/scratch/nyd2jp/clusterlight/proj_yz EXT="--proj yz" SKIP_ISO=1 bash ~/clusterlight/submit_all.sh
#   ONLY_COLOR=1 bash ~/clusterlight/submit_all.sh (just the colour-gradient plots on existing outputs)
#   ONLY_BOUND=1 bash ~/clusterlight/submit_all.sh (just the bound-fraction plots, from FITS headers)
#   ONLY_PROJ3=1 bash ~/clusterlight/submit_all.sh (xy+yz+zx as realizations -> clusterlight/proj3, then avg and plots)
#   WORK=.../gasdust ONLY_DUSTVIS=1 bash ~/clusterlight/submit_all.sh (light escaping the gas, vs REF=repro)
#   ONLY_HALFMASS=1 bash ~/clusterlight/submit_all.sh (R_hm and star-count radii from the snapshots, then R_eff/R_hm
#     plots and the comparison with observed clusters, plots_obs/)
#   ONLY_OBS=1 bash ~/clusterlight/submit_all.sh (just the observed-cluster comparison, OBS_EXT for options)
#   ONLY_EMERGENCE=1 bash ~/clusterlight/submit_all.sh (time hidden by the gas, all masses -> clusterlight/emergence;
#     EM_EXT e.g. "--scale 0.3" with EM_WORK=.../emergence_s0p3)
#   halfmass and emergence shards ask for MEM (default 32G; 8G ran out of memory for the large runs)
#   WORK=/scratch/nyd2jp/clusterlight/noise_1000s NOISE_SRC=/scratch/nyd2jp/clusterlight/repro NOISE_EXT="--exptime 1000" bash ~/clusterlight/submit_all.sh
#     (noise instead of iso+image; then centre, fit ... on the noisy copies)
#   WORK=/scratch/nyd2jp/clusterlight/allstars EXT="--all-stars --fov 20" FIT_EXT="--fit-bg" SKIP_ISO=1 bash ~/clusterlight/submit_all.sh
set -e
R=~/clusterlight; S=$R/clusterlight.slurm
export WORK=${WORK:-/scratch/nyd2jp/clusterlight/repro} EXT=${EXT:-} FIT_EXT=${FIT_EXT:-} NOISE_SRC=${NOISE_SRC:-} NOISE_EXT=${NOISE_EXT:-}
mkdir -p /scratch/nyd2jp/clusterlight/logs "$WORK"
if [ -n "$EXT$FIT_EXT$NOISE_SRC" ] && [ "${WORK%/}" = /scratch/nyd2jp/clusterlight/repro ]; then
  echo "EXT needs its own WORK (the reproduction folder stays Doga's method)"; exit 1
fi
sub() { sbatch --parsable "$@"; }
if [ -n "$ONLY_PROJ3" ]; then
  export WORK=/scratch/nyd2jp/clusterlight/proj3; mkdir -p $WORK
  j=$(sub -J combine -t 0:30:00 --export=ALL,STEP=combine $S); echo "combine $j"
  for st in avg sweep color; do
    j=$(sub -J $st -t 1:00:00 --dependency=afterok:$j --export=ALL,STEP=$st $S); echo "$st $j"
  done; exit
fi
if [ -n "$ONLY_DUSTVIS" ]; then
  j=$(sub -J dustvis -t 1:00:00 --export=ALL,STEP=dustvis $S); echo "dustvis $j"; exit
fi
if [ -n "$ONLY_HALFMASS" ]; then
  NH=${NHM:-16}
  j=$(sub -J halfmass -t 6:00:00 --mem=${MEM:-32G} --array=0-$((NH-1)) --export=ALL,STEP=halfmass,NHM=$NH $S); echo "halfmass $j"
  j=$(sub -J halfplot -t 0:30:00 --dependency=afterok:$j --export=ALL,STEP=halfplot $S); echo "halfplot $j"
  j=$(sub -J obsplot -t 0:30:00 --dependency=afterok:$j --export=ALL,STEP=obsplot $S); echo "obsplot $j"; exit
fi
if [ -n "$ONLY_OBS" ]; then
  j=$(sub -J obsplot -t 0:30:00 --export=ALL,STEP=obsplot $S); echo "obsplot $j"; exit
fi
if [ -n "$ONLY_EMERGENCE" ]; then
  export WORK=${EM_WORK:-/scratch/nyd2jp/clusterlight/emergence}; mkdir -p $WORK; NE=${NEM:-16}
  j=$(sub -J emergence -t 6:00:00 --mem=${MEM:-32G} --array=0-$((NE-1)) --export=ALL,STEP=emergence,NEM=$NE $S); echo "emergence $j"
  j=$(sub -J emplot -t 0:30:00 --dependency=afterok:$j --export=ALL,STEP=emplot $S); echo "emplot $j"; exit
fi
if [ -n "$ONLY_BOUND" ]; then
  j=$(sub -J bound -t 1:00:00 --export=ALL,STEP=bound $S); echo "bound  $j"; exit
fi
if [ -n "$ONLY_COLOR" ]; then
  j=$(sub -J color -t 2:00:00 --export=ALL,STEP=color $S); echo "color  $j"; exit
fi
NT=$([ -f $R/tasks_image.txt ] && wc -l < $R/tasks_image.txt || echo 0); NFIT=${NFIT:-8}
echo "WORK=$WORK  EXT='$EXT'  FIT_EXT='$FIT_EXT'  image tasks=$NT"
dep=""
if [ -n "$NOISE_SRC" ]; then
  NN=${NNOISE:-8}
  j=$(sub -J noise -t 2:00:00 --array=0-$((NN-1)) --export=ALL,STEP=noise,NNOISE=$NN $S); echo "noise  $j ($NN tasks from $NOISE_SRC)"
else
if [ -z "$SKIP_ISO" ]; then
  j=$(sub -J iso -t 3:00:00 --export=ALL,STEP=iso $S); dep="--dependency=afterok:$j"; echo "iso    $j"
fi
j=$(sub -J image -t ${IMG_TIME:-12:00:00} --array=0-$((NT-1)) $dep --export=ALL,STEP=image $S); echo "image  $j ($NT tasks)"
fi
j=$(sub -J center -t 2:00:00 --dependency=afterany:$j --export=ALL,STEP=center $S); echo "center $j"
j=$(sub -J fit -t 6:00:00 --array=0-$((NFIT-1)) --dependency=afterok:$j --export=ALL,STEP=fit,NFIT=$NFIT $S); echo "fit    $j"
j=$(sub -J merge -t 0:30:00 --dependency=afterok:$j --export=ALL,STEP=merge $S); echo "merge  $j"
j=$(sub -J avg -t 0:30:00 --dependency=afterok:$j --export=ALL,STEP=avg $S); echo "avg    $j"
j=$(sub -J plot -t 0:30:00 --dependency=afterok:$j --export=ALL,STEP=plot $S); echo "plot   $j"
j=$(sub -J sweep -t 0:30:00 --dependency=afterok:$j --export=ALL,STEP=sweep $S); echo "sweep  $j"
j=$(sub -J color -t 2:00:00 --dependency=afterok:$j --export=ALL,STEP=color $S); echo "color  $j"
j=$(sub -J bound -t 1:00:00 --dependency=afterok:$j --export=ALL,STEP=bound $S); echo "bound  $j"
