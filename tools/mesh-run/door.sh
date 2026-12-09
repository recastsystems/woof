#!/bin/bash
# mesh-run: one zoom globe through the ordinary door (mesh-plan --global-mesh), hrrrv5 + storm scheme, as the site calls it.
# usage: door.sh NAME BACKGROUND_KM FINE_M RADIUS_KM CARD GEOG [extra door words...]   (add --run for init, forecast, maps)
# MESH_EXE=/path/rw_mpas_mesh (or genword.sh) runs another generator build through the door's own --mesh-exe.
M=${MESH_RUN_ROOT:?set MESH_RUN_ROOT to the folder that takes the runs, logs and tmp}
V=${HEXVENV:?set HEXVENV to a venv with woof hex installed}
N=$1; B=$2; F=$3; R=$4; CARD=$5; GEOG=$6; shift 6
export TMPDIR=$M/tmp PYTHONWARNINGS=ignore GPUWM_WPS_GEOG=$GEOG GPUWM_MESH_PROFILE=1
mkdir -p $M/run/$N $M/logs $M/tmp
# SUITE=cp runs the convection-permitting suite (about half hrrrv5's memory a column); default hrrrv5 + storm scheme.
if [ "${SUITE:-hrrrv5}" = cp ]; then PHYS=(--forecast-arg=--physics-suite=convection_permitting)
else PHYS=(--forecast-arg=--physics-suite=hrrrv5 --forecast-arg=--physics=config_convection_scheme=cu_grell_freitas_li --model-label "WOOF Hex hrrrv5"); fi
t=$(date +%s)
$V/bin/gpuwm-hex mesh-plan --global-mesh --point=${POINT:-38,-92} --background-km $B --fine-dx-m $F --radius-km $R --card $CARD \
  ${MESH_EXE:+--mesh-exe $MESH_EXE} --generate --geog $GEOG --out-dir $M/run/$N/run \
  "${PHYS[@]}" "$@"
rc=$?
echo -e "$N\t${MESH_EXE:+exe=$(basename $MESH_EXE) ${GEN_WORDS} }$*\t$(( $(date +%s)-t )) s\trc=$rc\t$(date -u +%TZ)\t$(hostname)" | tee -a $M/logs/door.tsv
exit $rc
