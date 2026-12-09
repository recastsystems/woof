#!/bin/bash
# mesh-run: a SPEC mesh (the generator's own resolution spec, as mesh-spec's rows expand to) through the ordinary
# zoom-globe door (mesh-plan --global-mesh --spec), hrrrv5 + storm scheme.
# usage: specdoor.sh NAME SPEC.json CARD GEOG [extra door words...]   (add --run ... for init, forecast, maps)
# MESH_EXE=/path/rw_mpas_mesh runs another generator build through the door's own --mesh-exe.
M=${MESH_RUN_ROOT:?set MESH_RUN_ROOT to the folder that takes the runs, logs and tmp}
V=${HEXVENV:?set HEXVENV to a venv with woof hex installed}
N=$1; SPEC=$2; CARD=$3; GEOG=$4; shift 4
export TMPDIR=$M/tmp PYTHONWARNINGS=ignore GPUWM_WPS_GEOG=$GEOG GPUWM_MESH_PROFILE=1
mkdir -p $M/run/$N $M/logs $M/tmp
t=$(date +%s)
$V/bin/gpuwm-hex mesh-plan --global-mesh --spec $SPEC --card $CARD ${MESH_EXE:+--mesh-exe $MESH_EXE} \
  --generate --geog $GEOG --out-dir $M/run/$N/run \
  --forecast-arg=--physics-suite=hrrrv5 --forecast-arg=--physics=config_convection_scheme=cu_grell_freitas_li --model-label "WOOF Hex hrrrv5" "$@"
rc=$?
echo -e "$N\t$SPEC $*\t$(( $(date +%s)-t )) s\trc=$rc\t$(date -u +%TZ)\t$(hostname)" | tee -a $M/logs/door.tsv
exit $rc
