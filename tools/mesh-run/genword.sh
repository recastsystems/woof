#!/bin/bash
# mesh-run: stands where rw_mpas_mesh stands (the doors' own --mesh-exe) and adds a generator version word to every
# BUILD call (one with --out and none of the query words), so a new generator version runs through the unchanged
# doors until the doors carry the word themselves. Every other call goes to the real binary untouched.
# env: REAL_RW_MPAS_MESH=/path/rw_mpas_mesh   GEN_WORDS="--geometry 2"
REAL=${REAL_RW_MPAS_MESH:?}; WORDS=${GEN_WORDS:?}
build=0
for a in "$@"; do
  case "$a" in
    --out) build=1;;
    --dry-run|--cull-parent|--list-cards|--from-centres|--help|-h|--geometry) exec "$REAL" "$@";;
  esac
done
if [ $build = 1 ]; then exec "$REAL" "$@" $WORDS; fi
exec "$REAL" "$@"
