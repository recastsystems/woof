#!/bin/bash
# store_replay tool wrapper (copied once per tool as WORK/wrap/<tool>): runs the real tool from $SR_REAL and records
# its arguments, start and end, CPU, peak memory, file-system bytes, and every output line stamped with the time it
# was printed (the importer's own stage lines too: RUSTWX_IMPORT_TIMINGS=1). Output passes through unchanged.
# The tile door reads this file for the name RW_TILES_DIR to see a renderer that carries the tile writer.
tool=$(basename "$0")
real=$SR_REAL/$tool
d=$SR_LOG/calls
mkdir -p "$d"
id=$(date +%s%N)-$$
printf '%s\n' "$@" > "$d/$id.$tool.args"
env | grep -E '^(RAYON_NUM_THREADS|RW_TILES_DOMAIN|RW_TILES_DIR|RW_OUTPUTS|GPUWM_HISTORY_COMPRESSION_THREADS)=' > "$d/$id.$tool.env"
t0=$EPOCHREALTIME
export RUSTWX_IMPORT_TIMINGS=1
/usr/bin/time -o "$d/$id.$tool.time" -f 'wall=%e user=%U sys=%S maxrss_kb=%M majflt=%F minflt=%R fs_in=%I fs_out=%O cpu=%P' \
  "$real" "$@" \
  > >(while IFS= read -r l; do printf '%s\n' "$l"; printf '%s\t%s\n' "$EPOCHREALTIME" "$l" >> "$d/$id.$tool.out"; done) \
  2> >(while IFS= read -r l; do printf '%s\n' "$l" >&2; printf '%s\t%s\n' "$EPOCHREALTIME" "$l" >> "$d/$id.$tool.err"; done)
rc=$?
t1=$EPOCHREALTIME
printf '%s\t%s\t%s\t%s\t%s\n' "$id" "$tool" "$t0" "$t1" "$rc" >> "$SR_LOG/calls.tsv"
exit $rc
