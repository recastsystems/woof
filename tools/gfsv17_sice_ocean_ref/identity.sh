#!/bin/bash
# 6 h byte-identity: candidate venv vs candidate venv + this branch's diff (overlay), same prepared case, tempo_edmf.
# Every location is named by the caller:
#   GFSV17_WORK          scratch folder for the overlay, the case copy and the two runs
#   GFSV17_VENV          the candidate venv
#   GFSV17_ARM           the run script (args: work venv case row tag hours mode)
#   GFSV17_CASE          the prepared c55 case
#   GFSV17_CARD_RUNNER   optional command prefix that holds a card for the pair (empty: run directly)
B=${GFSV17_WORK:?set GFSV17_WORK to a scratch folder}
V=${GFSV17_VENV:?set GFSV17_VENV}
A=${GFSV17_ARM:?set GFSV17_ARM to the run script}
ENG=$(cd "$(dirname "$0")/../.." && pwd)
SP=$("$V/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
rm -rf "$B/overlay" && mkdir -p "$B/overlay" && cp -a "$SP/gpuwm" "$B/overlay/"
cp "$ENG/woof/core/preflight.py" "$B/overlay/woof/core/preflight.py"
cp "$ENG/woof/core/gfs_sice_ocean.py" "$B/overlay/woof/core/"
cp "$ENG/woof/core/kernels/gfs_sice_ocean.cu" "$B/overlay/woof/core/kernels/"
diff -rq "$SP/gpuwm" "$B/overlay/gpuwm" > "$B/overlay.diff.txt"
if [ ! -d "$B/c55" ]; then mkdir -p "$B/c55" && rsync -a --exclude=forecast --exclude=scratch "${GFSV17_CASE:?set GFSV17_CASE}/" "$B/c55/"; fi
cat > "$B/pair.sh" <<EOS
bash $A $B $V $B/c55 global-60km ID-base 6 plain
env PYTHONPATH=$B/overlay bash $A $B $V $B/c55 global-60km ID-sice 6 plain
EOS
${GFSV17_CARD_RUNNER:-} bash "$B/pair.sh" > "$B/identity.log" 2>&1; rc=$?
echo "rc=$rc" >> "$B/identity.log"
cd "$B/runs"
( for f in $(cd ID-base/forecast && ls *.nc | sort); do
    a=$(sha256sum ID-base/forecast/$f | cut -c1-64); b=$(sha256sum ID-sice/forecast/$f 2>/dev/null | cut -c1-64)
    [ "$a" = "$b" ] && echo "SAME $a $f" || echo "DIFF $a $b $f"
  done ) > "$B/identity.txt"
grep -c SAME "$B/identity.txt" >> "$B/identity.log"; grep -c DIFF "$B/identity.txt" >> "$B/identity.log"
