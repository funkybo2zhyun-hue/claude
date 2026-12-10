#!/bin/bash
# H5 v3 GPU renders, 10 frames at a time. Before every chunk: wait while the GPU is busy with someone else's job
# (국악 comes first, 재현 12/9) or free RAM < 10 GB. A file run3/PAUSE also holds it.
cd "$(dirname "$0")"
BL="/c/Program Files/Blender Foundation/Blender 5.0/blender.exe"
R="E:/밤무대_버스정류장_PC/h5bk/run3"
mkdir -p "$R/lens_fixed" "$R/near"
gate() {
  while :; do
    [ -f "$R/PAUSE" ] && { sleep 30; continue; }
    u=0; for i in 1 2 3 4 5; do v=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | tr -d ' \r'); u=$((u+v)); sleep 1; done
    m=$(powershell -NoProfile -Command "[int](Get-Counter '\Memory\Available MBytes').CounterSamples.CookedValue" | tr -d '\r')
    if [ $u -lt 100 ] && [ "$m" -gt 10000 ]; then return; fi
    echo "$(date +%T) wait gpu=$((u/5))% ram=${m}MB"; sleep 60
  done
}
job() {  # name first last cmd...
  local n=$1 a=$2 b=$3; shift 3
  for ((s=a; s<=b; s+=10)); do
    e=$((s+9)); [ $e -gt $b ] && e=$b
    gate; echo "$(date +%T) $n $s-$e"
    "$@" $s $e 2>&1 | grep -E "Error|DONE" ; done
}
lens() { "$BL" -b -P bk_lens.py -- "$R/bg" "$R/lens_fixed" 2.0 $1 $2 2048 0 17.5; }
near() { DEN=0 "$BL" -b -P bk_near.py -- "$R/near" $CH $1 $2 $SPP 17.5; }
job lens 1 240 lens
CH=R SPP=4096 job nearR 31 240 near
CH=B SPP=4096 job nearB 1 240 near
echo "ALL DONE $(date +%T)"
