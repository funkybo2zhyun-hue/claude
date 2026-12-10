#!/bin/bash
cd "C:/Users/JAEHYUN/Documents/레퍼런스_분석/잠깐시간될까/D0"
PY=/c/Users/JAEHYUN/video-tools/venv/Scripts/python.exe
T=2185; N=14; step=$(( (T+N-1)/N ))
for i in $(seq 0 $((N-1))); do
  a=$((i*step)); b=$(( (i+1)*step )); [ $b -gt $T ] && b=$T
  OMP_NUM_THREADS=1 $PY -I scripts/v1_render.py part $a $b stage2/part_$(printf %02d $i).mkv > stage2/part_$(printf %02d $i).log 2>&1 &
done
wait
echo ALLDONE
