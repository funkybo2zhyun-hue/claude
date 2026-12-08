#!/bin/bash
# enc.sh in.mkv out.mp4 crf "extra vf" zones
IN=$1; OUT=$2; CRF=$3; VF=$4; Z=$5
X="keyint=9999:ipratio=1.0:pbratio=1.0:aq-mode=0:mbtree=0:qcomp=1.0:deadzone-intra=0:zones=$Z"
ffmpeg -y -loglevel error -i $IN -vf "${VF}format=yuv420p" -c:v libx264 -preset medium -crf $CRF -x264-params "$X" -r 30 -movflags +faststart $OUT
ls -la $OUT
