#!/bin/bash
# tc.sh in.mp4 out.mp4 crf : re-encode loop with single GOP + ramped zones, report size + decoded wrap
in=$1; out=$2; crf=$3; N=976
Z="0,20,q=5/21,50,q=6/51,90,q=7/91,140,q=8/141,200,q=9/775,834,q=9/835,884,q=8/885,924,q=7/925,954,q=6/955,975,q=5"
ffmpeg -v error -y -i $in -c:v libx264 -preset slow -crf $crf -x264-params "keyint=$N:min-keyint=$N:scenecut=0:ipratio=1:pbratio=1:aq-mode=0:mbtree=0:qcomp=1.0:zones=$Z" -pix_fmt yuv420p $out
ls -la $out | awk '{print $5}'
ffmpeg -v error -i $out -f rawvideo -pix_fmt rgb24 - | python3 -c "
import sys,numpy as np
d=np.frombuffer(sys.stdin.buffer.read(),np.uint8).reshape(-1,480,1320,3).astype(np.int16)
st=np.abs(np.diff(d,axis=0)).mean((1,2,3)); w=np.abs(d[-1]-d[0]).mean()
print('frames',len(d),'wrap',round(w,3),'med',round(float(np.median(st)),3),'ratio',round(w/np.median(st),2),'max',round(float(st.max()),3),'at',int(st.argmax()))"
