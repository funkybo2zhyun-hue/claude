#!/bin/bash
# tc.sh in.mp4 out.mp4 crf : re-encode loop with single GOP + ramped zones, report size + decoded wrap
in=$1; out=$2; crf=$3; N=976
Z="0,10,q=15/11,40,q=17/41,80,q=20/895,934,q=20/935,964,q=17/965,975,q=14"
ffmpeg -v error -y -i $in -c:v libx264 -preset slow -crf $crf -x264-params "keyint=$N:min-keyint=$N:scenecut=0:ipratio=1:pbratio=1:aq-mode=0:mbtree=0:qcomp=1.0:zones=$Z" -pix_fmt yuv420p $out
ls -la $out | awk '{print $5}'
ffmpeg -v error -i $out -f rawvideo -pix_fmt rgb24 - | python3 -c "
import sys,numpy as np
d=np.frombuffer(sys.stdin.buffer.read(),np.uint8).reshape(-1,480,1320,3).astype(np.int16)
st=np.abs(np.diff(d,axis=0)).mean((1,2,3)); w=np.abs(d[-1]-d[0]).mean()
print('frames',len(d),'wrap',round(w,3),'med',round(float(np.median(st)),3),'ratio',round(w/np.median(st),2),'max',round(float(st.max()),3),'at',int(st.argmax()))"
