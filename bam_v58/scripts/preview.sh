# HAP -> one long GOP preview; quality rises smoothly over the last frames so the loop point stays invisible
# usage: bash scripts/preview.sh in.mov out.mp4 ramp_frames/2 crf
Z=$(python -c "
q=[]; n=$3
for i in range(n): a=3808-2*n+i*2; q.append('%d,%d,b=%.3f'%(a,a+1,5**((i+1)/n)))
print('0,1,q=1/1000,1950,b=0.88/'+'/'.join(q))")
ffmpeg -y -v error -i $1 -vf scale=1320:480:flags=lanczos:out_color_matrix=bt709:out_range=tv,format=yuv420p -c:v libx264 -preset slow -crf $4 -x264-params "keyint=4000:min-keyint=4000:scenecut=0:bframes=0:ref=4:mbtree=0:ipratio=1:qcomp=1:aq-mode=0:deadzone-inter=3:deadzone-intra=6:qpmin=0:zones=$Z" -colorspace bt709 -color_primaries bt709 -color_trc bt709 -movflags +faststart $2
