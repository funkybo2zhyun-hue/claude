# HAP -> one long GOP preview; quality rises smoothly towards the loop point from both sides so it stays invisible
# usage: bash scripts/preview.sh in.mov out.mp4 ramp_frames/2 crf [peak]
Z=$(python -c "
n=$3; k=${5:-5}; e=3808; w=lambda x:k**((1+__import__('math').cos(3.14159*x))/2)
q=['%d,%d,b=%.3f'%(1+i*2,2+i*2,w(i/n)) for i in range(n)]+['%d,%d,b=%.3f'%(e-2*n+i*2,e-2*n+i*2+1,w(1-(i+1)/n)) for i in range(n)]
print('0,0,q=1/'+'/'.join(q))")
ffmpeg -y -v error -i $1 -vf scale=1320:480:flags=lanczos:out_color_matrix=bt709:out_range=tv,format=yuv420p -c:v libx264 -preset slow -crf $4 -x264-params "keyint=4000:min-keyint=4000:scenecut=0:bframes=0:ref=4:mbtree=0:ipratio=1:qcomp=1:aq-mode=0:deadzone-inter=3:deadzone-intra=6:qpmin=0:zones=$Z" -colorspace bt709 -color_primaries bt709 -color_trc bt709 -movflags +faststart $2
