# preview7.sh src.mp4 out.mp4 crf : 3 b-frames, strong quality at both ends of the loop
P=~/video-tools/venv/Scripts/python.exe
Z=$($P -c "
import math
w=lambda x:10**((1+math.cos(math.pi*x))/2)
q=['%d,%d,b=%.3f'%(i,i+3,w(i/40)) for i in range(4,40,4)]+['%d,%d,b=%.3f'%(i,i+3,w((3804-i)/190)) for i in range(3618,3808,4)]
print('0,3,b=10/'+'/'.join(q))" | tr -d '\r')
ffmpeg -nostdin -y -v error -i $1 -c:v libx264 -preset veryslow -crf $3 -x264-params "keyint=4000:min-keyint=4000:scenecut=0:bframes=3:b-pyramid=none:ref=5:mbtree=0:ipratio=1:pbratio=1:qcomp=1:aq-mode=1:aq-strength=0.3:deadzone-inter=4:deadzone-intra=4:no-fast-pskip=1:no-dct-decimate=1:zones=$Z" -colorspace bt709 -color_primaries bt709 -color_trc bt709 -movflags +faststart $2
echo "crf $3 $(stat -c %s $2)"; $P scripts/qc57.py $2 1320 480 | tee tmp/qc_prev.txt
