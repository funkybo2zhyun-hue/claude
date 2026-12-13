# lossless half-size -> one long GOP. usage: preview2.sh ll.mp4 out.mp4 crf head tail peak dzinter
# no P-skip and no coefficient dropping, so small changes are coded every frame and the quality ramp has nothing to "wake up"
Z=$(python -c "
h,t,k,e,s=$4,$5,$6,3808,4; w=lambda x:k**((1+__import__('math').cos(3.14159265*x))/2)
q=['1,3,b=%.3f'%w(0)]+['%d,%d,b=%.3f'%(i,i+s-1,w(i/h)) for i in range(4,h,s)]+['%d,%d,b=%.3f'%(i,i+s-1,w((e-i-s)/t)) for i in range(e-t,e,s)]
print('0,0,q=1/'+'/'.join(q))")
ffmpeg -y -v error -i $1 -c:v libx264 -preset slow -crf $3 -x264-params "keyint=4000:min-keyint=4000:scenecut=0:bframes=0:ref=4:mbtree=0:ipratio=1:qcomp=1:aq-mode=0:no-fast-pskip=1:no-dct-decimate=1:deadzone-inter=$7:deadzone-intra=6:qpmin=0:zones=$Z" -colorspace bt709 -color_primaries bt709 -color_trc bt709 -movflags +faststart $2
