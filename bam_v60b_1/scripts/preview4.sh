# $1 in $2 out $3 crf $4 head $5 tail $6 k $7 aq $8 preset $9 extra
Z=$(python -c "
h,t,k,e,s=$4,$5,$6,3808,4; w=lambda x:k**((1+__import__('math').cos(3.14159265*x))/2)
q=['1,3,b=%.3f'%w(0)]+['%d,%d,b=%.3f'%(i,i+s-1,w(i/h)) for i in range(4,h,s)]+['%d,%d,b=%.3f'%(i,i+s-1,w((e-i-s)/t)) for i in range(e-t,e,s)]
print('0,0,q=1/'+'/'.join(q))")
ffmpeg -nostdin -y -v error -i $1 -c:v libx264 -preset $8 -crf $3 -x264-params "keyint=4000:min-keyint=4000:scenecut=0:bframes=0:mbtree=0:ipratio=1:qcomp=1:aq-mode=1:aq-strength=$7:no-fast-pskip=1:no-dct-decimate=1:qpmin=0:$9:zones=$Z" -colorspace bt709 -color_primaries bt709 -color_trc bt709 -movflags +faststart $2
