# what is behind the awning edges when the cloth lifts
import sys; sys.path.insert(0,'scripts'); from geo2 import *; from flaps2 import FLAPS
import torch,os
I=rd('tmp/plate/final_2_v61.png').astype(np.float32)/255; src=open('../loop_v59b_1/scripts/prep1b.py',encoding='utf8').read(); exec(src[src.index('lama='):src.index("def dil")])
o=I
for rod,hem,amp,*_ in FLAPS:
    h=np.array(hem,float); X=np.arange(int(h[0,0]),int(h[-1,0])+1); hy=PchipInterpolator(*h.T)(X); m=np.zeros((H,W),np.uint8); cv2.fillPoly(m,[np.round(np.r_[np.c_[X,hy-amp-5],np.c_[X,hy+3.5][::-1]]).astype(np.int32)],1); o=inp(o,m.astype(np.float32),70)
cv2.imwrite('tmp/flapbg.png',(o*255).clip(0,255).round().astype(np.uint8))
