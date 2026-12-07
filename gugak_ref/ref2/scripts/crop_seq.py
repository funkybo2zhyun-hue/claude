# LED-box crops every N frames across a range (visual check of LED content motion)
import cv2, sys, numpy as np
src,out,a,b,step,x0,y0,x1,y1=sys.argv[1],sys.argv[2],*map(int,sys.argv[3:10])
cap=cv2.VideoCapture(src); cap.set(cv2.CAP_PROP_POS_FRAMES,max(0,a-60)); i=max(0,a-60)
# seek can be inexact on VP9; decode forward and trust frame count from a keyframe? decode from 0 for exactness
cap=cv2.VideoCapture(src); i=0; cells=[]
while i<=b:
    ok,f=cap.read()
    if not ok: break
    if i>=a and (i-a)%step==0:
        c=f[y0:y1,x0:x1]; s=640/c.shape[1]; c=cv2.resize(c,None,fx=s,fy=s,interpolation=cv2.INTER_AREA)
        cv2.putText(c,f"f{i}",(4,16),cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,255,255),1); cells.append(c)
    i+=1
while len(cells)%4: cells.append(np.zeros_like(cells[0]))
cv2.imwrite(out,np.vstack([np.hstack(cells[r:r+4]) for r in range(0,len(cells),4)]),[cv2.IMWRITE_JPEG_QUALITY,80])
