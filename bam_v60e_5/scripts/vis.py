# visibility: 440x160, 3 s apart, area changed at several definitions
import cv2,numpy as np,sys
c=cv2.VideoCapture(sys.argv[1]); th=[]
while True:
    ok,x=c.read()
    if not ok: break
    th.append(cv2.resize(x,(440,160),interpolation=cv2.INTER_AREA))
th=np.stack(th).astype(np.float32); n=len(th); g=th@np.array([.114,.587,.299],np.float32)
for nm,a in (('rgbmax',th),('luma',g[...,None])):
    for k in (6,8,10,12,15):
        r=[(np.abs(a[(i+180)%n]-a[i]).max(-1)>=k).mean() for i in range(0,n,20)]; print(nm,k,'mean %.3f min %.3f max %.3f'%(np.mean(r),np.min(r),np.max(r)))
