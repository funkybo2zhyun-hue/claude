import cv2,numpy as np
rd=lambda p: cv2.imdecode(np.fromfile(p,np.uint8),1)
a=rd('repo/bam_v55/final_5.png');b=rd('repo/bam_v61/final_5.png');print(b.shape)
d=np.abs(a.astype(int)-b).max(-1); n,l,s,c=cv2.connectedComponentsWithStats(cv2.dilate((d>6).astype(np.uint8),np.ones((15,15))))
for r in s[1:]:
    if r[4]>400: print(r)
cv2.imwrite('tmp/full.png',cv2.resize(b,None,fx=.7,fy=.7,interpolation=3))
g=lambda o,x0,y0,x1,y1,f: cv2.resize(np.clip(o[y0:y1,x0:x1]*1.3+6,0,255).astype(np.uint8),None,fx=f,fy=f,interpolation=2)
cv2.imwrite('tmp/L.png',np.hstack([g(a,0,380,460,960,1.7),g(b,0,380,460,960,1.7)]))
cv2.imwrite('tmp/R.png',np.vstack([g(a,1540,590,1860,830,5),g(b,1540,590,1860,830,5)]))
