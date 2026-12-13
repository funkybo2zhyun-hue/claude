import cv2,numpy as np,sys
rd=lambda p: cv2.imdecode(np.fromfile(p,np.uint8),1)
b=rd('repo/bam_v61/final_5.png'); x0,y0,x1,y1=map(int,sys.argv[1:5]); f=float(sys.argv[5]); g=cv2.resize(np.clip(b[y0:y1,x0:x1]*1.35+8,0,255).astype(np.uint8),None,fx=f,fy=f,interpolation=2)
st=int(sys.argv[7])
for x in range((x0//st+1)*st,x1,st): cv2.line(g,(int((x-x0)*f),0),(int((x-x0)*f),8),(0,255,0),1); cv2.putText(g,str(x),(int((x-x0)*f)+2,14),0,.42,(0,255,0),1)
for y in range((y0//st+1)*st,y1,st): cv2.line(g,(0,int((y-y0)*f)),(8,int((y-y0)*f)),(0,255,0),1); cv2.putText(g,str(y),(10,int((y-y0)*f)+4),0,.42,(0,255,0),1)
cv2.imwrite(sys.argv[6],g)
