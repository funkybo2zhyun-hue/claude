import sys,cv2,numpy as np
p,o,x0,y0,x1,y1,s=sys.argv[1],sys.argv[2],*map(float,sys.argv[3:8]); g=float(sys.argv[8]) if len(sys.argv)>8 else 1.
a=cv2.imdecode(np.fromfile(p,np.uint8),1)[int(y0):int(y1),int(x0):int(x1)]; a=cv2.resize(a,None,fx=s,fy=s,interpolation=cv2.INTER_CUBIC); a=np.clip(a.astype(float)*g,0,255).astype(np.uint8)
st=50
for x in range(int(-(-x0//st)*st),int(x1),st): cv2.putText(a,str(x),(int((x-x0)*s),10),0,.36,(0,255,255),1); cv2.line(a,(int((x-x0)*s),12),(int((x-x0)*s),18),(0,255,255),1)
for y in range(int(-(-y0//st)*st),int(y1),st): cv2.putText(a,str(y),(0,int((y-y0)*s)+4),0,.36,(0,255,0),1)
cv2.imwrite(o,a)
