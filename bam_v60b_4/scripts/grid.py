import sys,cv2,numpy as np
p,x0,y0,x1,y1,s,o=sys.argv[1],*map(int,sys.argv[2:6]),float(sys.argv[6]),sys.argv[7]; st=int(sys.argv[8]) if len(sys.argv)>8 else 50
a=cv2.imread(p)[y0:y1,x0:x1].astype(np.float32)/255; a=(np.clip(a,0,1)**.6*255).astype(np.uint8); a=cv2.resize(a,None,fx=s,fy=s,interpolation=3)
for x in range((x0+st-1)//st*st,x1,st): X=int((x-x0)*s); cv2.line(a,(X,0),(X,a.shape[0]),(90,200,90),1); cv2.putText(a,str(x),(X+2,11),0,.4,(120,255,255),1)
for y in range((y0+st-1)//st*st,y1,st): Y=int((y-y0)*s); cv2.line(a,(0,Y),(a.shape[1],Y),(90,200,90),1); cv2.putText(a,str(y),(2,Y-2),0,.4,(120,255,255),1)
cv2.imwrite(o,a)
