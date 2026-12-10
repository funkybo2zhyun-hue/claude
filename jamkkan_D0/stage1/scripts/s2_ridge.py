import cv2,numpy as np,sys
S=sys.argv[1]
p=cv2.imread('plate_2640x960.png').astype(np.float32)/255
y=0.2126*p[:,:,2]+0.7152*p[:,:,1]+0.0722*p[:,:,0]
k=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(11,11))
bh=cv2.morphologyEx(y,cv2.MORPH_BLACKHAT,k)
th=cv2.morphologyEx(y,cv2.MORPH_TOPHAT,k)
np.save(S+'/bh.npy',bh); np.save(S+'/th.npy',th)
v=np.zeros(p.shape,np.float32)
v[:,:,0]=np.clip(bh*12,0,1); v[:,:,2]=np.clip(th*5,0,1); v[:,:,1]=np.clip(th*2,0,1)
v=(v*255).astype(np.uint8)
for x in range(0,2640,50): cv2.line(v,(x,0),(x,960),(60,60,60) if x%100 else (0,140,0),1)
for yy in range(0,960,50): cv2.line(v,(0,yy),(2640,yy),(60,60,60) if yy%100 else (0,140,0),1)
for x in range(0,2640,100):
  for yy in range(0,700,100): cv2.putText(v,'%d,%d'%(x,yy),(x+2,yy+12),cv2.FONT_HERSHEY_SIMPLEX,0.35,(0,255,0),1)
for i in range(4): cv2.imwrite(S+'/r%d.jpg'%i,v[0:650,i*660:(i+1)*660])
