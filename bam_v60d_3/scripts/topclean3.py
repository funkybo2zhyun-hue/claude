# topclean3.py : the repainted top band left speckle above the transformer (x 1198-1325). Run once, after edgefix.py:
# the gap becomes the dark cross-arm itself, the uprights behind it run straight up as drawn
import cv2,numpy as np
H_=12; o=cv2.imread('tmp/plate_old.png').astype(np.float32); p=cv2.imread('tmp/plate.png').astype(np.float32); q=p.copy()
q[:H_,1254:1325]=o[12:13,1254:1325]                                  # straight uprights
dk=np.array([40,30,20],np.float32); yy,xx=np.mgrid[0:14,1180:1262].astype(np.float32)
m=np.clip(xx-(1201-.25*(12-yy)*0-(yy*0))-0,0,1)*np.clip(13.4-yy,0,1); sh=dk*(1+.35*np.clip((yy-9)/4,0,1))[...,None]
q[:14,1180:1262]=q[:14,1180:1262]*(1-m[...,None])+sh*m[...,None]
g=cv2.GaussianBlur(q[:14,1190:1330],(0,0),.6); w=np.ones((14,140,1),np.float32); w[13]=.0; w[:,:8]=0; w[:,-3:]=0; q[:14,1190:1330]=q[:14,1190:1330]*(1-w)+g*w
cv2.imwrite('tmp/plate.png',q.round().clip(0,255).astype(np.uint8))
