# v02 prep A: fine sky matte (foliage gaps), red far lights
import numpy as np,cv2,pickle
P8=cv2.cvtColor(cv2.imread('plate_2640x960.png'),cv2.COLOR_BGR2RGB); P=P8.astype(np.float32)
H,W=P.shape[:2]; yy,xx=np.mgrid[:H,:W]
sky=cv2.imread('masks/sky.png',0)>127
sk=np.load('masks/_skyline_y.npy'); towers=cv2.imread('masks/far_towers.png',0)>127
thin=cv2.imread('masks/static_thin_objects.png',0)>127
def nconv(img,w,s):
    a=cv2.GaussianBlur(img*w[...,None],(0,0),s); b=cv2.GaussianBlur(w,(0,0),s); return a/np.maximum(b,1e-6)[...,None],b
ref=np.zeros_like(P); have=np.zeros((H,W),np.float32); kw=(sky&~thin).astype(np.float32)
for s in (10,20,40,80,160):
    m,b=nconv(P,kw,s); w=np.clip(b/0.2,0,1)*(1-have); ref+=m*w[...,None]; have+=w
ref/=np.maximum(have,1e-6)[...,None]
d=np.sqrt(((P-ref)**2).sum(-1))
br=P[...,2]-P[...,0]; brr=ref[...,2]-ref[...,0]
# sky-likeness: close to the local sky colour and keeps the sky's blue>red balance
Yp=P@[0.3,0.59,0.11]; Yr=ref@[0.3,0.59,0.11]
a_col=np.clip((Yp/np.maximum(Yr,1)-0.45)/0.25,0,1)*np.clip(1-(Yp-Yr*1.25)/10,0,1)
a_hue=np.clip(np.maximum((br-2)/6,(br-brr+6)/4),0,1)*np.clip(br/2,0,1)
zone=cv2.dilate(sky.astype(np.uint8),np.ones((121,121),np.uint8))>0
zone&=~sky&(yy<np.where(xx<1000,560,500))&~towers&~cv2.dilate(thin.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)
af=np.where(zone,a_col*a_hue,0).astype(np.float32)
af=np.minimum(af,cv2.GaussianBlur(af,(0,0),0.7)*1.6)       # drop isolated single specks
# local sky estimate from confident sky pixels (gaps included), then catch thin dark tips the first pass let through
conf=np.maximum(sky.astype(np.float32),(af>0.95).astype(np.float32))*(~thin)
loc=np.zeros_like(P); hv=np.zeros((H,W),np.float32)
for s_ in (3,6,12,24,48,96):
    m_,b_=nconv(P,conf,s_); w_=np.clip(b_/0.2,0,1)*(1-hv); loc+=m_*w_[...,None]; hv+=w_
loc/=np.maximum(hv,1e-6)[...,None]
Yl=loc@[0.3,0.59,0.11]; bl_=loc[...,2]-loc[...,0]
fg=np.maximum(np.clip((Yl-Yp-4)/10,0,1),np.clip((bl_-br-4)/6,0,1)*np.clip((Yl-Yp+8)/8,0,1))
fg=np.maximum(fg,np.clip((Yp-Yl-10)/10,0,1)*np.clip((bl_-br-2)/4,0,1))     # lit (brighter, warmer) frond edges
af=np.where(zone,np.minimum(af,1-fg),0).astype(np.float32)
skyA=np.maximum(sky.astype(np.float32),af)
np.save('stage3/skyloc.npy',loc.astype(np.float32))
np.save('stage3/skyA.npy',skyA)
# red far lights: compact red blobs above the skyline zone
r=(P[...,0]-np.maximum(P[...,1],P[...,2]))
rm=(r>14)&(yy>420)&(yy<650)&(xx>1700)
n,lab,st,cen=cv2.connectedComponentsWithStats(rm.astype(np.uint8),8)
blobs=[(int(cen[i][0]),int(cen[i][1]),int(st[i,4]),st[i,:4].tolist()) for i in range(1,n) if st[i,4]>=6]
print('red blobs',blobs)
o=P8.copy(); o[skyA>0.5]=(0.5*o[skyA>0.5]+[120,0,0]).astype(np.uint8)
for x,y,a,bb in blobs: cv2.rectangle(o,(bb[0]-3,bb[1]-3),(bb[0]+bb[2]+3,bb[1]+bb[3]+3),(0,255,0),1)
cv2.imwrite('stage3/_skyA_palm.png',cv2.cvtColor(cv2.resize(o[340:620,2330:2640],None,fx=3,fy=3,interpolation=cv2.INTER_NEAREST),cv2.COLOR_RGB2BGR))
cv2.imwrite('stage3/_skyA_tree.png',cv2.cvtColor(cv2.resize(o[380:620,0:230],None,fx=3,fy=3,interpolation=cv2.INTER_NEAREST),cv2.COLOR_RGB2BGR))
cv2.imwrite('stage3/_skyA_all.jpg',cv2.cvtColor(cv2.resize(o,(1320,480)),cv2.COLOR_RGB2BGR))
for (x,y) in [] and [(100,463),(60,470),(130,520),(2480,400),(2520,380),(2470,420)]:
    print((x,y),'P',P[y,x],'ref',ref[y,x].round(1),'d',round(float(d[y,x]),1),'br',br[y,x],'brr',round(float(brr[y,x]),1),'zone',zone[y,x],'sk',sk[x],'tow',towers[y,x],'af',af[y,x])
np.save('stage3/skyref.npy',ref.astype(np.float32))
