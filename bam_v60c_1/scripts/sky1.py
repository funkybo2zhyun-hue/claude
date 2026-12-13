# sky mask (flood fill on the wire-free plate), cloudless sky gradient, glass mask
import sys; sys.path.insert(0,'scripts'); from geo1 import *
import pickle
D=pickle.load(open('tmp/layers.pkl','rb')); b=D['base']; I=D['I']; b8=cv2.GaussianBlur(b,(0,0),.6); b8=(b8*255).clip(0,255).astype(np.uint8)
m=np.zeros((H+2,W+2),np.uint8)
seeds=[(1200,60),(1200,200),(1220,150),(1195,170),(1190,115),(1283,290),(1283,340),(1283,150),(1395,18),(1440,18),(1460,18),(1510,20),(1530,15),(1500,135),(1510,120),(1530,165),(1545,160),(765,25),(800,20),(840,15),(870,10),(760,45),(790,45),(1060,10),(1500,40),(1410,16),(1500,28)]
for s in seeds: cv2.floodFill(b8.copy(),m,s,0,(4,4,4),(4,4,4),4|cv2.FLOODFILL_MASK_ONLY|(255<<8))
k=(m[1:-1,1:-1]>0); reg=np.zeros((H,W),bool); reg[0:360,700:1560]=1; k&=reg
k=cv2.morphologyEx(k.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8)); 
cv2.imwrite('tmp/sky_raw.png',k*255)
v=(b*255).clip(0,255).astype(np.uint8); v[k>0]=(v[k>0]*.4+np.array([0,0,255])*.6).astype(np.uint8); cv2.imwrite('tmp/s1.png',cv2.resize(v[0:380,720:1560],None,fx=2,fy=2))
lum=b@np.array([.0722,.7152,.2126],np.float32); yy,xx=np.mgrid[0:H,0:W].astype(np.float32)
P_=lambda *p:pm(poly(*p))>.5
inn=P_((1159,104),(1292,104),(1292,208),(1166,208),(1159,190))|P_((1273,270),(1293,270),(1293,330),(1273,330))|P_((1112,0),(1370,0),(1370,20),(1112,20))
k=(k>0)&(xx<1296.2)&(xx>1030)&((yy<214)|(xx>1270)) | inn | ((k>0)&(xx>1296)&(xx<1378)&(yy<27)) 
k=k|P_((1290,-2),(1377,-2),(1377,25.5),(1333,25.5),(1326.5,45.5),(1290,45.5))
# left window
lw=P_((781,-2),(874,-2),(874,23.5),(817,23.5),(813,30),(809,50.5),(733,50.5),(733,41)); mic=P_((755,52),(756,44),(762,41),(769,43),(774,52)); k=k|(lw&~mic&(lum>.18))
k=np.where(xx<1030,(lw&~mic),k)
k=cv2.morphologyEx(k.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
S=cv2.GaussianBlur(cv2.erode(k,np.ones((3,3),np.uint8)).astype(np.float32),(0,0),.7)
S=np.clip(S*1.05,0,1)
# gaps between the still cables, upper right: soft matte from their own darkness
g1=pm(poly((1378,8),(1478,8),(1478,25.5),(1378,25.5)))+pm(poly((1494,8),(1552,8),(1552,28),(1494,28)))+pm(poly((1498,112),(1551,112),(1551,166),(1520,160),(1498,172)))
c=b/(b.max(-1,keepdims=True)+1e-4); purple=np.clip((b[...,2]-b[...,1])/.06,0,1)
S=np.maximum(S,np.clip(g1,0,1)*np.clip((lum-.26)/.14,0,1)*np.maximum(purple,(yy<30)*1.))
ok=(S>.98)&(xx>1100)&(xx<1294)&((yy<100)|(yy>196)&(yy<262)); y=np.arange(H)/300.
G=np.stack([np.polyval(np.polyfit(yy[ok]/300,b[ok][:,c],2),y) for c in range(3)],-1); G[285:]=G[285]; G[:8]=G[8]
print((G[[0,60,120,200,280]]*255).round()); cv2.imwrite('tmp/sky.png',(S*255).astype(np.uint8)); np.savez('tmp/sky.npz',S=S.astype(np.float32),G=G.astype(np.float32))
v=(b*255); v=v*(1-S[...,None]*.7)+S[...,None]*.7*np.array([0,0,255]); cv2.imwrite('tmp/s1.png',cv2.resize(v[0:380,720:1560].clip(0,255).astype(np.uint8),None,fx=2,fy=2))
