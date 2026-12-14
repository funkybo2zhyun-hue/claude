import sys; sys.path.insert(0,'scripts'); from geo2 import *
import torch,os,pickle
I=rd('tmp/plate/final_2_v61.png').astype(np.float32)/255; lu=lambda a:a@np.array([.0722,.7152,.2126],np.float32)
src=open('../loop_v59b_1/scripts/prep1b.py',encoding='utf8').read(); exec(src[src.index('lama='):src.index("# the bundle's own outline")])
sk=np.zeros((H,W),np.float32)
for p in SKYP: sk=np.maximum(sk,pm(p))
g=cv2.GaussianBlur(I,(0,0),.7); K=cv2.getStructuringElement(2,(21,21)); ref=cv2.copyMakeBorder(g,24,0,0,0,cv2.BORDER_REPLICATE)
bh=(cv2.morphologyEx(ref,cv2.MORPH_CLOSE,K)-ref)[24:].max(-1)
hard=((yy<125)&(xx>1086)&(xx<1262)|(xx>1050)&(yy<32)).astype(np.float32)                           # crossarm, insulator tangle
m=(bh>.05)&(sk>.02)&(xx>895)|((sk>.02)&(hard>0)&(lumI<.17)); m=cv2.morphologyEx(m.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((5,5),np.uint8)); m=cv2.dilate(m,cv2.getStructuringElement(2,(5,5)))
sky0=inp(I,np.maximum(m*(sk>.02),(band>.02)*(sk>0)).astype(np.float32))                             # painted sky without wires
bg=inp(I,dil((band>.02).astype(np.float32),2)*(sk<.5)); df=np.abs(I-bg).max(-1); al=np.clip((df-.035)/.07,0,1)*band
_g=np.maximum(np.clip((9-dist['H2'])/2,0,1),np.maximum(np.clip((5-dist['H3'])/2,0,1),np.clip((8-dist['U1'])/2,0,1))); al=np.where((xx>1370)&(xx<1458)&(yy>165)&(yy<262),al*_g,al); band=np.where((xx>1370)&(xx<1458)&(yy>165)&(yy<262),band*(_g>.02),band).astype(np.float32)
bg=inp(I,dil((al>.12).astype(np.float32),2)*(sk<.98)); df=np.abs(I-bg).max(-1); al=np.clip((df-.025)/.08,0,1)*dil(band,1)
al=cv2.morphologyEx(al.astype(np.float32),cv2.MORPH_CLOSE,cv2.getStructuringElement(2,(3,3)))
core=np.clip(13-dist['H2'],0,1)*(lumI<.30); al=np.maximum(al,cv2.GaussianBlur(cv2.morphologyEx(core.astype(np.float32),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8)),(0,0),.6))
c3=np.clip(4.2-dist['D3'],0,1)*np.clip((.30-lumI)/.08,0,1)*(yy>270)*(yy<330); al=np.maximum(al,c3); al=np.clip(cv2.GaussianBlur(al.astype(np.float32),(0,0),.6)*1.1,0,1)
cl=cv2.GaussianBlur(cv2.morphologyEx(ref,cv2.MORPH_CLOSE,K)[24:],(0,0),5); S_=.6*cv2.GaussianBlur(sky0,(0,0),2)+.4*cl        # light level of the sky behind each strand
r_=(I/(S_+.015)).max(-1); as_=np.clip((.86-r_)/.40,0,1); bb=np.clip((.88-I[...,0]/(S_[...,0]+.01))/.36,0,1); as_=np.maximum(as_,bb*np.clip((185-yy)/30,0,1)); dk=cv2.dilate((as_>.45).astype(np.uint8),np.ones((5,5),np.uint8))
th=(I-cv2.morphologyEx(I,cv2.MORPH_OPEN,np.ones((7,7),np.uint8)))[...,2]; gold=np.clip((th-.05)/.08,0,1)*np.clip((I[...,2]-I[...,0])/.06,0,1)*dk*(yy<170)*(xx>1196); as_=np.maximum(as_,gold)
as_=np.clip(cv2.GaussianBlur(as_.astype(np.float32),(0,0),.5)*1.08,0,1)*np.clip(cv2.GaussianBlur(cv2.dilate(m,np.ones((3,3),np.uint8)).astype(np.float32),(0,0),.7)*1.3,0,1)
nn,lb,st,_=cv2.connectedComponentsWithStats((as_*sk>.25).astype(np.uint8)); small=np.isin(lb,np.nonzero(st[:,4]<40)[0]); as_*=1-cv2.dilate(small.astype(np.uint8),np.ones((3,3),np.uint8))*(lb==0)*0-small*1.
as_=np.maximum(as_,cv2.GaussianBlur((np.clip((.23-lumI)/.08,0,1)*((xx>1186)&(xx<1264)&(yy>258)&(yy<342))).astype(np.float32),(0,0),.5))
_e=((cv2.dilate((sk>.01).astype(np.uint8),np.ones((3,3),np.uint8))>0)&(cv2.erode(sk,np.ones((5,5),np.uint8))<.99)&(yy<462)&(xx>895)).astype(np.float32)
as_=np.clip(np.maximum(as_,cv2.GaussianBlur((np.clip((.27-lumI)/.08,0,1)*_e).astype(np.float32),(0,0),.4)),0,1)
_s=(yy>118)&(yy<177)&(xx>1046)&(xx<1103); as_=np.where(_s,as_*np.clip((np.where(yy<160,3.1,4.2)-np.minimum(np.minimum(dist['L14'],dist['L15']),dist['L16']))/1.2,0,1),as_)          # cloud scraps beside the drop wires stay out of the wire layer
WA=np.where(sk>.004,np.maximum(as_,al*(1-sk)),np.maximum(al,as_*_e)).astype(np.float32)
base=bg*(1-sk[...,None])+sky0*sk[...,None]
pickle.dump(dict(I=I,base=base,bg=bg,sky0=sky0,WA=WA,SK=sk,Q=Q_,dist={k:np.minimum(v,1e3) for k,v in dist.items()},sp=sp),open('tmp/layers.pkl','wb'),4)
u=lambda a:(a*255).round().clip(0,255).astype(np.uint8)
cv2.imwrite('tmp/base.png',u(base)); cv2.imwrite('tmp/alpha.png',u(WA)); v=I.copy()
for k,(q,_) in Q_.items(): cv2.polylines(v,[np.round(q*8).astype(np.int32)],False,(0,1,0),1,cv2.LINE_AA,3)
cv2.imwrite('tmp/trace.png',u(v)); v=I.copy()*.6; v[...,2]+=sk*.4; cv2.imwrite('tmp/skm.png',u(v))
