import sys; sys.path.insert(0,'scripts'); from geo1 import *
import torch, os, pickle
I=rd('tmp/final_1.png').astype(np.float32)/255; lu=lambda a:a@np.array([.0722,.7152,.2126],np.float32)
lama=torch.jit.load(os.path.expanduser('~/video-tools/lama/big-lama.pt'),map_location='cuda').eval()
def inp(img,mask,pad=96):
    ys,xs=np.nonzero(mask>0.02); y0,y1=max(0,ys.min()-pad),min(H,ys.max()+pad); x0,x1=max(0,xs.min()-pad),min(W,xs.max()+pad)
    c=img[y0:y1,x0:x1]; m=(mask[y0:y1,x0:x1]>0.02).astype(np.float32); h,w=m.shape
    ph,pw=(-h)%8,(-w)%8; c2=np.pad(c,((0,ph),(0,pw),(0,0)),'reflect'); m2=np.pad(m,((0,ph),(0,pw)),'reflect')
    with torch.no_grad(): o=lama(torch.tensor(c2[...,::-1].copy()).permute(2,0,1)[None].cuda(),torch.tensor(m2)[None,None].cuda())
    o=o[0].permute(1,2,0).float().cpu().numpy()[:h,:w,::-1]; a=np.maximum(cv2.GaussianBlur(m,(0,0),0.8),m)[...,None]
    r=img.copy(); r[y0:y1,x0:x1]=c*(1-a)+o*a; return r
def dil(m,r): return cv2.dilate(m,cv2.getStructuringElement(2,(2*r+1,2*r+1)))
yy,xx=np.mgrid[0:H,0:W].astype(np.float32); lumI=lu(I)
Q_={};dist={};sp={}
for k,(p,h,a,c,r) in WIRES.items():
    q,s,ln=snap(lumI,p,r); Q_[k]=(q,ln); D=np.full((H,W),1e3,np.float32); Sm=np.zeros((H,W),np.float32); P=420
    x0,y0=np.maximum(q.min(0)-P,0).astype(int); x1,y1=(q.max(0)+P).astype(int); x1=min(x1,W);y1=min(y1,H)
    g=torch.tensor(np.stack([xx[y0:y1:2,x0:x1:2],yy[y0:y1:2,x0:x1:2]],-1).reshape(-1,2)).cuda(); d,ix=torch.cdist(g,torch.tensor(q,dtype=torch.float32).cuda()).min(1)
    f=lambda v:cv2.resize(v.cpu().numpy().astype(np.float32).reshape(len(range(y0,y1,2)),-1),(x1-x0,y1-y0))
    D[y0:y1,x0:x1]=f(d); Sm[y0:y1,x0:x1]=f(torch.tensor(s).cuda()[ix]/ln)
    x0,y0=np.maximum(q.min(0)-30,0).astype(int); x1,y1=(q.max(0)+30).astype(int); g=torch.tensor(np.stack([xx[y0:y1,x0:x1],yy[y0:y1,x0:x1]],-1).reshape(-1,2)).cuda(); d,ix=torch.cdist(g,torch.tensor(q,dtype=torch.float32).cuda()).min(1)
    sh=xx[y0:y1,x0:x1].shape; D[y0:y1,x0:x1]=d.cpu().numpy().reshape(sh); Sm[y0:y1,x0:x1]=(torch.tensor(s).cuda()[ix]/ln).cpu().numpy().reshape(sh); dist[k]=D; sp[k]=Sm
band=np.zeros((H,W),np.float32)
for k in WIRES:
    h=WIRES[k][1]+(1.5 if WIRES[k][4] else 0); band=np.maximum(band,np.clip(h+.5-dist[k],0,1))
# the bundle's own outline: everything dark between its two edges
bm=(band>.02).astype(np.float32); bg0=inp(I,dil(bm,2)); df=np.abs(I-bg0).max(-1); al=np.clip((df-.035)/.06,0,1)*band
bgw=inp(I,dil((al>.12).astype(np.float32),2)); df=np.abs(I-bgw).max(-1); al=np.clip((df-.02)/.07,0,1)*dil(band,1)
al=cv2.morphologyEx(al.astype(np.float32),cv2.MORPH_CLOSE,cv2.getStructuringElement(2,(3,3)))
al=np.clip(cv2.GaussianBlur(al,(0,0),.6)*1.1,0,1)*np.clip(cv2.GaussianBlur(dil(band,1),(0,0),.8)*1.2,0,1)
# over anything light the matte is only what is really darker than the light behind it (plus the gold edge light of the strand itself)
bs=cv2.GaussianBlur(cv2.dilate(lu(bgw).astype(np.float32),np.ones((3,3),np.uint8)),(0,0),1.5); dkk=np.clip((.86*bs-lumI)/(.50*bs+1e-3),0,1); rb=I[...,2]-I[...,0]; gold=np.clip((rb-.24)/.12,0,1)*(lumI<bs*1.02)*(lumI<.75)
near=np.zeros((H,W),np.float32)
for k in WIRES: near=np.maximum(near,np.clip((WIRES[k][1]+(1.5 if WIRES[k][4] else 0)+2.6-dist[k])/1.6,0,1))
ad=cv2.morphologyEx(np.maximum(dkk,gold*.9).astype(np.float32),cv2.MORPH_CLOSE,cv2.getStructuringElement(2,(3,3)))*near; core2=np.zeros((H,W),np.float32)
for k in WIRES: core2=np.maximum(core2,np.clip(WIRES[k][1]-1-dist[k],0,1))
pair=((xx>1185)&(xx<1300)&(yy>440)&(yy<525)).astype(np.float32); ad=np.maximum(ad,cv2.morphologyEx(ad,cv2.MORPH_CLOSE,cv2.getStructuringElement(2,(7,7)))*core2*pair); ad=np.clip(cv2.GaussianBlur(ad,(0,0),.6)*1.12,0,1)
br=np.clip((bs-.26)/.10,0,1); roof=(xx>1160)&(xx<1268)&(yy>208)&(yy<232); al=al*(1-br)+ad*br
al=np.where(roof,al*np.clip((3.9-np.minimum(dist['E'],np.minimum(dist['B'],dist['A'])))/1.2,0,1),al)
# between the strands of the thick bundle nothing must open up
core=np.maximum(np.clip(22-dist['H'],0,1),np.clip(8-dist['I'],0,1))*(lumI<.22); al=np.maximum(al,cv2.GaussianBlur(cv2.morphologyEx(core.astype(np.float32),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8)),(0,0),.6))
WA=al.astype(np.float32); base=bgw.copy()
# ---- cloth
L={}
for n,f,po in (('flag1',FLAG1,POLE1),('flag2',FLAG2,POLE2)):
    m=pm(f); L[n]=np.clip(cv2.GaussianBlur(dil(m,1),(0,0),.6),0,1)
    L[n+'p']=cv2.GaussianBlur(pm(po),(0,0),.4)
post=pm(poly((1556.5,560),(1600,560),(1600,720),(1556.5,720))); L['post']=cv2.GaussianBlur(post,(0,0),.4)
cm=np.maximum(L['flag1'],L['flag2']*(1-post)); base2=inp(base,np.maximum(dil((cm>.02).astype(np.float32),7)*(1-post)*(1-dil(pm(poly((1735,534),(1800,600),(1800,610),(1735,545))),2)),0)); base=base2; base[594:624,1684:1693]=base[594:624,1693:1694]
L['flag2c']=np.where((xx>1553)[...,None],I[:,1553:1554],I)      # cloth runs on behind the post
aw=((xx>414)&(xx<757)&(yy>545)&(yy<577)).astype(np.float32); L['aw_bg']=inp(I,((xx>414)&(xx<757)&(yy>553)&(yy<579)).astype(np.float32),60)
pickle.dump(dict(I=I,base=base,L=L,WA=WA,Q=Q_,dist={k:np.minimum(v,1e3) for k,v in dist.items()},sp=sp),open('tmp/layers.pkl','wb'),4)
cv2.imwrite('tmp/base.png',(base*255).round().clip(0,255).astype(np.uint8)); cv2.imwrite('tmp/alpha.png',(np.maximum(WA,cm)*255).astype(np.uint8))
cv2.imwrite('tmp/awbg.png',(L['aw_bg']*255).round().clip(0,255).astype(np.uint8))
