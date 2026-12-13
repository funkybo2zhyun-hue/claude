import sys; sys.path.insert(0,'scripts'); from geo import *
import torch, os, pickle
I=rd('repo/bam_v55/final_5.png').astype(np.float32)/255
lama=torch.jit.load(os.path.expanduser('~/video-tools/lama/big-lama.pt'),map_location='cuda').eval()
def inp(img,mask,pad=96):
    """LaMa on the native-res crop round the mask; only masked pixels change"""
    ys,xs=np.nonzero(mask>0.02); 
    if len(ys)==0: return img.copy()
    y0,y1=max(0,ys.min()-pad),min(H,ys.max()+pad); x0,x1=max(0,xs.min()-pad),min(W,xs.max()+pad)
    c=img[y0:y1,x0:x1]; m=(mask[y0:y1,x0:x1]>0.02).astype(np.float32); h,w=m.shape
    ph,pw=(-h)%8,(-w)%8; c2=np.pad(c,((0,ph),(0,pw),(0,0)),'reflect'); m2=np.pad(m,((0,ph),(0,pw)),'reflect')
    with torch.no_grad(): o=lama(torch.tensor(c2[...,::-1].copy()).permute(2,0,1)[None].cuda(),torch.tensor(m2)[None,None].cuda())
    o=o[0].permute(1,2,0).float().cpu().numpy()[:h,:w,::-1]; a=cv2.GaussianBlur(m,(0,0),0.8)[...,None]; a=np.maximum(a,m[...,None])
    r=img.copy(); r[y0:y1,x0:x1]=c*(1-a)+o*a; return r
def dil(m,r): return cv2.dilate(m,cv2.getStructuringElement(2,(2*r+1,2*r+1)))
def line(x0,y0,x1,y1,w):
    m=np.zeros((H,W),np.uint8); cv2.line(m,(int(x0*16),int(y0*16)),(int(x1*16),int(y1*16)),255,w,cv2.LINE_AA,4); return m.astype(np.float32)/255
yy,xx=np.mgrid[0:H,0:W].astype(np.float32)
L={}
# ---- wires: nearest-span ownership, difference matte against LaMa background
dist={};sp={}
for k,(p,h,a,c) in WIRES.items():
    q,s,ln=wire_path(p); D=np.full((H,W),1e6,np.float32); Sm=np.zeros((H,W),np.float32)
    x0,y0=np.maximum(q.min(0)-30,0).astype(int); x1,y1=(q.max(0)+30).astype(int); x1=min(x1,W);y1=min(y1,H)
    g=np.stack([xx[y0:y1,x0:x1],yy[y0:y1,x0:x1]],-1).reshape(-1,1,2); d=np.empty(len(g),np.float32); ix=np.empty(len(g),int)
    for b in range(0,len(g),20000):
        e=((g[b:b+20000]-q[None].astype(np.float32))**2).sum(-1); ix[b:b+20000]=e.argmin(1); d[b:b+20000]=np.sqrt(e.min(1))
    D[y0:y1,x0:x1]=d.reshape(y1-y0,x1-x0); Sm[y0:y1,x0:x1]=(s[ix]/ln).reshape(y1-y0,x1-x0); dist[k]=D; sp[k]=Sm
nd=np.stack([dist[k]/WIRES[k][1] for k in WIRES]); own=nd.argmin(0)
band={}
for i,k in enumerate(WIRES):
    band[k]=((own==i)&(nd[i]<=1)).astype(np.float32)
allb=np.max(list(band.values()),0)
bg0=inp(I,dil(allb,1))
diff=np.abs(I-bg0).max(-1); al=np.clip((diff-0.035)/0.06,0,1)*allb
al=cv2.GaussianBlur(al,(0,0),0.6)
bgw=inp(I,dil((al>.12).astype(np.float32),2))
diff=np.abs(I-bgw).max(-1); al2=np.clip((diff-0.02)/0.05,0,1)
al=np.clip(np.maximum(al2,al)*dil(allb,1),0,1)
K=cv2.getStructuringElement(2,(5,5)); al=cv2.morphologyEx(al.astype(np.float32),cv2.MORPH_CLOSE,K); al=cv2.morphologyEx(al,cv2.MORPH_OPEN,cv2.getStructuringElement(2,(3,3)))
al=np.clip(cv2.GaussianBlur(al,(0,0),0.7)*1.15,0,1)
for i,k in enumerate(WIRES):
    f=np.clip((1.15-nd[i])/0.25,0,1)*(own==i); a=al*f
    ends=np.clip(np.minimum(sp[k],1-sp[k])*40,0,1) # ends stay welded to the still plate
    # displacement support is wider than the matte so bilinear fetch is valid everywhere
    L[k]=dict(a=a.astype(np.float32),s=sp[k],d=dist[k])
base=bgw
# wires matte removed only where drawn back; welded ends keep original
# ---- paper
pap=pm(PAPER); base2=inp(base,dil(pap,3)); 
# ---- big lantern
big=np.clip(pm(BIG_BODY)+pm(BIG_CAP)+pm(BIG_ROD),0,1); base2=inp(base2,dil(big,3))
# ---- small lanterns, back to front
full={}
for k,(p,pv,ry,t,am) in LAN.items():
    m=pm(p)
    if ry: m=np.maximum(m,line(pv[0],pv[1],pv[0],ry,4))
    if t: m=np.maximum(m,line(*t))
    full[k]=m
alll=np.max(list(full.values()),0); pole=pm(poly((1786.6,560),(1826,560),(1826,960),(1786.6,960)))
base3=inp(base2,dil(alll,3)*(1-pole))
ks=list(LAN)
for i,k in enumerate(ks):
    fr=np.max([full[j] for j in ks[i+1:]]+[pole if k=='l5' else np.zeros((H,W),np.float32)],0)
    if i==3: fr=np.maximum(fr,0)
    col=inp(I,dil(fr,2),48) if fr.max()>0 else I.copy()
    if k=='l5': col[:,1786:1800]=I[:,1783:1784]
    body=full[k]; ext=dil(pm(LAN[k][0]),7)*(dil(fr,1)>0.3); a=np.maximum(body,ext*1.0)
    # hidden continuation must not stick out above/below the round body
    a=cv2.GaussianBlur(a,(0,0),0.5); L[k]=dict(a=a.astype(np.float32),c=col)
L['big']=dict(a=cv2.GaussianBlur(big,(0,0),0.5),c=I.copy()); L['paper']=dict(a=cv2.GaussianBlur(pap,(0,0),0.5),c=I.copy())
L['pole']=dict(a=cv2.GaussianBlur(pole*(xx<1800)*(yy>640)*(yy<730),(0,0),0.5),c=I.copy())
pickle.dump(dict(I=I,base=base3,L=L),open('tmp/layers.pkl','wb'),4)
cv2.imwrite('tmp/base.png',(base3*255).round().astype(np.uint8))
v=np.max([L[k]['a'] for k in L],0); cv2.imwrite('tmp/alpha.png',(v*255).astype(np.uint8))
def cr(a,x0,y0,x1,y1,s): return cv2.resize(a[y0:y1,x0:x1],None,fx=s,fy=s,interpolation=cv2.INTER_CUBIC)
b=np.clip(base3*255*1.4+10,0,255).astype(np.uint8); V=cv2.cvtColor((v*255).astype(np.uint8),8)
cv2.imwrite('tmp/p1.png',np.hstack([cr(b,970,0,1580,640,2),cr(V,970,0,1580,640,2)])[:1280])
cv2.imwrite('tmp/p2.png',np.hstack([cr(b,1560,600,1860,840,4),cr(V,1560,600,1860,840,4)]))
cv2.imwrite('tmp/p3.png',np.hstack([cr(b,0,360,480,960,2),cr(b,2080,680,2400,960,3)[:840]] if False else [cr(b,0,400,480,960,2),cr(b,2060,400,2540,960,2)]))
