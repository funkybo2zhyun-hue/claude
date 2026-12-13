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
base=bgw.copy(); WA=np.max([L[k]['a'] for k in WIRES],0); lu=lambda a:a@np.array([.0722,.7152,.2126],np.float32)
# v57 a) orange sign: it is the same all the way down (slight lean), so rebuild it from its own clean rows and lift every strand off it
X0,X1,Y0,Y1=1346,1401,411,620; lean=.016; rr=np.arange(Y0,Y1)
st=np.stack([cv2.warpAffine(I[y:y+1],np.float32([[1,0,-(lean*(y-Y0))],[0,1,0]]),(W,1),flags=cv2.INTER_LINEAR)[0,X0-6:X1+12] for y in rr])   # rows, lean removed
ref=np.percentile(st,80,axis=0); dark=lu(st)<lu(ref)[None]-.05
nn=np.where(dark[...,None],np.nan,st); pr=np.stack([np.nan_to_num(np.nanmedian(nn[max(0,i-45):i+46],axis=0)) for i in range(len(rr))])
pr=np.where(pr<.02,ref[None],pr).astype(np.float32); pr=cv2.sepFilter2D(pr,-1,np.ones(1),cv2.getGaussianKernel(31,9))
cl=I.copy()
for i,y in enumerate(rr):
    r=cv2.warpAffine(pr[i:i+1],np.float32([[1,0,lean*(y-Y0)],[0,1,0]]),(pr.shape[1],1),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE); cl[y,X0:X1]=r[0,6:6+X1-X0]
dk=(lu(cl)-lu(I)); sg=np.zeros((H,W),np.float32); sg[Y0:Y1,X0:X1]=1
k1=np.zeros((H,W),np.uint8); k1[Y0:Y1,X0:X1]=(dk[Y0:Y1,X0:X1]>.035); k1=cv2.morphologyEx(k1,cv2.MORPH_OPEN,np.ones((2,2),np.uint8)); n_,lb,sta,_=cv2.connectedComponentsWithStats(k1); k1=np.isin(lb,[i for i in range(1,n_) if sta[i,4]>90]).astype(np.uint8)
fm=cv2.GaussianBlur(cv2.dilate(k1,np.ones((7,7),np.uint8)).astype(np.float32),(0,0),1.0)*sg
rn=np.random.RandomState(1).randn(H,W).astype(np.float32)[...,None]*.004
base=np.where(sg[...,None]>0,I*(1-fm[...,None])+(cl+rn)*fm[...,None],base)
as_=np.clip((dk-.02)/.09,0,1)*cv2.dilate(k1,np.ones((5,5),np.uint8))
WA0=WA.copy(); WA=np.where(sg>0,as_,WA)
def colfill(x0,x1,y0,y1,m):      # straight lit tube / strip: interpolate along its length under the wire
    for x in range(x0,x1):
        c=m[y0:y1,x]; k=0
        while k<len(c):
            if c[k]:
                e=k
                while e<len(c) and c[e]: e+=1
                a=base[max(y0,y0+k-4):y0+k,x]; b=base[y0+e:y0+e+4,x]; a=a.mean(0) if len(a) else b.mean(0); b=b.mean(0) if len(b) else a
                t=((np.arange(k,e)-k+.5)/(e-k))[:,None]; base[y0+k:y0+e,x]=a*(1-t)+b*t+rn[y0+k:y0+e,x]; k=e
            else: k+=1
lp=np.maximum(line(1392,482,1404,488,5),line(1404,488,1416,493,5))   # thin loop crossing the right tube
om=np.where(xx<1346,dil((WA0>.04).astype(np.float32),2),dil(np.maximum((WA>.04).astype(np.float32),(lp>.3)*(xx>=1401)),2))>0
src_=base.copy(); base[:]=np.where(om[...,None]&((xx>=1335)&(xx<1346)&(yy>=440)&(yy<620)|(xx>=1401)&(xx<1415)&(yy>=425)&(yy<618)|(xx>=1103)&(xx<1119)&(yy>=352)&(yy<540))[...,None],I,base)
colfill(1335,1346,440,620,om); colfill(1401,1415,425,618,om); colfill(1103,1119,352,540,om)
base=np.clip(base,0,1); t_=(xx>=1401)&(xx<1415)&(lp>.3); WA=np.where(t_,np.maximum(WA,np.clip((lu(base)-lu(I)-.03)/.10,0,1)),WA)
# b) purple panel behind the thick bundle: the panel is one smooth gradient, so refit it; the two thin strands are put back
z=(xx>=1010)&(xx<1104)&(yy>=352)&(yy<460); ln_=np.maximum(line(1108,385,1050,449,8),line(1112,400,1056,466,12))
good=z&(dil((WA>.02).astype(np.float32),7)==0)&(dil(ln_,3)==0)&(lu(I)>.30); P=lambda X,Y:np.stack([np.ones_like(X),X,Y,X*X,X*Y,Y*Y],-1); nx_,ny_=(xx-1055)/50,(yy-400)/50
cf,*_=np.linalg.lstsq(P(nx_[good],ny_[good]),I[good],rcond=None); fit=(P(nx_,ny_)@cf).astype(np.float32); print('panel fit err',np.abs(fit[good]-I[good]).mean(),good.sum())
gw=lambda a:cv2.GaussianBlur(a,(0,0),9); rs_=(I-fit)*good[...,None]; fit=fit+gw(rs_.astype(np.float32))/(gw(good.astype(np.float32))[...,None]+1e-4)
fz=((dil((WA>.02).astype(np.float32),6)>0)&z).astype(np.float32); fz=np.maximum(cv2.GaussianBlur(fz,(0,0),1.5)*z,0)[...,None]
sa=(np.clip((lu(fit)-lu(bgw)-.03)/.10,0,1)*(ln_>.3)*(yy>388))[...,None]
base=base*(1-fz)+((fit+rn)*(1-sa)+bgw*sa)*fz
# b2) the two thin stays run on, behind the bundles, up to the post: sweep their own clean cross-section along their line
gx=lambda a,X,Y: cv2.remap(a.astype(np.float32),X.astype(np.float32),Y.astype(np.float32),1,borderMode=cv2.BORDER_REPLICATE)
ftc=np.clip(fit,.02,1).astype(np.float32)
for (ax,ay),(bx,by),hw,s0,s1 in (((1070,426),(1088,405.5),6,4,17),((1070,449.5),(1099.4,418),9,6,32)):
    d_=np.array([bx-ax,by-ay]); d_/=np.hypot(*d_); n_2=np.array([-d_[1],d_[0]]); ss=np.arange(s0,s1,.5); ww=np.arange(-hw-3,hw+3.01,.25)
    lf=lambda a: np.stack([lu(gx(a,ax+d_[0]*q+n_2[0]*ww,ay+d_[1]*q+n_2[1]*ww)[:,0] if False else cv2.remap(a,(ax+d_[0]*q+n_2[0]*ww)[None].astype(np.float32),(ay+d_[1]*q+n_2[1]*ww)[None].astype(np.float32),1)[0]) for q in ss])
    dk_=np.clip(lf(ftc)-lf(I),0,1); dk_=np.where(np.abs(ww)<hw,np.clip(dk_-.03,0,1),0); ce=(dk_*ww).sum(1)/(dk_.sum(1)+1e-6); cfs=np.polyfit(ss,ce,1); print('stay centre',cfs,ce.round(1)[::6])
    ra=np.mean([cv2.remap(I,(ax+d_[0]*q+n_2[0]*(ww+np.polyval(cfs,q)))[None].astype(np.float32),(ay+d_[1]*q+n_2[1]*(ww+np.polyval(cfs,q)))[None].astype(np.float32),1)[0]/cv2.remap(ftc,(ax+d_[0]*q+n_2[0]*(ww+np.polyval(cfs,q)))[None].astype(np.float32),(ay+d_[1]*q+n_2[1]*(ww+np.polyval(cfs,q)))[None].astype(np.float32),1)[0] for q in ss[-len(ss)//2:]],0)
    S_=(xx-ax)*d_[0]+(yy-ay)*d_[1]; W_=(xx-ax)*n_2[0]+(yy-ay)*n_2[1]-np.polyval(cfs,S_)
    rt=np.stack([np.interp(W_,ww,ra[:,c]) for c in range(3)],-1); ed=np.clip((hw+2-np.abs(W_))/2,0,1); rt=1+(rt-1)*ed[...,None]
    on=np.clip((S_-s1+5)/5,0,1)*(np.abs(W_)<hw+4)*(xx<1107)*(yy>352); on=on[...,None]; base=base*(1-on)+(fit*rt+rn)*on
# c) over bright things the matte is only what is really darker than the light behind it
br=np.clip((lu(base)-.38)/.12,0,1)*(1-sg); WA=WA*(1-br)+br*np.minimum(WA,np.clip((lu(base)-lu(I)-.03)/.10,0,1))
wb=cv2.GaussianBlur(WA.astype(np.float32),(0,0),.8); WA=WA*(1-br)+wb*br
pw_=(xx>=1403)&(xx<1462)&(yy>140)&(yy<188)      # dark wire over the dark pole: difference matte is too weak there, use the line itself
WA=np.where(pw_,np.maximum(WA,np.maximum(np.clip((2.6-dist['w2'])/.9,0,1),np.clip((2.2-dist['w4'])/.9,0,1))*np.clip((188-yy)/3,0,1)),WA)
WA=WA.astype(np.float32); base=np.clip(base,0,1); base=base.astype(np.float32)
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
ks=list(LAN); ELL=dict(l1=(1617,786,24,22),l2=(1645,770,25,26),l3=(1681,749,29,28),l4=(1721.5,727,30.5,31),l5=(1764,694,33,34))
for i,k in enumerate(ks):
    fr=np.max([full[j] for j in ks[i+1:]]+[pole if k=='l5' else np.zeros((H,W),np.float32)],0)
    if i==3: fr=np.maximum(fr,0)
    col=inp(I,dil(fr,2),48) if fr.max()>0 else I.copy()
    if k=='l5':                       # side hidden by the post: mirror of the visible side about the cap centre
        mx=np.arange(1782,1812); src=np.clip(2*1764-mx,0,W-1); col[:,mx]=I[:,src]
    c0=ELL[k]; ext=np.clip((1-np.hypot((xx-c0[0])/c0[2],(yy-c0[1])/c0[3]))*c0[2]+.5,0,1)*(dil(fr,1)>0.3)   # round body continues behind its neighbour
    body=full[k]; a=np.maximum(body,ext)
    if k=='l5': a[:,1782:1812]=body[:,np.clip(2*1764-np.arange(1782,1812),0,W-1)]
    # hidden continuation must not stick out above/below the round body
    a=cv2.GaussianBlur(a,(0,0),0.5); L[k]=dict(a=a.astype(np.float32),c=col)
L['big']=dict(a=cv2.GaussianBlur(big,(0,0),0.5),c=I.copy()); L['paper']=dict(a=cv2.GaussianBlur(pap,(0,0),0.5),c=I.copy())
L['pole']=dict(a=cv2.GaussianBlur(pole*(xx<1800)*(yy>640)*(yy<730),(0,0),0.5),c=I.copy())
pickle.dump(dict(I=I,base=base3,L=L,WA=WA),open('tmp/layers.pkl','wb'),4)
cv2.imwrite('tmp/base.png',(base3*255).round().astype(np.uint8))
v=np.max([L[k]['a'] for k in L],0); cv2.imwrite('tmp/alpha.png',(v*255).astype(np.uint8))
def cr(a,x0,y0,x1,y1,s): return cv2.resize(a[y0:y1,x0:x1],None,fx=s,fy=s,interpolation=cv2.INTER_CUBIC)
b=np.clip(base3*255*1.4+10,0,255).astype(np.uint8); V=cv2.cvtColor((v*255).astype(np.uint8),8)
cv2.imwrite('tmp/p1.png',np.hstack([cr(b,970,0,1580,640,2),cr(V,970,0,1580,640,2)])[:1280])
cv2.imwrite('tmp/p2.png',np.hstack([cr(b,1560,600,1860,840,4),cr(V,1560,600,1860,840,4)]))
cv2.imwrite('tmp/p3.png',np.hstack([cr(b,0,360,480,960,2),cr(b,2080,680,2400,960,3)[:840]] if False else [cr(b,0,400,480,960,2),cr(b,2060,400,2540,960,2)]))
