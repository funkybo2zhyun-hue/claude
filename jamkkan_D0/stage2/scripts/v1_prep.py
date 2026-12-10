# stage 2 prep: layers for the loop (all colour work in linear light)
import numpy as np,cv2,json,os,pickle
import scipy.ndimage as ndi
from scipy.optimize import nnls
os.makedirs('stage2',exist_ok=True)
def lin(x): return np.where(x<=0.04045,x/12.92,((x+0.055)/1.055)**2.4).astype(np.float32)
P8=cv2.cvtColor(cv2.imread('plate_2640x960.png'),cv2.COLOR_BGR2RGB); C8=cv2.cvtColor(cv2.imread('clean_bg_2640x960.png'),cv2.COLOR_BGR2RGB)
P=lin(P8/255.0); C=lin(C8/255.0); H,W=P.shape[:2]
J=json.load(open('elements.json',encoding='utf8')); BL=J['bulbs']
lab=cv2.imread('masks/bulbs_id_u8.png',0)
bh=np.load('masks/bh.npy'); th=np.load('masks/th.npy')
E=lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1))
dil=lambda m,r: cv2.dilate(m.astype(np.uint8),E(r))>0
Bm=lab>0
out={}
# ---------------- strings: matte + unmixed colour, gaps behind bulbs filled
ANCH={'S1':((48,72),(2590,66)),'S2':((56,96),(2590,70)),'S3':((555,431),(1906,402))}
# ---------------- glow fit: 3 gaussians per lit bulb, joint NNLS on the measured halo light
halo=np.clip(P-C,0,None)@np.array([0.2126,0.7152,0.0722],np.float32)
lit=[i for i,b in enumerate(BL) if b['state'] in('lit','lit_low')]
sky=cv2.imread('masks/sky.png',0)>0
samp=(~dil(Bm,2))&(halo>0)&((cv2.imread('masks/halo_zone.png',0)>0)|sky)
ys,xs=np.nonzero(samp); rng=np.random.default_rng(1); k=rng.choice(len(ys),min(90000,len(ys)),replace=False); ys,xs=ys[k],xs[k]
cols=[];sig=[]
for i in lit:
    b=BL[i]; r=b['radius_px']; hr=b.get('halo_radius_px') or 4*r
    s3=(max(0.6*r,1.2),max(1.6*r,3.0),max(0.45*hr,2.6*r,6))
    sig.append(s3)
    d2=(xs-b['x'])**2+(ys-b['y'])**2
    for s in s3: cols.append(np.exp(-d2/(2*s*s)))
M=np.stack(cols,1); amp,res=nnls(M,halo[ys,xs].astype(np.float64),maxiter=3000)
amp=amp.reshape(-1,3)
fit=M@amp.ravel(); print('glow fit rel err',float(np.abs(fit-halo[ys,xs]).mean()/halo[ys,xs].mean()))
glow={i:dict(sig=sig[j],amp=[float(a) for a in amp[j]]) for j,i in enumerate(lit)}
# ---------------- split the plate residual R=P-C into: string wire share, per-bulb light share, static leftover
R=P-C
Sband=np.zeros((H,W),np.float32); bands={}
for k in ['S1','S2','S3']:
    m=cv2.imread('masks/strings/%s.png'%k,0)>0
    bands[k]=cv2.GaussianBlur(m.astype(np.float32),(0,0),0.8); Sband=np.maximum(Sband,bands[k])
# fine detail (wire edges, glass rims, hooks) = high-pass of the residual luma
Yw=np.array([0.2126,0.7152,0.0722],np.float32)
rl=R@Yw; HP=np.abs(rl-cv2.GaussianBlur(rl,(0,0),3))
OWN={}
for k in ['S1','S2','S3']:
    core=dil(bands[k]>0.03,1); ext=dil(bands[k]>0.03,3)&(HP>0.002)
    OWN[k]=(core|ext)&(bands[k]>=Sband-1e-6)|((core|ext)&(Sband<=0.03))
SOWN=OWN['S1']|OWN['S2']|OWN['S3']
# bulb bodies take their whole glass rim / hook / cord tip (detail within 5 px), never wire pixels
lab=lab.copy()
for i in range(len(BL)):
    ext=dil(lab==i+1,5)&(HP>0.003)&(lab==0)&(~SOWN)
    lab[ext]=i+1
Bm=lab>0
print('bulb px after rim extension',int(Bm.sum()))
known=((~SOWN)&(~Bm)).astype(np.float32)
# smooth light field Hf: R where known, normalised-convolution fill inside string bands / bulb masks
Hf=R.copy(); done=known>0.5
for sg in (2,4,8,16,32):
    num=cv2.GaussianBlur(R*known[...,None],(0,0),sg); den=cv2.GaussianBlur(known,(0,0),sg)
    ok=(~done)&(den>0.05)
    Hf[ok]=(num/np.maximum(den,1e-6)[...,None])[ok]; done|=ok
# responsibilities from the fitted glow profiles
Gs={}; Gsum=np.zeros((H,W),np.float32); yy0,xx0=np.mgrid[0:H,0:W].astype(np.float32)
for i,b in enumerate(BL):
    if i in glow: g=glow[i]; sg_=g['sig']; am=g['amp']
    else: r=b['radius_px']; sg_=(max(2*r,3),); am=(1e-3,)
    Rr=int(3*max(sg_))+2
    x0,x1,y0,y1=max(0,b['x']-Rr),min(W,b['x']+Rr+1),max(0,b['y']-Rr),min(H,b['y']+Rr+1)
    d2=(xx0[y0:y1,x0:x1]-b['x'])**2+(yy0[y0:y1,x0:x1]-b['y'])**2
    g=sum(a_*np.exp(-d2/(2*s_*s_)) for a_,s_ in zip(am,sg_)).astype(np.float32)
    near=cv2.GaussianBlur(dil(lab[y0:y1,x0:x1]==i+1,6).astype(np.float32),(0,0),2.0)   # rim, hook, cord tip: owned by this bulb
    g=g+0.0005*near
    Gs[i]=(x0,y0,g); Gsum[y0:y1,x0:x1]+=g
TAU_=0.0005
norm=1.0/np.maximum(Gsum,TAU_)
# string wire layers: R minus the smooth light field, inside the band
strings={}; Dsum=np.zeros_like(P); FIX=np.zeros((H,W),bool); FIXB=np.zeros((H,W),bool)
THIN=dil(cv2.imread('masks/static_thin_objects.png',0)>0,1)
for k in ['S1','S2','S3']:
    own=(OWN[k]&~Bm).astype(np.float32)
    D=(R-Hf)*own[...,None]
    m=cv2.imread('masks/strings/%s.png'%k,0)>0
    gapB=dil(Bm,1)&dil(m,6)
    gapP=THIN&(own>0)&(~gapB)              # static poles/masts behind the wire: never move them, bridge the wire across
    gap=gapB|gapP; FIX|=gapP; FIXB|=gapB
    Dsum+=np.where(gap[...,None],0,D)
    D[gap]=0
    ys,xs=np.nonzero(own>0.01); y0,y1=ys.min(),ys.max()+1
    for y in range(y0,y1):
        g=gap[y]
        if not g.any(): continue
        xs_g=np.nonzero(g)[0]
        runs=np.split(xs_g,np.nonzero(np.diff(xs_g)>1)[0]+1)
        for r in runs:
            xa,xb=r[0]-1,r[-1]+1
            if xa<0 or xb>=W or xb-xa>90: continue
            f=((r-xa)/(xb-xa))[:,None]; D[y,r]=D[y,xa]*(1-f)+D[y,xb]*f
    np.clip(D,-1.0,1.0,out=D)
    bb=(max(0,y0-40),min(H,y1+40))
    strings[k]=dict(pm=D[bb[0]:bb[1]].astype(np.float32),y0=bb[0],anch=ANCH[k])
    print(k,'rows',bb,'min/max',float(D.min()),float(D.max()))
# ---------------- bulbs: (1) light patch = this bulb's share of the light field (everywhere except its own body, also behind other bodies)
#                         (2) body patch = opaque glass/socket, premultiplied RGBA unmixed over (clean + all lights)
# smooth glow is shared by the glow model; fine detail (rims, hooks, cord bits) goes wholly to the nearest bulb within 8 px
Hs=cv2.GaussianBlur(Hf,(0,0),3); DET=Hf-Hs
dist,ind=ndi.distance_transform_edt(lab==0,return_indices=True)
NID=np.where(dist<=8,lab[ind[0],ind[1]],0)
LGT=[]; Lsum=np.zeros_like(P); Amax=np.zeros((H,W),np.float32); AL=[]
for i,b in enumerate(BL):
    m=(lab==i+1)
    a=cv2.GaussianBlur(m.astype(np.float32),(0,0),0.7); a=np.where(dil(m,1),a,0); a=np.maximum(a,m*0.999)
    AL.append(a)
    x0,y0,g=Gs[i]; h_,w_=g.shape
    keep=(~dil(m,1)[y0:y0+h_,x0:x0+w_])[...,None]
    wi=g*norm[y0:y0+h_,x0:x0+w_]
    light=(Hs[y0:y0+h_,x0:x0+w_]*wi[...,None]+DET[y0:y0+h_,x0:x0+w_]*(NID[y0:y0+h_,x0:x0+w_]==i+1)[...,None])*keep
    nz=np.nonzero(np.abs(light).max(-1)>2e-4)
    ty0,ty1,tx0,tx1=nz[0].min(),nz[0].max()+1,nz[1].min(),nz[1].max()+1
    LGT.append(dict(l=np.ascontiguousarray(light[ty0:ty1,tx0:tx1]).astype(np.float32),x0=int(x0+tx0),y0=int(y0+ty0)))
    Lsum[y0+ty0:y0+ty1,x0+tx0:x0+tx1]+=light[ty0:ty1,tx0:tx1]
sprites=[]
for i,b in enumerate(BL):
    a=AL[i]; ys,xs=np.nonzero(a>0.003); X0,X1,Y0,Y1=xs.min(),xs.max()+1,ys.min(),ys.max()+1
    A=a[Y0:Y1,X0:X1]
    pmc=(P[Y0:Y1,X0:X1]-Lsum[Y0:Y1,X0:X1]-(1-A[...,None])*C[Y0:Y1,X0:X1])*(A>0)[...,None]   # lights (bloom) are added on top of bodies
    sprites.append(dict(sp=np.dstack([pmc,A]).astype(np.float32),x0=int(X0),y0=int(Y0)))
    Amax[Y0:Y1,X0:X1]=np.maximum(Amax[Y0:Y1,X0:X1],A)
base=P-Lsum-Dsum
bm=Amax>0
base[bm]=C[bm]
FIXV=(C+Hf-Lsum)
BG=C+Hf*(1-np.clip(Gsum*norm,0,1))[...,None]
base=np.maximum(base,0)
# ---------------- floor / props warm light weight
sk=np.load('masks/_skyline_y.npy'); yy=np.arange(H)[:,None]
below=yy>=sk[None,:]+4
warm=np.clip((C[...,0]-C[...,2])/0.06,0,1)*np.clip((C@np.array([0.2126,0.7152,0.0722],np.float32))/0.08,0,1)
wf=(warm*below*(~sky)).astype(np.float32); wf=cv2.GaussianBlur(wf,(0,0),3)
# ---------------- far windows: 'off' image
wid=cv2.imread('masks/tower_windows_id_u16.png',-1)
offimg=C.copy()
wm=dil(wid>0,1)
c8=(np.clip(C8,0,255)).astype(np.uint8)
inp=cv2.inpaint(cv2.cvtColor(c8,cv2.COLOR_RGB2BGR),wm.astype(np.uint8),4,cv2.INPAINT_TELEA)
offimg=lin(cv2.cvtColor(inp,cv2.COLOR_BGR2RGB)/255.0)
pickle.dump(dict(FIXB=FIXB,LGT=LGT,Lsum=Lsum.astype(np.float32),BG=BG.astype(np.float32),FIX=FIX,FIXV=FIXV.astype(np.float32),C=C.astype(np.float32),strings=strings,sprites=sprites,glow=glow,wf=wf,off=offimg.astype(np.float32),wid=wid,H=H,W=W),open('stage2/prep.pkl','wb'),protocol=4)
print('lit',len(lit),'saved')
