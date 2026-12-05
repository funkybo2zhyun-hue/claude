# Jeju J2 per-element motion: each cloud its own billow/drift/glow, sea swells by distance, lighthouse lamp, bubbles with depth occlusion
import cv2,numpy as np,sys,os
import bub13 as BB
Wp,Hp=2640,960; L=int(sys.argv[2]) if len(sys.argv)>2 else 2240; OUT=sys.argv[1]
tp=2*np.pi
LD='layers/'
im=cv2.imread('J2.png').astype(np.float32)/255; H,W=im.shape[:2]
a=np.load(LD+'alpha.npy'); hz=a.shape[0]; S=np.load(LD+'skyrow.npy'); fg=np.load(LD+'fg.npy').astype(np.float32)
oh=np.load(LD+'wts.npy').astype(np.float32); K=oh.shape[0]; sea=np.load(LD+'sea.npy').astype(np.float32)
A=np.zeros((H,W),np.float32); A[:hz]=a
Spl=im.copy(); Spl[:hz]=np.repeat(S[:,None,:],W,1)
Pm=(im-(1-A[...,None])*Spl)*(A[...,None]>0)          # premultiplied cloud colour
# fill clouds behind front objects so moving clouds never show the lighthouse-shaped hole
hole=(cv2.dilate(fg.astype(np.uint8),np.ones((7,7),np.uint8))>0).astype(np.uint8); hole[hz:]=0
def inp(x): 
    lo,hi=x.min(),x.max(); u=((x-lo)/(hi-lo+1e-6)*65535).astype(np.uint16)
    return cv2.inpaint(np.clip(u/257,0,255).astype(np.uint8),hole,9,cv2.INPAINT_TELEA).astype(np.float32)/255*(hi-lo)+lo
A=inp(A)
Pm=np.stack([inp(Pm[...,c]) for c in range(3)],-1)
OH=np.zeros((K,H,W),np.float32); OH[:,:hz]=oh
# downscale everything to preview
rs=lambda x:cv2.resize(x,(Wp,Hp),interpolation=cv2.INTER_AREA)
im,A,Spl,Pm,fg,sea=rs(im),rs(A),rs(Spl),rs(Pm),rs(fg),rs(sea)
OH=np.stack([rs(o) for o in OH]); hzp=int(hz*Hp/H); sc=Wp/W
fgs=np.clip(cv2.GaussianBlur(fg,(0,0),0.6*Wp/1320)*1.1,0,1)
# per-cloud values (k=0..7 clouds, 8 = far band): bigger/nearer clouds billow more and slower
g=np.random.default_rng(7)
yy,xx=np.mgrid[0:Hp,0:Wp].astype(np.float32)
cl=[]
for k in range(K):
    w=OH[k]*A; s=w.sum()+1e-6
    cx=(w*xx).sum()/s; m=w>0.25; ys=np.where(m.any(1))[0]
    base=ys.max() if len(ys) else hzp; top=ys.min() if len(ys) else hzp
    size=(base-top)/Hp
    far=(k==K-1)
    cl.append(dict(cx=cx,base=base,
        sA=0.0 if far else float(np.clip(0.02+0.06*size,0.025,0.05)),   # billow amount (scale) grows with size
        sn=1 if (size>0.25 or far) else int(g.choice([1,2])),           # big = one slow swell per loop, small can do two
        sph=g.uniform(0,tp),
        dA=(3.0 if far else 6+14*size), dn=1, dph=g.uniform(0,tp),    # gentle drift amplitude by size
        gA=0.10 if far else g.uniform(0.16,0.26), gn=int(g.choice([1,2])), gph=g.uniform(0,tp)))  # sunset glow swell
def cloud_maps(T):
    return xx.copy(),yy.copy(),np.zeros((Hp,Wp),np.float32)   # clouds stay exactly as painted
# sea swells: light-only crest bands travelling toward the shore, finer & weaker far away
d=np.clip((yy-hzp)/(Hp-hzp),0,1)
u=1.0/(d+0.07)
SEAK=2.2; phase0=SEAK*u + 0.9*xx/Wp*3      # slight diagonal to follow the shore
dphi=np.abs(np.gradient(phase0,axis=0))*(Wp/1320)
seaamp=(0.05+0.13*d)*np.clip((0.9-dphi)/0.4,0,1)*sea
glint_mask=sea*np.clip((im.mean(2)-0.45)/0.3,0,1)
# lighthouse lamp (left), soft halo
LX,LY=int(213*Wp/1320),int(163*Hp/480)
rr=np.sqrt((xx-LX)**2+(yy-LY)**2); halo=np.exp(-(rr/(14*Wp/1320))**2)*0.8+np.exp(-(rr/(40*Wp/1320))**2)*0.25
warm=np.array([1.0,0.86,0.72],np.float32)  # BGR tint factors for sunset light on cloud tops
def frame(f,T):
    mx,my,gl=cloud_maps(T)
    Aw=cv2.remap(A,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
    Pw=cv2.remap(Pm,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
    lit=np.clip((Pw.mean(2)/(Aw+1e-3)-0.55)/0.3,0,1)*Aw
    Pw=Pw*(1+gl[...,None]*lit[...,None]*np.array([0.55,0.85,1.0],np.float32)) # warm lift on lit tops (BGR)
    img=im.copy()
    sky=Spl*(1-Aw[...,None])+Pw
    img[:hzp]=sky[:hzp]
    # sea swell light
    ph=phase0+tp*16*T                     # one swell every 4 beats
    crest=np.clip(np.sin(ph),0,1)**3-0.2
    img=img*(1+(seaamp*crest)[...,None]*np.array([1.0,0.95,0.9],np.float32))
    # far glints twinkle on their own phases
    tw=np.clip(np.sin(tp*((xx*1320/Wp)*0.37+(yy*1320/Wp)*1.3)+tp*8*T),0,1)**12
    img+=(glint_mask*tw*0.25)[...,None]
    # lamp pulse: slow swell, once per 16 beats
    img=img*(1-fgs[...,None])+im*fgs[...,None]   # front objects always on top of clouds
    lp=0.5+0.5*np.sin(tp*4*T)
    img+=(halo*(0.15+0.35*lp))[...,None]*np.array([0.75,0.9,1.0],np.float32)
    global CUR; CUR=img.copy()
    return np.clip(img[:,:,::-1],0,1.2)          # to RGB for bubble engine
def fgpaste(img,f,T):
    img[:]=img*(1-fgs[...,None])+CUR[:,:,::-1]*fgs[...,None]
BB.BGFUNC=frame; BB.FGPASTE=fgpaste
BB.render('J2.png',OUT,L=L,seed=12)
