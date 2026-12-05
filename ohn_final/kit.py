# loop kit for OHN snow-globe stills. All motion periodic in T (seamless).
import numpy as np, math
from PIL import Image, ImageFilter, ImageDraw
BPM=59.0; BAR=4*60/BPM*1.0  # 12/8 felt in 4 dotted-quarter beats
T=8*BAR  # 32.54 s
TAU=2*math.pi
def load(n,s):
    im=Image.open(f'plate_{n}.png').convert('RGB')
    if s!=1: im=im.resize((round(2640*s),round(960*s)),Image.LANCZOS)
    return np.asarray(im).astype(np.float32)/255
class Sprites:
    def __init__(s): s.cache={}
    def get(s,r):  # soft disc radius r (px, float) -> stamp
        k=round(r*4)/4
        if k in s.cache: return s.cache[k]
        R=max(1,int(math.ceil(k*2.6)))+1; y,x=np.mgrid[-R:R+1,-R:R+1].astype(np.float32)
        d=np.sqrt(x*x+y*y); core=np.clip(1-(d-k*0.55)/(k*0.9+0.6),0,1)**1.6
        halo=np.exp(-(d/(k*1.6+0.8))**2)*0.35
        st=np.clip(core+halo,0,1); s.cache[k]=st; return st
SP=Sprites()
def splat(acc,x,y,r,col,a):
    st=SP.get(r); R=st.shape[0]//2; H,W=acc.shape[:2]
    xi,yi=int(round(x)),int(round(y))
    x0,x1,y0,y1=xi-R,xi+R+1,yi-R,yi+R+1
    if x1<=0 or y1<=0 or x0>=W or y0>=H: return
    sx0,sy0=max(0,-x0),max(0,-y0); sx1=st.shape[1]-max(0,x1-W); sy1=st.shape[0]-max(0,y1-H)
    acc[max(0,y0):min(H,y1),max(0,x0):min(W,x1)]+=st[sy0:sy1,sx0:sx1,None]*(np.array(col,np.float32)*a)
def pnoise(rng,t,nh=6,lo=20,hi=90):
    # periodic smooth random signal in [-1,1]: integer harmonics of T
    ks=rng.integers(lo,hi,nh); ph=rng.random(nh)*TAU; am=rng.random(nh)+0.3
    def f(tt): return sum(a*math.sin(TAU*k*tt/T+p) for k,a,p in zip(ks,am,ph))/am.sum()
    return f
class Flakes:
    """snow / flakes, each own depth,size,speed(int laps),sway(int cycles),amp,phase,brightness"""
    def __init__(s,rng,n,box,mask=None,laps=(1,2),fall=1.0,size=(1.2,6),sway=(6,40),bright=(0.35,0.9),tint=None,orbit=None,swirl=0.0):
        s.box=box; x0,y0,x1,y1=box; s.mask=mask; s.n=n; s.tint=tint
        s.z=rng.random(n)**1.4               # 0 far .. 1 near
        s.r=size[0]+(size[1]-size[0])*s.z*(0.6+0.4*rng.random(n))
        s.x=rng.uniform(x0,x1,n); s.y=rng.uniform(y0,y1,n)
        s.laps=rng.integers(laps[0],laps[1]+1,n)*fall
        s.sw=rng.integers(1,4,n); s.sa=(sway[0]+(sway[1]-sway[0])*rng.random(n))*(0.4+0.6*s.z); s.sp=rng.random(n)*TAU
        s.sw2=rng.integers(3,7,n); s.sa2=s.sa*0.3; s.sp2=rng.random(n)*TAU
        s.b=(bright[0]+(bright[1]-bright[0])*rng.random(n))*(0.45+0.55*s.z)
        s.tw=rng.integers(5,16,n); s.tp=rng.random(n)*TAU  # slow shimmer
    def draw(s,acc,t,sc,colfn):
        x0,y0,x1,y1=s.box; H=y1-y0
        yy=y0+((s.y-y0)+s.laps*H*t/T)%H
        xx=s.x+s.sa*np.sin(TAU*s.sw*t/T+s.sp)+s.sa2*np.sin(TAU*s.sw2*t/T+s.sp2)
        fade=np.clip((yy-y0)/(H*0.06),0,1)*np.clip((y1-yy)/(H*0.06),0,1)
        sh=0.8+0.2*np.sin(TAU*s.tw*t/T+s.tp)
        for i in range(s.n):
            X,Y=xx[i],yy[i]
            m=1.0
            if s.mask is not None:
                xi,yi=int(X),int(Y)
                if not(0<=xi<s.mask.shape[1] and 0<=yi<s.mask.shape[0]): continue
                m=s.mask[yi,xi]
                if m<=0.01: continue
            splat(acc,X*sc,Y*sc,s.r[i]*sc,colfn(X,Y,s.z[i]),s.b[i]*fade[i]*sh[i]*m)
class PathStream:
    """particles flowing along a polyline path (start->end), each own speed(int laps), lateral offset, size"""
    def __init__(s,rng,n,pts,width,laps=(1,3),size=(1,4),bright=(0.4,1.0),spread_end=1.0,fade_in=0.12,fade_out=0.2):
        P=np.array(pts,np.float32); seg=np.sqrt(((P[1:]-P[:-1])**2).sum(1)); s.cum=np.r_[0,np.cumsum(seg)]; s.P=P; s.L=s.cum[-1]
        s.n=n; s.u0=rng.random(n); s.laps=rng.integers(laps[0],laps[1]+1,n)
        s.off=rng.normal(0,1,n)*width; s.z=rng.random(n); s.r=size[0]+(size[1]-size[0])*s.z*rng.random(n)
        s.b=bright[0]+(bright[1]-bright[0])*rng.random(n); s.wo=rng.integers(2,6,n); s.wp=rng.random(n)*TAU
        s.spread=spread_end; s.fi=fade_in; s.fo=fade_out
    def at(s,u):
        d=u*s.L; i=np.clip(np.searchsorted(s.cum,d)-1,0,len(s.P)-2); f=(d-s.cum[i])/(s.cum[i+1]-s.cum[i])
        p=s.P[i]+(s.P[i+1]-s.P[i])*f[:,None]; tg=s.P[i+1]-s.P[i]; tg=tg/np.linalg.norm(tg,axis=1)[:,None]
        return p,np.stack([-tg[:,1],tg[:,0]],1)
    def draw(s,acc,t,sc,colfn):
        u=(s.u0+s.laps*t/T)%1.0
        p,nrm=s.at(u); w=s.off*(1+(s.spread-1)*u)+np.sin(TAU*s.wo*t/T+s.wp)*6
        q=p+nrm*w[:,None]
        fade=np.clip(u/s.fi,0,1)*np.clip((1-u)/s.fo,0,1)
        for i in range(s.n):
            splat(acc,q[i,0]*sc,q[i,1]*sc,s.r[i]*sc,colfn(q[i,0],q[i,1],s.z[i]),s.b[i]*fade[i])
class Orbit:
    """particles on ellipses around a centre, integer revolutions per loop"""
    def __init__(s,rng,n,c,rx,ry,laps=(1,1),size=(1,4),bright=(0.3,1),arc=None,tilt=0.0):
        s.c=c; s.n=n; s.rx=rng.uniform(*rx,n); s.ry=s.rx*(ry[0]+(ry[1]-ry[0])*rng.random(n))
        s.a0=rng.random(n)*TAU; s.laps=rng.integers(laps[0],laps[1]+1,n)*np.where(rng.random(n)<1,1,-1)
        s.z=rng.random(n); s.r=size[0]+(size[1]-size[0])*s.z*rng.random(n); s.b=bright[0]+(bright[1]-bright[0])*rng.random(n)
        s.tw=rng.integers(20,60,n); s.tp=rng.random(n)*TAU; s.arc=arc; s.tilt=tilt
        s.dr=rng.integers(1,4,n); s.dp=rng.random(n)*TAU
    def draw(s,acc,t,sc,colfn):
        a=s.a0+TAU*s.laps*t/T; rr=1+0.04*np.sin(TAU*s.dr*t/T+s.dp)
        x=s.rx*rr*np.cos(a); y=s.ry*rr*np.sin(a)
        ct,st=math.cos(s.tilt),math.sin(s.tilt); X=s.c[0]+x*ct-y*st; Y=s.c[1]+x*st+y*ct
        w=np.ones(s.n)
        if s.arc is not None: w=s.arc(a)
        sparkle=np.maximum(0,np.sin(TAU*s.tw*t/T+s.tp))**12*1.6
        for i in range(s.n):
            if w[i]<=0.01: continue
            splat(acc,X[i]*sc,Y[i]*sc,s.r[i]*sc,colfn(X[i],Y[i],s.z[i]),s.b[i]*w[i]*(0.55+sparkle[i]))
def flame_mask(plate,cx,cy,rad,sc,thr=0.72,warm=0.0):
    H,W=plate.shape[:2]; y,x=np.mgrid[0:H,0:W]; d=np.sqrt((x-cx*sc)**2+(y-cy*sc)**2)
    L=plate.max(2); m=((L>thr)&(d<rad*sc)&((plate[...,0]-plate[...,2])>warm)).astype(np.float32)
    return np.asarray(Image.fromarray((m*255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.5*sc+0.5))).astype(np.float32)/255
def glow(H,W,cx,cy,r,sc):
    y,x=np.mgrid[0:H,0:W]; d2=((x-cx*sc)**2+(y-cy*sc)**2)/(r*sc)**2
    return np.exp(-d2).astype(np.float32)
def screen(base,add):
    return 1-(1-base)*(1-np.clip(add,0,1))
def circle_mask(H,W,c,r,sc,feather=6):
    y,x=np.mgrid[0:H,0:W]; d=np.sqrt((x-c[0]*sc)**2+(y-c[1]*sc)**2)
    return np.clip((r*sc-d)/(feather*sc),0,1).astype(np.float32)
def poly_mask(H,W,pts,sc,blur=4):
    im=Image.new('L',(W,H),0); ImageDraw.Draw(im).polygon([(x*sc,y*sc) for x,y in pts],fill=255)
    return np.asarray(im.filter(ImageFilter.GaussianBlur(blur*sc))).astype(np.float32)/255
def localcol(plate,sc,lift=0.55):
    # colour of scene light around a point: heavily blurred plate, lifted toward white
    bl=np.asarray(Image.fromarray((plate*255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(40*sc))).astype(np.float32)/255
    def f(X,Y,z):
        xi=int(np.clip(X*sc,0,bl.shape[1]-1)); yi=int(np.clip(Y*sc,0,bl.shape[0]-1)); c=bl[yi,xi]
        c=c/ (c.max()+1e-4); return lift+(1-lift)*c
    return f

# ---- opaque tumbling flecks (gold leaf / glitter snow), drawn with alpha-over ----
_EC={}
def estamp(a,b,th):
    k=(round(a*2)/2,round(b*2)/2,round(th/(math.pi/12))%12)
    if k in _EC: return _EC[k]
    a,b,th=k[0],k[1],k[2]*math.pi/12
    R=int(math.ceil(max(a,b)))+2; y,x=np.mgrid[-R:R+1,-R:R+1].astype(np.float32)
    c,s=math.cos(th),math.sin(th); u=(x*c+y*s)/max(a,0.5); v=(-x*s+y*c)/max(b,0.5)
    d=np.sqrt(u*u+v*v); st=np.clip((1.0-d)*max(a,b)*0.9+0.5,0,1)  # ~1px soft edge
    _EC[k]=st; return st
def over(colA,alpha,x,y,a,b,th,col,op):
    st=estamp(a,b,th)*op; R=st.shape[0]//2; H,W=alpha.shape
    xi,yi=int(round(x)),int(round(y)); x0,y0=xi-R,yi-R; x1,y1=x0+st.shape[1],y0+st.shape[0]
    if x1<=0 or y1<=0 or x0>=W or y0>=H: return
    sx0,sy0=max(0,-x0),max(0,-y0); sx1=st.shape[1]-max(0,x1-W); sy1=st.shape[0]-max(0,y1-H)
    sl=(slice(max(0,y0),min(H,y1)),slice(max(0,x0),min(W,x1))); s=st[sy0:sy1,sx0:sx1]
    colA[sl]=colA[sl]*(1-s[...,None])+np.array(col,np.float32)*s[...,None]; alpha[sl]=alpha[sl]*(1-s)+s
class Flecks:
    """each fleck: own position path (fall or orbit), size, aspect, spin rate (int per loop), tumble phase -> glint"""
    def __init__(s,rng,n,size=(1.5,5),aspect=(0.25,0.7),spin=(8,30),base=(0.25,0.5),glint=(0.9,1.4),dof=None):
        s.n=n; s.z=rng.random(n); s.a=size[0]+(size[1]-size[0])*s.z*(0.5+0.5*rng.random(n))
        s.asp=rng.uniform(*aspect,n); s.spin=rng.integers(spin[0],spin[1],n)*np.where(rng.random(n)<.5,1,-1); s.sp=rng.random(n)*TAU
        s.tum=rng.integers(spin[0],spin[1],n); s.tp=rng.random(n)*TAU
        s.base=rng.uniform(*base,n); s.gl=rng.uniform(*glint,n)
    def draw(s,colA,alpha,glow,X,Y,t,sc,col,vis=None):
        for i in range(s.n):
            if vis is not None and vis[i]<=0.01: continue
            th=s.sp[i]+TAU*s.spin[i]*t/T; tm=abs(math.cos(s.tp[i]+TAU*s.tum[i]*t/T))
            b=s.a[i]*(0.15+0.85*tm)*s.asp[i]+0.4  # edge-on when tumbling
            lum=s.base[i]+s.gl[i]*tm**10            # catches light when face-on
            op=(0.55+0.45*s.z[i])*(1 if vis is None else vis[i])
            c=np.minimum(np.array(col)*lum,1.2)
            over(colA,alpha,X[i]*sc,Y[i]*sc,s.a[i]*sc+0.3,b*sc,th,c,op)
            if tm**10>0.4 and glow is not None: splat(glow,X[i]*sc,Y[i]*sc,s.a[i]*2.2*sc,col,0.35*tm**10*op)
