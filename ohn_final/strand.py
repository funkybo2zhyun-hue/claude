# 14C gold-dust swirl rebuilt as real particles: streamers with their own radius/width/weave/speed modulation,
# dust points splatted with motion blur, haze = blurred dust (moves with it), big flecks glint.
import numpy as np, math, cv2
from kit import T, TAU
PROF=[(-175,0.127,1.02,0.169),(-165,0.147,1.06,0.173),(-155,0.212,1.095,0.184),(-145,0.33,1.138,0.169),(-135,0.395,1.141,0.161),(-125,0.345,1.129,0.174),(-115,0.295,1.094,0.148),(-105,0.237,1.039,0.124),(-95,0.24,1.001,0.115),(-85,0.217,0.989,0.131),(-75,0.215,1.017,0.111),(-65,0.226,1.042,0.126),(-55,0.224,1.059,0.137),(-45,0.272,1.069,0.148),(-35,0.321,1.089,0.151),(-25,0.324,1.1,0.153),(-15,0.269,1.054,0.138),(-5,0.262,1.031,0.139),(5,0.266,1.021,0.15),(15,0.265,1.013,0.159),(25,0.232,1.013,0.163),(35,0.237,1.014,0.171),(45,0.236,0.988,0.164),(55,0.231,0.996,0.174),(65,0.243,1.004,0.176),(75,0.227,0.991,0.16),(85,0.248,0.972,0.16),(95,0.207,0.955,0.147),(105,0.187,0.967,0.134),(115,0.187,0.996,0.136),(125,0.134,1.029,0.152),(135,0.07,1.124,0.2),(145,0.037,1.091,0.213),(155,0.054,1.171,0.162),(165,0.052,1.088,0.195),(175,0.075,0.99,0.166)]
PA=np.radians([p[0] for p in PROF]); PD=np.array([p[1] for p in PROF]); PM=np.array([p[2] for p in PROF]); PS=np.array([p[3] for p in PROF])
RC=[(-180,410),(-150,432),(-120,410),(-90,410),(-60,435),(-30,455),(0,430),(30,372),(60,330),(90,322),(120,390),(150,420)]
RA=np.radians([p[0] for p in RC]); RR=np.array([p[1] for p in RC],float)
def itp(a,X,Y): return np.interp(a,X,Y,period=TAU)
def splat_pts(acc,x,y,col,w):
    H,W=acc.shape[:2]; x0=np.floor(x).astype(int); y0=np.floor(y).astype(int); fx=x-x0; fy=y-y0
    ok=(x0>=0)&(y0>=0)&(x0<W-1)&(y0<H-1)
    x0,y0,fx,fy,w,col=x0[ok],y0[ok],fx[ok],fy[ok],w[ok],col[ok]
    for dx,dy,ww in ((0,0,(1-fx)*(1-fy)),(1,0,fx*(1-fy)),(0,1,(1-fx)*fy),(1,1,fx*fy)):
        v=(w*ww)[:,None]*col
        for c in range(3): np.add.at(acc[...,c],(y0+dy,x0+dx),v[:,c])
class Swirl:
    def __init__(s,sc,c=(1330,480),n=22000,nstream=9,seed=7,fps=30):
        rng=np.random.default_rng(seed); s.sc=sc; s.c=c; s.fps=fps
        # streamers: each its own radial centre offset, width, weave (integer cycles), speed modulation
        s.st=[dict(off=rng.normal(0,0.09),wid=rng.uniform(0.12,0.45),wm=int(rng.integers(1,4)),wa=rng.uniform(0.02,0.07),wp=rng.random()*TAU,
                   sm=int(rng.integers(1,4)),sa=rng.uniform(0.15,0.4),sp=rng.random()*TAU,amp=rng.uniform(0.6,1.2)) for _ in range(nstream)]
        s.n=n; s.k=rng.integers(0,nstream,n)
        s.a0=rng.random(n)*TAU
        s.z=rng.standard_t(4,n)*0.8                # across the band; heavy tails = loose wisps
        s.jit=rng.normal(0,1,n)*0.012            # fine radial jitter
        s.lap=np.where(rng.random(n)<0.18,2,1)  # a few faster grains (inner current)
        s.sz=rng.uniform(0.5,1.0,n)**2
        s.br=rng.lognormal(0,0.6,n)
        s.tw=rng.integers(8,30,n); s.tp=rng.random(n)*TAU
        g=np.array([(1.0,0.80,0.52),(0.95,0.72,0.42),(1.0,0.88,0.66),(0.9,0.66,0.38)],np.float32)
        s.col=g[rng.integers(0,4,n)]*rng.uniform(0.9,1.05,(n,1)).astype(np.float32)
        s.SK=[(np.array([d['off'] for d in s.st])),]
    def pos(s,t):
        st=s.st; k=s.k
        off=np.array([d['off'] for d in st])[k]; wid=np.array([d['wid'] for d in st])[k]
        wm=np.array([d['wm'] for d in st])[k]; wa=np.array([d['wa'] for d in st])[k]; wp=np.array([d['wp'] for d in st])[k]
        sm=np.array([d['sm'] for d in st])[k]; sa=np.array([d['sa'] for d in st])[k]; sp=np.array([d['sp'] for d in st])[k]
        a=s.a0+TAU*s.lap*t/T+sa*np.sin(TAU*sm*t/T+sp+s.a0*0)            # streamer-wide surge (bunching/stretching)
        a=(a+math.pi)%TAU-math.pi
        mu=itp(a,PA,PM); sd=itp(a,PA,PS)
        rho=mu+off+s.z*sd*wid+wa*np.sin(wm*a+TAU*wm*t/T*0+wp+TAU*t/T*wm)+s.jit
        r=rho*itp(a,RA,RR)
        x=s.c[0]+r*np.cos(a); y=s.c[1]+r*np.sin(a)
        dens=itp(a,PA,PD)/0.33
        return x,y,a,dens
    def render(s,H,W,t,amp=1.0):
        sc=s.sc; acc=np.zeros((H,W,3),np.float32)
        tw=0.6+0.4*np.sin(TAU*s.tw*t/T+s.tp)**2
        ampk=np.array([d['amp'] for d in s.st])[s.k]
        for j in range(3):                                   # motion blur: 3 sub-steps over the frame
            x,y,a,dens=s.pos(t-j/(3*s.fps))
            w=s.br*s.sz*tw*np.clip(dens,0,1.3)**2.0*ampk/3
            splat_pts(acc,x*sc,y*sc,s.col,w)
        core=acc*0.55*amp
        haze=(cv2.GaussianBlur(acc,(0,0),5*sc)*1.6+cv2.GaussianBlur(acc,(0,0),18*sc)*2.2)*amp
        return core,haze
