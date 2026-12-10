# star layers per reference measurements (사랑안해_2/3), canvas 2640x960 @60fps, seamless loop
import numpy as np
W,H,FPS=2640,960,60
def cross(size,diag=0.5,core=1.0):
    r=int(size); y,x=np.mgrid[-r:r+1,-r:r+1].astype(np.float32); s=size/2.0
    ax=np.exp(-(y/(0.03*size+0.7))**2)*np.clip(1-np.abs(x)/s,0,1)**1.2+np.exp(-(x/(0.03*size+0.7))**2)*np.clip(1-np.abs(y)/s,0,1)**1.2
    u=(x+y)/1.414;v=(x-y)/1.414
    dg=diag*(np.exp(-(u/(0.03*size+0.6))**2)*np.exp(-np.abs(v)/(s*0.22))+np.exp(-(v/(0.03*size+0.6))**2)*np.exp(-np.abs(u)/(s*0.22)))
    glow=np.exp(-(x*x+y*y)/(2*(size*0.07)**2))*core+0.28*np.exp(-(x*x+y*y)/(2*(size*0.2)**2))
    return np.clip(ax+dg+glow,0,1.5)
def dot(size):
    r=int(max(2,size*2)); y,x=np.mgrid[-r:r+1,-r:r+1].astype(np.float32); return np.exp(-(x*x+y*y)/(2*(size*0.6)**2))
def add(img,spr,cx,cy,a,col):
    h,w=spr.shape;x0=int(round(cx))-w//2;y0=int(round(cy))-h//2
    xa,ya=max(0,x0),max(0,y0);xb,yb=min(W,x0+w),min(H,y0+h)
    if xa>=xb or ya>=yb: return
    s=spr[ya-y0:yb-y0,xa-x0:xb-x0][...,None]*a
    img[ya:yb,xa:xb]+=s*np.array(col,np.float32)
class Twinkle:
    def __init__(s,L,n=110,seed=1,ymax=0.62):
        r=np.random.default_rng(seed);s.L=L
        s.x=r.uniform(0,W,n);s.y=(r.uniform(0,1,n)**1.3)*H*ymax
        s.size=np.clip(r.lognormal(np.log(27),0.28,n),14,74)
        # period: integer divisors of loop so it repeats; each star pulses k times per loop
        s.k=r.integers(1,3,n);s.ph=r.uniform(0,1,n)
        s.fw=1.57  # half-max width (s)
        s.spr={}
    def frame(s,img,t):
        for i in range(len(s.x)):
            P=s.L/s.k[i];u=((t/P+s.ph[i])%1.0)*P-P/2      # time from peak
            a=0.21+0.79*np.exp(-(u/(s.fw/2.355))**2*0.5)
            a*=1.15
            key=int(s.size[i]*(0.55+0.45*a)*2.0+0.5)
            if key<5: key=5
            if key not in s.spr: s.spr[key]=cross(key)
            add(img,s.spr[key],s.x[i],s.y[i],a,(1.0,0.97,1.0))
class Stream:
    # radial stars from vanishing point; speed ∝ radius (zoom rate z per second)
    def __init__(s,L,n=520,seed=2,vp=(W/2,H*0.65),z=0.068,life=(1.2,2.0)):
        r=np.random.default_rng(seed);s.L=L;s.vp=vp;s.z=z
        s.t0=r.uniform(0,L,n);s.ang=r.uniform(0,2*np.pi,n);s.r0=r.uniform(120,1500,n)
        s.life=r.uniform(*life,n);s.sz=r.uniform(1.4,3.2,n);s.br=r.uniform(0.6,1.0,n)
        s.spr={}
    def frame(s,img,t,zmul=1.0):
        for i in range(len(s.t0)):
            for dt in ((t-s.t0[i])%s.L,(t-s.t0[i])%s.L+s.L):
                if dt>s.life[i]: continue
                rr=s.r0[i]*np.exp(s.z*zmul*dt)
                x=s.vp[0]+rr*np.cos(s.ang[i]);y=s.vp[1]+rr*np.sin(s.ang[i])*0.75
                f=dt/s.life[i];a=s.br[i]*min(1,f/0.25)*min(1,(1-f)/0.2)*0.9
                k=round(s.sz[i]*(0.8+rr/1500),1)
                if k not in s.spr: s.spr[k]=dot(k)
                add(img,s.spr[k],x,y,a,(0.95,0.95,1.0))
