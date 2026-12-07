# overall lens bokeh layer: big soft discs in front of the scene, each with its own size/depth/drift/breath/colour
import numpy as np, math, cv2
from kit import T, TAU
_BC={}
def disc(R):
    k=round(R*2)/2
    if k in _BC: return _BC[k]
    n=int(math.ceil(k))+3; y,x=np.mgrid[-n:n+1,-n:n+1].astype(np.float32); d=np.hypot(x,y)/k
    edge=np.clip((1-d)*k/1.6,0,1)                      # ~1.6px soft edge, lens-like crisp disc
    body=0.78+0.22*d**4                                # slightly brighter rim (onion ring)
    st=(edge*body).astype(np.float32); st=cv2.GaussianBlur(st,(0,0),max(0.6,k*0.03)); _BC[k]=st; return st
_FC={}
def fringe(R,f):
    # RGB stamp: red channel disc slightly larger, blue slightly smaller -> warm/cyan lens fringe at the rim
    k=(round(R*2)/2,round(f*50)/50)
    if k in _FC: return _FC[k]
    big=disc(k[0]*(1+k[1])); n=big.shape[0]
    def pad(a):
        p=(n-a.shape[0])//2; return np.pad(a,((p,n-a.shape[0]-p),(p,n-a.shape[0]-p)))
    r=big; g=pad(disc(k[0])); b=pad(disc(k[0]*(1-k[1])))
    st=np.stack([r,g,b],2).astype(np.float32); _FC[k]=st; return st
class Bokeh:
    def __init__(s,rng,n,W,H,sc,size=(18,70),op=(0.09,0.24),colfn=None,avoid=None,drift=(25,110),region=None):
        s.n=n; s.sc=sc
        x0,y0,x1,y1=region or (0,0,2640,960)
        s.x=rng.uniform(x0,x1,n); s.y=rng.uniform(y0,y1,n)
        z=rng.random(n); s.z=z
        s.R=size[0]+(size[1]-size[0])*z**1.5               # near = bigger
        s.op=(op[0]+(op[1]-op[0])*rng.random(n))*(1.15-0.45*z)  # big ones fainter
        s.ax=rng.uniform(*drift,n)*(0.5+0.5*z); s.ay=s.ax*rng.uniform(0.3,0.8,n)
        s.cx=rng.integers(1,3,n)*np.where(rng.random(n)<.5,1,-1); s.cy=rng.integers(1,3,n); s.px=rng.random(n)*TAU; s.py=rng.random(n)*TAU
        s.bk=rng.integers(2,6,n); s.bp=rng.random(n)*TAU   # breathing (integer cycles per loop)
        pal=np.array([(1.0,0.55,0.15),(1.0,0.74,0.30),(1.0,0.42,0.12),(0.30,0.58,1.0),(0.20,0.78,0.90),(1.0,0.45,0.40)],np.float32)  # amber, gold, deep orange, blue, teal, rose
        s.col=[]
        for i in range(n):
            base=np.array(colfn(s.x[i],s.y[i]) if colfn else (0.85,0.9,1.0),np.float32)
            warmth=float(base[0]-base[2])                    # warm surroundings -> amber/gold, cool -> blues
            pw=np.array([1.3,1.1,0.8,0.55,0.5,0.45])+np.array([1,1,1,-1,-1,0])*warmth*4
            pw=np.clip(pw,0.05,None); k=rng.choice(6,p=pw/pw.sum())
            c=pal[k]*rng.uniform(0.9,1.05,3); s.col.append(tuple(np.clip(c,0,1)))
        s.fr=rng.uniform(0.04,0.09,n)                       # chromatic fringe size (fraction of radius)
    def draw(s,H,W,t):
        acc=np.zeros((H,W,3),np.float32); sc=s.sc
        for i in range(s.n):
            X=(s.x[i]+s.ax[i]*math.sin(TAU*s.cx[i]*t/T+s.px[i]))*sc; Y=(s.y[i]+s.ay[i]*math.sin(TAU*s.cy[i]*t/T+s.py[i]))*sc
            br=0.55+0.45*math.sin(TAU*s.bk[i]*t/T+s.bp[i])**2
            st=fringe(s.R[i]*sc,s.fr[i]); R=st.shape[0]//2; xi,yi=int(round(X)),int(round(Y))
            xa,ya,xb,yb=xi-R,yi-R,xi+R+1,yi+R+1
            if xb<=0 or yb<=0 or xa>=W or ya>=H: continue
            sx0,sy0=max(0,-xa),max(0,-ya); sx1=st.shape[1]-max(0,xb-W); sy1=st.shape[0]-max(0,yb-H)
            acc[max(0,ya):min(H,yb),max(0,xa):min(W,xb)]+=st[sy0:sy1,sx0:sx1]*(np.array(s.col[i],np.float32)*s.op[i]*br)
        return acc
def scene_col(P,sc,warm_boost=1.0):
    bl=cv2.GaussianBlur(P,(0,0),60*sc)
    def f(x,y):
        c=bl[int(np.clip(y*sc,0,bl.shape[0]-1)),int(np.clip(x*sc,0,bl.shape[1]-1))].astype(np.float32)
        c=c/(c.max()+1e-4); return tuple(0.5+0.5*c)
    return f
