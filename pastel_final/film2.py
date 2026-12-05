import numpy as np, cv2
LAM=np.array([640.,550.,460.],np.float32)
N_FILM=1.33
_rng=np.random.default_rng(99)
def _pnoise(S, octs=4, seed=0):
    g=np.random.default_rng(seed); out=np.zeros((S,S),np.float32)
    for o in range(octs):
        n=4*2**o; a=g.standard_normal((n,n)).astype(np.float32)
        a=cv2.resize(np.tile(a,(3,3)),(3*S,3*S),interpolation=cv2.INTER_CUBIC)[S:2*S,S:2*S]
        out+=a/(1.7**o)
    return out/out.std()
NOISE=[_pnoise(512,4,s) for s in range(3)]
def sample(nz,u,v):
    S=nz.shape[0]
    return cv2.remap(nz,(u%1*S).astype(np.float32),(v%1*S).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)

def render_bubble(R, env, bgpatch, T, seed, wob_phase, light_dir=(-0.45,-0.6,0.66), wob_amp=0.025, tk=1.0, hl=1.0):
    """Physically-motivated soap bubble over bgpatch (H,W,3 float, same size as returned).
    env: function(dirs)->rgb for reflection lookups. Returns rgb patch (already composited) and alpha mask."""
    S=bgpatch.shape[0]; c=S/2
    y,x=np.mgrid[0:S,0:S].astype(np.float32)
    sx=1+wob_amp*np.sin(wob_phase); sy=1/sx
    px=(x-c)/(R*sx); py=(y-c)/(R*sy)
    rr=px*px+py*py
    inside=rr<1
    edge=np.clip((1-np.sqrt(rr))*R+0.5,0,1)
    nz=np.sqrt(np.clip(1-rr,0,1))
    nx,ny=px,py
    # view along +z toward viewer: v=(0,0,1); reflect r = 2(n.v)n - v
    cos=nz
    rx,ry,rz=2*cos*nx,2*cos*ny,2*cos*nz-1
    # back surface (inner reflection, mirrored)
    bx,by,bz=-rx*0.9,ry*0.9,rz
    # thin film thickness (nm): gravity drains film -> thin top, thick bottom; swirling marbling flows
    g=np.random.default_rng(seed); o1,o2=g.uniform(0,1,2)
    lat=np.arcsin(np.clip(ny,-1,1))/np.pi+0.5        # 0 top .. 1 bottom
    lon=np.arctan2(nx,nz)/(2*np.pi)+0.5
    tp=2*np.pi
    # flow: bands rotate around + rising plumes; all periodic in T
    u=lon+0.18*np.sin(tp*(lat*1.3+T*2)+o1)+T*1.0
    v=lat*0.9+0.12*np.sin(tp*(lon*2+T*3)+o2)-T*2.0
    n1=sample(NOISE[seed%3],u+o1,v)
    n2=sample(NOISE[(seed+1)%3],u*2.1+o2,v*2.1+T*1.0)
    thick=np.clip((180+620*lat**1.3+170*n1+70*n2)*tk,40,1400)
    cos_t=np.sqrt(np.clip(1-(1-cos*cos)/N_FILM**2,0,1))
    delta=4*np.pi*N_FILM*thick[...,None]*cos_t[...,None]/LAM
    R0=((N_FILM-1)/(N_FILM+1))**2
    F=R0+(1-R0)*(1-cos)**5            # fresnel-ish amplitude growth at grazing
    film=(2*(1-np.cos(delta)))*0.5    # interference 0..2 -> 0..1
    refl=np.clip(F[...,None]*(1.2+3.6*film),0,1)
    envF=env(rx,ry,rz); envB=env(bx,by,bz)
    col=bgpatch*(1-refl)*(1-0.6*refl)+envF*refl+envB*refl*0.55
    # sharp window highlight (key light) + small rim highlight
    L=np.array(light_dir,np.float32); L/=np.linalg.norm(L)
    # window-shaped key highlight (soft rounded rectangle in reflection space) + faint secondary
    wx=(rx-L[0])/0.34; wy=(ry-L[1])/0.24
    win=np.clip(1.0-(np.abs(wx)**3+np.abs(wy)**3),0,1)**1.5*(rz>0)
    wx2=(rx-0.5)/0.10; wy2=(ry-0.55)/0.06
    win2=np.clip(1.0-np.maximum(np.abs(wx2),np.abs(wy2))**4,0,1)**2*0.35*(rz>0)
    h=np.clip(rx*L[0]+ry*L[1]+rz*L[2],0,1)
    spec=(win*0.75+win2+(h**25)*0.08)*hl
    col=col+spec[...,None]
    out=bgpatch*(1-edge[...,None])+col*edge[...,None]
    return out, edge

def make_env(bg):
    """reflection environment from the scene: sky (bright, top) from the bg's upper part, darker ground below."""
    Hh,Ww=bg.shape[:2]
    small=cv2.GaussianBlur(cv2.resize(bg,(256,96),interpolation=cv2.INTER_AREA),(0,0),3)
    def env(rx,ry,rz):
        # map direction to image: azimuth -> x, elevation -> y (up = -ry)
        az=np.arctan2(rx,-rz)/(2*np.pi)+0.5
        el=np.clip(-ry,-1,1)
        yy=(0.5-0.5*el)*95
        xx=(az%1)*255
        e=cv2.remap(small,xx.astype(np.float32),yy.astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
        return e*1.15
    return env
