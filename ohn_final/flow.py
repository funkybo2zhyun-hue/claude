# flow-map advection of a printed particle band along its own spiral path (loop-periodic, per-pixel phase noise)
import numpy as np, cv2, math
from kit import T, TAU
def smooth_noise(H,W,scale,seed):
    rng=np.random.default_rng(seed); n=rng.random((H,W)).astype(np.float32)
    k=int(scale)|1; n=cv2.GaussianBlur(n,(0,0),scale/3)
    r=n.ravel().argsort().argsort().reshape(H,W).astype(np.float32)/(H*W)   # uniform 0..1
    return r
def floor_bg(P,sc,k=71):
    ks=max(3,int(k*sc)|1); e=cv2.erode(P,np.ones((ks,ks),np.uint8)); e=cv2.dilate(e,np.ones((ks//2|1,ks//2|1),np.uint8))
    return cv2.GaussianBlur(e,(0,0),k*sc/3)
class SpiralFlow:
    """D = P - floor inside band M; out = P + M*(flow(D)-D). Content travels toward +angle (clockwise on screen)."""
    def __init__(s,P,sc,c,rc_tab,band=(0.70,1.30),awin=None,deg_per_s=8.0,period=None,spread=0.05,exclude=None,seed=1,noise=140):
        H,W=P.shape[:2]; s.H,s.W=H,W; s.P=P
        yy,xx=np.mgrid[0:H,0:W].astype(np.float32); cx,cy=c[0]*sc,c[1]*sc; s.cx,s.cy=cx,cy
        s.a=np.arctan2(yy-cy,xx-cx); s.r=np.hypot(xx-cx,yy-cy)
        A=np.radians(np.array([p[0] for p in rc_tab],np.float32)); R=np.array([p[1] for p in rc_tab],np.float32)*sc
        s.A,s.R=A,R
        s.rho=s.r/s.rc(s.a)
        lo,hi=band; bw=0.08
        m=np.clip((s.rho-lo)/bw,0,1)*np.clip((hi-s.rho)/bw,0,1)
        if awin is not None:
            a0,a1,f=[math.radians(v) for v in awin]; ad=np.degrees(s.a)
            m*=np.clip((s.a-a0)/f,0,1)*np.clip((a1-s.a)/f,0,1)
        if exclude is not None: m*=(1-exclude)
        s.M=m.astype(np.float32)
        Bg=floor_bg(P,sc); D=np.clip(P-Bg,0,None)
        # source band wider than output band so flow never samples outside
        ms=np.clip((s.rho-lo+0.06)/bw,0,1)*np.clip((hi+0.06-s.rho)/bw,0,1)
        if exclude is not None: ms*=(1-exclude)
        s.D=(D*ms[...,None]).astype(np.float32)
        s.P0=P-s.D*s.M[...,None]   # what's under the moving band (P - D)
        s.Pd=period or T/16; s.Delta=math.radians(deg_per_s)*s.Pd; s.spread=spread
        s.n=smooth_noise(H,W,noise*sc,seed)
        ys,xs=np.where(s.M>0.003); s.box=(ys.min(),ys.max()+1,xs.min(),xs.max()+1)
    def rc(s,a):
        return np.interp(a,s.A,s.R,period=TAU).astype(np.float32)
    def frame(s,t):
        y0,y1,x0,x1=s.box; a=s.a[y0:y1,x0:x1]; rho=s.rho[y0:y1,x0:x1]; n=s.n[y0:y1,x0:x1]
        acc=np.zeros((y1-y0,x1-x0,3),np.float32)
        for k in (0.0,0.5):
            ph=(t/s.Pd+n+k)%1.0; w=1-np.abs(2*ph-1)
            off=(ph-0.5)*s.Delta; asrc=a-off; rs=rho/(1+s.spread*(ph-0.5))*s.rc(asrc)
            mx=(s.cx+rs*np.cos(asrc)).astype(np.float32); my=(s.cy+rs*np.sin(asrc)).astype(np.float32)
            acc+=cv2.remap(s.D,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)*w[...,None]
        out=s.P.copy(); M=s.M[y0:y1,x0:x1,None]
        out[y0:y1,x0:x1]=s.P0[y0:y1,x0:x1]+M*acc+(1-M)*0  # P0 already = P outside M
        return out

class PolarRing:
    """Unwrap a printed spiral band to a polar strip, close it into a ring (clone + crossfade over the empty arc),
    then rotate the strip one full lap per loop (rigid in polar space = no smear). Output windowed to the band."""
    def __init__(s,P,sc,c,rc_tab,band=(0.62,1.38),awin=(-165,132,25),exclude=None,src_win=None,laps=1,
                 shear=((2.0,2,0.3),(1.5,3,1.7)),floor_k=71,ncols=None,nrows=None,low_sigma=None,gain=1.0):
        H,W=P.shape[:2]; s.P=P; cx,cy=c[0]*sc,c[1]*sc; s.cx,s.cy=cx,cy
        s.A=np.radians(np.array([p[0] for p in rc_tab],np.float32)); s.R=np.array([p[1] for p in rc_tab],np.float32)*sc
        yy,xx=np.mgrid[0:H,0:W].astype(np.float32); a=np.arctan2(yy-cy,xx-cx); r=np.hypot(xx-cx,yy-cy)
        rho=r/s.rc(a); s.a,s.rho=a,rho; lo,hi=band; s.lo,s.hi=lo,hi
        bw=0.07; m=np.clip((rho-lo-0.02)/bw,0,1)*np.clip((hi-0.02-rho)/bw,0,1)
        a0,a1,f=[math.radians(v) for v in awin]
        m*=np.clip((a-a0)/f,0,1)*np.clip((a1-a)/f,0,1)
        if exclude is not None: m*=(1-exclude)
        s.M=m.astype(np.float32)
        Bg=floor_bg(P,sc,floor_k); D=np.clip(P-Bg,0,None)
        if exclude is not None: D=D*(1-exclude)[...,None]
        if low_sigma:
            Dl=cv2.GaussianBlur(D,(0,0),low_sigma*sc); D=np.clip(D-Dl,0,None)
        s.P0=P-D*s.M[...,None]; s.gain=gain
        # polar strip
        NC=ncols or int(TAU*float(s.R.max())*1.15); NR=nrows or int((hi-lo)*float(s.R.max())*1.15)
        s.NC,s.NR=NC,NR
        u=(np.arange(NC,dtype=np.float32)+0.5)/NC*TAU-math.pi; v=lo+(np.arange(NR,dtype=np.float32)+0.5)/NR*(hi-lo)
        UU,VV=np.meshgrid(u,v); RR=VV*s.rc(UU)
        mx=(cx+RR*np.cos(UU)).astype(np.float32); my=(cy+RR*np.sin(UU)).astype(np.float32)
        S=cv2.remap(D.astype(np.float32),mx,my,cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT)
        S=np.clip(S,0,None)
        # source angular validity: only the real band [sa0, sa1]; fill the empty arc by cloning the strip segment before it
        sa0,sa1=[math.radians(v) for v in (src_win or (awin[0],awin[1]))]
        i0=int((sa0+math.pi)/TAU*NC); i1=int((sa1+math.pi)/TAU*NC)   # valid columns i0..i1
        gap=NC-(i1-i0)        # empty columns (wrapping)
        xf=int(NC*25/360)     # crossfade width
        ring=np.zeros_like(S); valid=S[:,i0:i1]; Lv=valid.shape[1]
        ring[:,:Lv]=valid
        # fill: take the last (gap+xf) columns of the valid band again? use a middle chunk for variety
        need=gap+xf; st=max(0,(Lv-need)//2); chunk=valid[:,st:st+need]
        w=np.ones(need,np.float32); w[:xf]=np.linspace(0,1,xf); 
        # chunk starts at column Lv-xf (overlaps end of valid with crossfade), wraps to column xf-? end crossfade into start
        cols=(np.arange(need)+Lv-xf)%NC
        wend=np.ones(need,np.float32); wend[-xf:]=np.linspace(1,0,xf)
        ww=w*wend
        # positions where chunk overlaps start of ring (wrapped) need crossfade with ring start
        base=ring[:,cols]
        # blend: in overlap at start (first xf of chunk) blend with valid end; at chunk end blend into ring start
        overlap_start=np.arange(need)<xf; overlap_end=np.arange(need)>=need-xf
        bw_=np.where(overlap_start,w,np.where(overlap_end,wend,1.0)).astype(np.float32)
        ring[:,cols]=base*(1-bw_)[None,:,None]+chunk*bw_[None,:,None]
        s.S=ring; s.i0=i0   # ring column 0 == angle at i0
        s.laps=laps; s.shear=shear
    def rc(s,a): return np.interp(a,s.A,s.R,period=TAU).astype(np.float32)
    def frame(s,t,extra=None):
        ys,xs=np.where(s.M>0.003) if not hasattr(s,'box') else (None,None)
        if not hasattr(s,'box'): s.box=(ys.min(),ys.max()+1,xs.min(),xs.max()+1)
        y0,y1,x0,x1=s.box; a=s.a[y0:y1,x0:x1]; rho=s.rho[y0:y1,x0:x1]
        sh=TAU*s.laps*t/T
        for amp,m,ph in s.shear:
            sh=sh+math.radians(amp)*np.sin(TAU*m*t/T+ph+ (rho-1)*5.0)
        ang=a-sh                                   # source angle
        col=((ang+math.pi)/TAU*s.NC - s.i0)%s.NC
        row=(rho-s.lo)/(s.hi-s.lo)*s.NR-0.5
        o=cv2.remap(s.S,col.astype(np.float32),row.astype(np.float32),cv2.INTER_CUBIC,borderMode=cv2.BORDER_WRAP)
        o=np.clip(o,0,None)
        out=s.P.copy(); M=s.M[y0:y1,x0:x1,None]
        out[y0:y1,x0:x1]=s.P0[y0:y1,x0:x1]+M*o*s.gain
        return out

class FieldFlow:
    """Flow-map advection along a polyline-derived smooth vector field (for soft textures: clouds, mist, haze).
    Small displacement per phase so the crossfade is invisible; optional outward spread (billow) from the path."""
    def __init__(s,P,sc,pts,mask,delta=30,period=None,spread=0.0,noise=420,seed=3,sigma=160,floor_k=None):
        H,W=P.shape[:2]; s.P=P; s.sc=sc
        Pp=np.array(pts,np.float32)*sc
        # dense samples along path with tangents
        seg=[];tg=[]
        for i in range(len(Pp)-1):
            a,b=Pp[i],Pp[i+1]; L=np.linalg.norm(b-a); n=max(2,int(L/4))
            for k in range(n): seg.append(a+(b-a)*k/n); tg.append((b-a)/L)
        seg=np.array(seg); tg=np.array(tg)
        # vector field: gaussian-weighted tangents (accumulate on grid then blur)
        vx=np.zeros((H,W),np.float32); vy=np.zeros((H,W),np.float32); wt=np.zeros((H,W),np.float32)
        for (x,y),(tx,ty) in zip(seg,tg):
            xi,yi=int(x),int(y)
            if 0<=xi<W and 0<=yi<H: vx[yi,xi]+=tx; vy[yi,xi]+=ty; wt[yi,xi]+=1
        sg=sigma*sc
        vx=cv2.GaussianBlur(vx,(0,0),sg); vy=cv2.GaussianBlur(vy,(0,0),sg); wt=cv2.GaussianBlur(wt,(0,0),sg)
        nrm=np.sqrt(vx**2+vy**2)+1e-6; s.vx=(vx/nrm).astype(np.float32); s.vy=(vy/nrm).astype(np.float32)
        # outward normal relative to path (for spread): gradient of path-distance
        dist=np.full((H,W),255,np.uint8); 
        img=np.ones((H,W),np.uint8)*255
        for (x,y) in seg:
            xi,yi=int(x),int(y)
            if 0<=xi<W and 0<=yi<H: img[yi,xi]=0
        dt=cv2.distanceTransform(img,cv2.DIST_L2,5); gy,gx=np.gradient(cv2.GaussianBlur(dt,(0,0),6*sc))
        gn=np.sqrt(gx**2+gy**2)+1e-6; s.nx=(gx/gn).astype(np.float32); s.ny=(gy/gn).astype(np.float32)
        s.M=mask.astype(np.float32); s.delta=delta*sc; s.Pd=period or T/4; s.spread=spread*sc
        s.n=smooth_noise(H,W,noise*sc,seed)
        ys,xs=np.where(s.M>0.003); s.box=(ys.min(),ys.max()+1,xs.min(),xs.max()+1)
        s.Ppad=P
    def frame(s,t,src=None):
        src=s.P if src is None else src
        y0,y1,x0,x1=s.box; H,W=src.shape[:2]
        yy,xx=np.mgrid[y0:y1,x0:x1].astype(np.float32)
        vx=s.vx[y0:y1,x0:x1]; vy=s.vy[y0:y1,x0:x1]; nx=s.nx[y0:y1,x0:x1]; ny=s.ny[y0:y1,x0:x1]; n=s.n[y0:y1,x0:x1]
        acc=np.zeros((y1-y0,x1-x0,3),np.float32)
        for k in (0.0,0.5):
            ph=(t/s.Pd+n+k)%1.0; w=1-np.abs(2*ph-1); o=(ph-0.5)
            mx=xx-vx*o*s.delta-nx*o*s.spread; my=yy-vy*o*s.delta-ny*o*s.spread
            acc+=cv2.remap(src,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)*w[...,None]
        out=src.copy(); M=s.M[y0:y1,x0:x1,None]
        out[y0:y1,x0:x1]=src[y0:y1,x0:x1]*(1-M)+acc*M
        return out
