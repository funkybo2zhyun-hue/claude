# 14C strand v06: rebuild the ORIGINAL strand from its own pixels as moving dust.
# Particles are sampled from the original strand detail (density & colour), each passes through its own
# source pixel at mid-life while gliding along the strand's measured direction -> same shape, flowing contents.
import numpy as np, math, cv2
from kit import T, TAU
from t14b import clean14
from strand import splat_pts
def tangent_field(L,sc,c):
    H,W=L.shape
    Lb=cv2.GaussianBlur(L,(0,0),3*sc*2)
    Ix=cv2.Sobel(Lb,cv2.CV_32F,1,0,ksize=3); Iy=cv2.Sobel(Lb,cv2.CV_32F,0,1,ksize=3)
    s=14*sc*2
    Jxx=cv2.GaussianBlur(Ix*Ix,(0,0),s); Jyy=cv2.GaussianBlur(Iy*Iy,(0,0),s); Jxy=cv2.GaussianBlur(Ix*Iy,(0,0),s)
    th=0.5*np.arctan2(2*Jxy,Jxx-Jyy)+math.pi/2
    coh=np.sqrt((Jxx-Jyy)**2+4*Jxy**2)/(Jxx+Jyy+1e-6)
    tx,ty=np.cos(th),np.sin(th)
    yy,xx=np.mgrid[0:H,0:W].astype(np.float32); a=np.arctan2(yy-c[1]*sc,xx-c[0]*sc)
    cx,cy=-np.sin(a),np.cos(a)                       # clockwise on screen
    sg=np.sign(tx*cx+ty*cy); sg[sg==0]=1; tx*=sg; ty*=sg
    w=np.clip(coh*1.6,0,1)
    vx=w*tx+(1-w)*cx; vy=w*ty+(1-w)*cy
    for _ in range(2):
        vx=cv2.GaussianBlur(vx,(0,0),6*sc*2); vy=cv2.GaussianBlur(vy,(0,0),6*sc*2)
    n=np.hypot(vx,vy)+1e-6
    return (vx/n).astype(np.float32),(vy/n).astype(np.float32)
class Dust:
    def __init__(s,P,sc,c=(1330,480),N=160000,C=16,travel=(55,110),seed=5,fps=30):
        rng=np.random.default_rng(seed); s.sc=sc; s.fps=fps; s.C=C; s.life=T/C
        P0,M=clean14(P,sc); s.P0=P0
        D=np.clip(P-P0,0,None)                        # exactly the strand that was removed
        s.vx,s.vy=tangent_field(D.mean(2),sc,c)
        D,s.spr=split_flakes(D,sc)
        L=D.mean(2); s.H,s.W=L.shape
        p=L.ravel().astype(np.float64); tot=p.sum(); p/=tot
        idx=rng.choice(L.size,size=(N,C),p=p)
        by,bx=np.divmod(idx,s.W)
        s.bx=(bx+rng.random((N,C))).astype(np.float32); s.by=(by+rng.random((N,C))).astype(np.float32)
        Dr=D.reshape(-1,3); Lr=L.ravel()+1e-6
        s.col=(Dr[idx]/Lr[idx][...,None]).astype(np.float32)          # per-particle colour (chroma of its pixel)
        s.w=np.float32(tot/N/0.5)                                     # /mean(fade) so the average image == D
        s.ph=rng.random(N); s.tr=rng.uniform(*travel,N).astype(np.float32)*sc   # px travelled per life (full-res px * sc)
        s.N=N
    def adv(s,x,y,dist,steps=6):
        h=dist/steps
        for _ in range(steps):
            xi=np.clip(x,0,s.W-1).astype(np.int32); yi=np.clip(y,0,s.H-1).astype(np.int32)
            x=x+s.vx[yi,xi]*h; y=y+s.vy[yi,xi]*h
        return x,y
    def render(s,t,subs=2):
        acc=np.zeros((s.H,s.W,3),np.float32)
        for j in range(subs):
            tt=t-j/(subs*s.fps)
            g=tt/s.life+s.ph; u=g%1.0; cyc=np.floor(g).astype(np.int64)%s.C
            ar=np.arange(s.N)
            x=s.bx[ar,cyc]; y=s.by[ar,cyc]; col=s.col[ar,cyc]
            x,y=s.adv(x,y,(u-0.5)*s.tr)
            f=np.sin(math.pi*u)**2
            splat_pts(acc,x,y,col,f*s.w/subs)
        return acc

def split_flakes(D,sc,amin=3,amax=40,thr=0.035):
    # chunky gold-leaf flakes as separate rigid sprites; returns D without them + sprite list
    L=D.mean(2); lp=cv2.GaussianBlur(L,(0,0),2.2*sc*2)
    hp=L-lp; m=(hp>thr).astype(np.uint8)
    n,lab,stats,cen=cv2.connectedComponentsWithStats(m,connectivity=8)
    keep=np.zeros(n,bool); keep[1:]=(stats[1:,4]>=amin*sc*2)&(stats[1:,4]<=amax*(sc*2)**2)
    km=keep[lab].astype(np.float32); km=cv2.dilate(km,np.ones((3,3),np.uint8)); ks=cv2.GaussianBlur(km,(0,0),0.7)
    # fill under flakes by normalized convolution of the rest
    w=1-ks; num=cv2.GaussianBlur(D*w[...,None],(0,0),3*sc*2); den=cv2.GaussianBlur(w,(0,0),3*sc*2)[...,None]+1e-4
    Dd=D*(1-ks[...,None])+(num/den)*ks[...,None]
    spr=[]
    H,W=L.shape
    for i in np.where(keep)[0]:
        x,y,w_,h_,a=stats[i]; x0,y0=max(0,x-2),max(0,y-2); x1,y1=min(W,x+w_+2),min(H,y+h_+2)
        msk=ks[y0:y1,x0:x1]*(cv2.dilate((lab[y0:y1,x0:x1]==i).astype(np.uint8),np.ones((5,5),np.uint8))>0)
        S=np.clip(D[y0:y1,x0:x1]-Dd[y0:y1,x0:x1],0,None)*(msk>0)[...,None]
        spr.append((x0,y0,S.astype(np.float32)))
    return Dd.astype(np.float32),spr
class Flakes2:
    def __init__(s,spr,vx,vy,sc,life=(2.4,4.0),travel=(50,110),seed=9,fps=30):
        rng=np.random.default_rng(seed); s.spr=spr; s.vx,s.vy=vx,vy; s.fps=fps
        n=len(spr); s.n=n
        k=np.maximum(1,np.round(T/rng.uniform(*life,n))).astype(int); s.life=T/k
        s.ph=rng.random(n); s.tr=rng.uniform(*travel,n)*sc
        s.tw=rng.integers(6,20,n); s.tp=rng.random(n)*TAU
        s.H,s.W=vx.shape
    def path(s,x,y,dist,steps=6):
        h=dist/steps
        for _ in range(steps):
            xi=int(np.clip(x,0,s.W-1)); yi=int(np.clip(y,0,s.H-1)); x+=s.vx[yi,xi]*h; y+=s.vy[yi,xi]*h
        return x,y
    def draw(s,acc,t):
        for i,(x0,y0,S) in enumerate(s.spr):
            u=(t/s.life[i]+s.ph[i])%1.0
            f=np.clip(u/0.15,0,1)*np.clip((1-u)/0.15,0,1); f=f*f*(3-2*f)
            if f<=0: continue
            h,w=S.shape[:2]; cx,cy=x0+w/2,y0+h/2
            nx,ny=s.path(cx,cy,(u-0.5)*s.tr[i])
            g=f*(0.75+0.45*math.sin(TAU*s.tw[i]*t/T+s.tp[i])**2)      # leaf tumbling: catches light on and off
            X=nx-w/2; Y=ny-h/2; xi,yi=int(math.floor(X)),int(math.floor(Y)); fx,fy=X-xi,Y-yi
            for dx,dy,ww in ((0,0,(1-fx)*(1-fy)),(1,0,fx*(1-fy)),(0,1,(1-fx)*fy),(1,1,fx*fy)):
                xa,ya=xi+dx,yi+dy; xb,yb=xa+w,ya+h
                if xa<0 or ya<0 or xb>s.W or yb>s.H: continue
                acc[ya:yb,xa:xb]+=S*(g*ww)
