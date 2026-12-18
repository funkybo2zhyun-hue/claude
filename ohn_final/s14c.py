from common import *
import os
AMP=float(os.environ.get('AMP','2.4'))
from dust import Dust, Flakes2
from bokeh import Bokeh, scene_col
import cv2
def build(sc):
    rng=np.random.default_rng(14)
    P=load('14c',sc); H,W=P.shape[:2]
    G=circle_mask(H,W,(1335,742),722,sc,12)
    FPS=30 if sc<1 else 60; DU=Dust(P,sc,N=int(200000/(0.25/(sc*sc))**0 * (1 if sc<1 else 3.2)),C=40,travel=(30,60),fps=FPS); P0=DU.P0
    FK=Flakes2(DU.spr,DU.vx,DU.vy,sc,fps=FPS)
    BK=Bokeh(np.random.default_rng(141),34,W,H,sc,colfn=scene_col(P,sc))
    # gold leaf flecks streaming clockwise along the crescent (top -> right -> bottom)
    NG=700
    gf=Flecks(rng,NG,size=(1.5,6.0),aspect=(0.3,0.8),spin=(6,24),base=(0.35,0.6),glint=(0.8,1.3))
    gcol=[(0.95,0.74,0.42),(0.85,0.62,0.33),(1.0,0.84,0.58)]; gci=rng.integers(0,3,NG)
    def arc(a):
        a=(a+math.pi)%TAU-math.pi; return np.clip(1-np.abs((a-0.15)/1.95)**3,0,1)
    # snow in the water: slow, sinking, white flecks tinted by gold light
    NS=160; spos=fall_pos(rng,NS,(620,20,2050,880),laps=(1,1),sway=(12,50))
    sf=Flecks(rng,NS,size=(1.5,4.5),aspect=(0.5,0.9),spin=(4,14),base=(0.45,0.7),glint=(0.4,0.8))
    # snow outside the glass: cool, faster (air), soft
    out=Flakes(rng,140,(0,-20,2640,980),laps=(2,3),size=(2.0,9),sway=(15,60),bright=(0.2,0.55))
    fl=flame_mask(P,1325,745,40,sc,0.8); fg=glow(H,W,1325,735,110,sc); sg=glow(H,W,1325,465,90,sc)
    n1=pnoise(rng,0,6,45,95); n2=pnoise(rng,0,4,8,20)
    glints=[(1325,250),(1440,465),(1205,470),(1330,640),(1385,420),(1270,520)]; gph=[0.0,0.25,0.5,0.75,0.375,0.875]
    def frame(t):
        colA=np.zeros_like(P); al=np.zeros(P.shape[:2],np.float32); gl=np.zeros_like(P)
        Xs,Ys,vs=spos(t); sf.draw(colA,al,gl,Xs,Ys,t,sc,(0.92,0.9,0.86),vs)
        du=DU.render(t); du=0.6*du+0.4*cv2.GaussianBlur(du,(0,0),2.4*sc); FK.draw(du,t)
        base=np.clip(P0+du,0,1)
        img=comp(base,colA,al,gl,G)
        outer=np.zeros_like(P); out.draw(outer,t,sc,lambda X,Y,z:(0.72,0.8,0.95))
        acc=outer*(1-G[...,None])
        f=0.5+0.35*n1(t)+0.3*n2(t); acc+=fl[...,None]*np.array([1,0.75,0.4])*0.35*f+fg[...,None]*np.array([1,0.6,0.25])*0.10*f
        br=0.5+0.5*math.sin(TAU*4*t/T); acc+=sg[...,None]*np.array([1,0.92,0.78])*0.10*br
        for (gx,gy),ph in zip(glints,gph):
            u=((t/BAR)-ph)%1.0; p=math.exp(-((u-0.5)/0.09)**2)
            if p>0.02: splat(acc,gx*sc,gy*sc,7*sc,(1,0.95,0.85),0.9*p); splat(acc,gx*sc,gy*sc,22*sc,(1,0.85,0.6),0.18*p)
        acc+=BK.draw(H,W,t)
        return screen(img,acc)
    return frame,(W,H)
if __name__=='__main__': run(build,'14c')
