from common import *
import cv2
from rig import FlameWarp, star_alpha, Pendant, clean_plate
from bokeh import Bokeh, scene_col
def build(sc):
    rng=np.random.default_rng(11)
    P0=load('11c',sc); H,W=P0.shape[:2]
    SA=star_alpha(P0,sc,(1975,395,2175,625),0.38,(2085,515),lines=[((2088,48),(2087,410),2.6)])
    star=Pendant(P0,SA,(2088,48),sc); P=clean_plate(P0,SA,sc,grow=3,radius=8)
    FW=[FlameWarp(181,540,484,10,sc),FlameWarp(450,651,594,12,sc),FlameWarp(646,733,669,15,sc),FlameWarp(369,514,495,4,sc),FlameWarp(541,614,579,8,sc)]
    lean=[(pnoise(rng,0,4,8,20),pnoise(rng,0,5,70,130)) for _ in FW]; strn=[pnoise(rng,0,5,50,110) for _ in FW]
    LAMP=[7.0,7.5,8.5,2.6,4.0]
    sw1=pnoise(rng,0,3,3,7); tw=pnoise(rng,0,3,2,5)
    BK=Bokeh(np.random.default_rng(111),36,W,H,sc,colfn=scene_col(P0,sc))
    G=circle_mask(H,W,(2100,470),428,sc,10)
    yy,xx=np.mgrid[0:H,0:W]
    snowline=np.clip((700*sc-yy)/(40*sc),0,1).astype(np.float32)   # inside globe, above the settled snow
    GW=G*snowline
    # window panes: rects x dark-sky pixels, not the globe
    R=np.zeros((H,W),np.float32)
    for x0,x1 in ((182,705),(749,1265),(1542,2572)): R[:, int(x0*sc):int(x1*sc)]=1
    lum=P.mean(2); dark=np.clip((0.30-lum)/0.10,0,1)*(P[...,2]>P[...,0])
    from PIL import ImageFilter
    Pn=np.asarray(Image.fromarray((R*dark*255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(2*sc+.5))).astype(np.float32)/255
    Pn=Pn*np.clip((720*sc-yy)/(30*sc),0,1)*(1-np.clip(circle_mask(H,W,(2100,470),445,sc,10),0,1))
    # outside snow, three depth layers, each flake own values
    far=Flakes(rng,420,(150,-20,2600,760),laps=(1,1),size=(1.0,2.2),sway=(6,20),bright=(0.20,0.45))
    mid=Flakes(rng,160,(150,-20,2600,760),laps=(1,2),size=(2.0,4.5),sway=(15,45),bright=(0.28,0.6))
    near=Flakes(rng,40,(150,-40,2600,800),laps=(2,2),size=(6,13),sway=(30,80),bright=(0.10,0.22))
    # inside globe: sinking snow + gold flecks
    sp=fall_pos(rng,150,(1700,60,2500,720),laps=(1,1),sway=(10,45)); sf=Flecks(rng,150,size=(1.6,4.6),aspect=(0.45,0.9),spin=(4,14),base=(0.45,0.7),glint=(0.5,0.9))
    gp=fall_pos(rng,90,(1700,60,2500,720),laps=(1,1),sway=(15,55)); gf=Flecks(rng,90,size=(1.4,4.0),aspect=(0.3,0.8),spin=(8,22),base=(0.35,0.6),glint=(0.9,1.4))
    # candle flames: 3 front + 2 far, own flicker each
    C=[(180,501,30,90,0.32),(451,612,30,80,0.30),(647,694,26,70,0.30),(369,503,22,40,0.14),(541,596,26,45,0.14)]
    fms=[flame_mask(P,x,y,r,sc,0.78) for x,y,r,_,_ in C]; gws=[glow(H,W,x,y+25,g,sc) for x,y,_,g,_ in C]
    nsl=[(pnoise(rng,0,6,45,95),pnoise(rng,0,4,8,22)) for _ in C]
    # outside bokeh lights twinkle
    B=[(840,640),(873,627),(1640,573)]; bms=[flame_mask(P,x,y,22,sc,0.55) for x,y in B]; bns=[pnoise(rng,0,3,3,9) for _ in B]
    glints=[(2087,430),(2150,505),(2025,505),(2087,575)]
    def frame(t):
        colA=np.zeros_like(P); al=np.zeros(P.shape[:2],np.float32); gl=np.zeros_like(P)
        x,y,v=sp(t); sf.draw(colA,al,gl,x,y,t,sc,(0.93,0.91,0.88),v)
        x,y,v=gp(t); gf.draw(colA,al,gl,x,y,t,sc,(1.0,0.8,0.48),v)
        base=P.copy()
        for k,fw in enumerate(FW):
            (cx,cy,r,g,aa),fm,(n1,n2)=C[k],fms[k],nsl[k]; f=0.5+0.35*n1(t)+0.25*n2(t)
            base=screen(base,fm[...,None]*np.array([1,0.78,0.45])*aa*f)
            a,b=lean[k]; fw.apply(base,LAMP[k]*(0.8*a(t)+0.35*b(t)),0.14*strn[k](t))
        ang=2.6*math.sin(TAU*4*t/T+0.7)+0.9*sw1(t)               # slow pendulum ~8 s
        sx=math.cos(math.radians(24*tw(t)))                      # gentle twist on the string
        star.draw(base,ang,sx,axis_x=2087)
        SX,SY=star.where((2087,507),ang)
        img=comp(base,colA,al,gl,GW)
        outer=np.zeros_like(P)
        cool=lambda X,Y,z:(0.70,0.80,0.98)
        far.draw(outer,t,sc,cool); mid.draw(outer,t,sc,cool); near.draw(outer,t,sc,cool)
        acc=outer*Pn[...,None]
        for (cx,cy,r,g,a),fm,gw,(n1,n2) in zip(C,fms,gws,nsl):
            f=0.5+0.35*n1(t)+0.25*n2(t)
            acc+=gw[...,None]*np.array([1,0.6,0.26])*a*0.35*f
        for bm,n in zip(bms,bns): acc+=bm[...,None]*np.array([1,0.75,0.45])*0.12*(0.5+0.5*n(t))
        acc+=glow(H,W,SX,SY,70,sc)[...,None]*np.array([1,0.93,0.8])*0.12*(0.5+0.5*math.sin(TAU*4*t/T))
        for k,(gx0,gy0) in enumerate(glints):
            gx,gy=star.where((gx0,gy0),ang)
            u=((t/BAR)-k*0.25)%1.0; p=math.exp(-((u-0.5)/0.08)**2)
            if p>0.02: splat(acc,gx*sc,gy*sc,7*sc,(1,0.95,0.85),0.9*p); splat(acc,gx*sc,gy*sc,22*sc,(1,0.85,0.6),0.15*p)
        acc+=BK.draw(H,W,t)
        return screen(img,acc)
    return frame,(W,H)
if __name__=='__main__': run(build,'11c')
