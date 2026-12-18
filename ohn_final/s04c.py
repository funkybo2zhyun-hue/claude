from common import *
import cv2
from flow import FieldFlow
from rig import poly_alpha, clean_plate, Rigid
from bokeh import Bokeh, scene_col
def build(sc):
    rng=np.random.default_rng(4)
    P0=load('04c',sc); H,W=P0.shape[:2]
    # lantern: rigid pendulum from its hook (649,512); plate cleaned behind it
    LA=poly_alpha(H,W,[[(633,527),(667,527),(667,565),(633,565)]],sc,1.0,lines=[((649,511),(649,528),2.2)])
    lan=Rigid(P0,LA,(649,511),sc); P=clean_plate(P0,LA,sc)
    # snow-cloud wave: slow flow along the wave toward the star + outward billow
    wave_pts=[(1760,600),(1520,650),(1180,632),(880,592),(660,488),(565,335),(600,175),(760,65),(955,80),(1010,185)]
    WM=poly_mask(H,W,[(560,-5),(1080,-5),(1100,200),(1220,330),(1500,420),(1790,530),(1780,650),(1600,705),(1100,715),(800,705),(700,660),(690,600),(600,470),(520,250),(500,80)],sc,30)
    WM=WM*(1-circle_mask(H,W,(1330,140),110,sc,50))*(1-circle_mask(H,W,(650,545),130,sc,60))
    tail_pts=[(1760,575),(1660,520),(1560,470),(1470,420),(1400,360),(1352,282),(1330,180)]
    TM=np.zeros((H,W),np.float32); cv2.polylines(TM,[np.round(np.array(tail_pts)*sc).astype(np.int32)],False,1.0,max(1,int(70*sc))); TM=cv2.GaussianBlur(TM,(0,0),18*sc)*(1-circle_mask(H,W,(1330,140),70,sc,40))
    WM=WM*(1-np.clip(TM*1.5,0,1))
    FW=FieldFlow(P,sc,wave_pts,WM,delta=46,period=T/4,spread=16,noise=420,seed=4,sigma=170)
    FT=FieldFlow(P,sc,tail_pts,TM,delta=40,period=T/8,spread=0,noise=200,seed=5,sigma=60)
    BK=Bokeh(np.random.default_rng(41),34,W,H,sc,colfn=scene_col(P0,sc))
    n3=pnoise(rng,0,3,2,5); n4=pnoise(rng,0,4,6,13)
    D=poly_mask(H,W,[(130,-5),(60,150),(20,330),(0,420),(0,740),(2640,740),(2640,380),(2560,250),(2480,-5)],sc,10)
    NP=200; sp=fall_pos(rng,NP,(0,-30,2640,760),laps=(1,1),sway=(15,60)); sf=Flecks(rng,NP,size=(1.5,5.0),aspect=(0.55,0.95),spin=(3,10),base=(0.45,0.7),glint=(0.4,0.9))
    soft=Flakes(rng,60,(0,-30,2640,760),laps=(1,1),size=(6,15),sway=(20,60),bright=(0.08,0.22))
    trail=PathStream(rng,220,[(1660,585),(1560,505),(1470,432),(1400,370),(1352,292),(1326,212),(1330,150)],14,laps=(1,3),size=(1.2,3.2),bright=(0.18,0.5),spread_end=0.4,fade_in=0.1,fade_out=0.15)
    wave=PathStream(rng,420,[(1520,650),(1180,632),(880,592),(660,488),(565,335),(600,175),(760,65),(955,80),(1010,185)],34,laps=(1,2),size=(1.6,5.0),bright=(0.10,0.36),spread_end=2.4,fade_in=0.08,fade_out=0.3)
    st=glow(H,W,1330,140,70,sc); st2=glow(H,W,1330,140,200,sc)
    YY,XX=np.mgrid[0:H,0:W].astype(np.float32)
    def gl_at(x,y,r): return np.exp(-(((XX-x*sc)**2+(YY-y*sc)**2)/(r*sc)**2))
    wall=poly_mask(H,W,[(330,330),(600,380),(640,520),(630,690),(470,680),(330,560)],sc,40)   # hut front wall lit by the lantern
    snow=poly_mask(H,W,[(560,600),(980,620),(1000,760),(420,760)],sc,40)
    n1=pnoise(rng,0,6,40,90); n2=pnoise(rng,0,4,8,20)
    def frame(t):
        colA=np.zeros_like(P); al=np.zeros(P.shape[:2],np.float32); gl=np.zeros_like(P)
        x,y,v=sp(t); sf.draw(colA,al,gl,x,y,t,sc,(0.85,0.9,1.0),v)
        base=FT.frame(t,FW.frame(t))
        ang=9.0*math.sin(TAU*8*t/T+0.4)*(0.75+0.25*n3(t))+2.5*n4(t)      # wind-driven sway, ~4 s swings
        lan.draw(base,ang)
        LX,LY=lan.where((650,546),ang)
        img=comp(base,colA,al,gl,D)
        acc=np.zeros_like(P)
        s2=np.zeros_like(P); soft.draw(s2,t,sc,lambda X,Y,z:(0.8,0.86,1.0))
        wave.draw(s2,t,sc,lambda X,Y,z:(0.78,0.86,1.0)); trail.draw(s2,t,sc,lambda X,Y,z:(0.85,0.9,1.0))
        acc+=s2*D[...,None]
        b=0.5+0.5*math.sin(TAU*4*t/T)
        acc+=st[...,None]*np.array([0.9,0.95,1])*0.12*b+st2[...,None]*np.array([0.6,0.72,1])*0.05*b
        u=(t/BAR)%1.0; p=math.exp(-((u-0.5)/0.07)**2)   # one glint per bar
        if p>0.02: splat(acc,1330*sc,140*sc,14*sc,(1,1,1),0.6*p)
        f=0.5+0.35*n1(t)+0.25*n2(t)
        dx=LX-650
        acc+=gl_at(LX,LY,26)[...,None]*np.array([1,0.8,0.5])*0.30*f+gl_at(LX,LY,95)[...,None]*np.array([1,0.62,0.28])*0.16*f
        acc+=(gl_at(LX-60+dx*1.5,LY+40,170)*wall)[...,None]*np.array([1,0.6,0.25])*0.12*f*(1-dx/60)
        acc+=(gl_at(LX+dx*4.0,700,190)*snow)[...,None]*np.array([1,0.58,0.22])*0.14*f
        acc+=BK.draw(H,W,t)
        return screen(img,acc)
    return frame,(W,H)
if __name__=='__main__': run(build,'04c')
