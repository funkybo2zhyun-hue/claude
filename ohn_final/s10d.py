from common import *
import cv2
from bg10 import wall_mask, load_bg
from bokeh import Bokeh, scene_col
def build(sc):
    rng=np.random.default_rng(10)
    P=load('10d',sc); H,W=P.shape[:2]
    WM=wall_mask(H,W,sc); BG=load_bg('bgB.png',H,W,sc)
    # window panes of the new background: where snow outside is seen (bluish glass between the lattice)
    pane=((BG[...,2]-BG[...,0]>0.06)&(BG.mean(2)>0.07)).astype(np.float32); pane=cv2.GaussianBlur(pane,(0,0),2*sc)*WM
    warmb=((BG[...,0]>0.30)&(BG[...,0]-BG[...,2]>0.10)).astype(np.uint8)
    nb,lab=cv2.connectedComponents(warmb)
    BLB=[]
    for i in range(1,nb):
        m=(lab==i).astype(np.float32)
        if m.sum()<4: continue
        BLB.append(cv2.GaussianBlur(BG*m[...,None],(0,0),10*sc)*2.0+BG*m[...,None])
    BNZ=[pnoise(rng,0,3,4,12) for _ in BLB]
    P=(P*(1-WM[...,None])+BG*WM[...,None]).astype(np.float32)
    out_s=[Flakes(rng,260,(250,-30,2400,700),laps=(1,1),size=(1.6,4.0),sway=(10,35),bright=(0.18,0.45)),
           Flakes(rng,60,(250,-30,2400,700),laps=(1,2),size=(5,11),sway=(25,60),bright=(0.06,0.14))]
    BK=Bokeh(np.random.default_rng(101),34,W,H,sc,colfn=scene_col(P,sc))
    GL=circle_mask(H,W,(679,449),316,sc,10); GM=circle_mask(H,W,(1330,553),148,sc,8); GR=circle_mask(H,W,(2005,483),279,sc,10)
    G=np.maximum(np.maximum(GL,GM),GR)
    # left globe (dawn village): slow sinking flecks, warm-white
    lp=fall_pos(rng,110,(390,150,970,720),laps=(1,1),sway=(10,40)); lf=Flecks(rng,110,size=(1.6,4.8),aspect=(0.45,0.9),spin=(4,14),base=(0.45,0.7),glint=(0.5,0.9))
    # right globe (chapel): sinking flecks, a bit denser, glinting gold from the chapel light
    rp=fall_pos(rng,130,(1740,210,2270,720),laps=(1,1),sway=(10,40)); rf=Flecks(rng,130,size=(1.6,5.0),aspect=(0.45,0.9),spin=(4,14),base=(0.45,0.7),glint=(0.6,1.0))
    # middle globe: gold flecks orbiting the star
    mp=orbit_pos(rng,60,(1330,560),(50,130),(0.7,1.0),laps=1,wob=0.12); mf=Flecks(rng,60,size=(1.3,3.5),aspect=(0.3,0.8),spin=(8,24),base=(0.35,0.6),glint=(0.9,1.4))
    fl1=flame_mask(P,1057,688,22,sc,0.8); fl2=flame_mask(P,1607,688,22,sc,0.8)
    g1=glow(H,W,1057,700,70,sc); g2=glow(H,W,1607,700,70,sc)
    pool=lambda cx: np.exp(-(((np.mgrid[0:H,0:W][1]-cx*sc)/(160*sc))**2+((np.mgrid[0:H,0:W][0]-722*sc)/(18*sc))**2)).astype(np.float32)
    p1,p2=pool(1057),pool(1607)
    ch=flame_mask(P,2010,560,140,sc,0.62)    # chapel windows
    hz=np.exp(-(((np.mgrid[0:H,0:W][0]-405*sc)/(9*sc))**2)).astype(np.float32)*GL   # dawn horizon line in left globe
    st=glow(H,W,1330,555,45,sc)
    nA=pnoise(rng,0,6,45,95); nB=pnoise(rng,0,6,45,95); nC=pnoise(rng,0,4,8,22); nD=pnoise(rng,0,4,8,22); nE=pnoise(rng,0,5,15,40)
    def frame(t):
        colA=np.zeros_like(P); al=np.zeros(P.shape[:2],np.float32); gl=np.zeros_like(P)
        x,y,v=lp(t); lf.draw(colA,al,gl,x,y,t,sc,(0.92,0.9,0.88),v)
        x,y,v=rp(t); rf.draw(colA,al,gl,x,y,t,sc,(0.95,0.9,0.8),v)
        x,y,a=mp(t); mf.draw(colA,al,gl,x,y,t,sc,(1.0,0.82,0.5))
        img=comp(P,colA,al,gl,G)
        acc=np.zeros_like(P)
        o=np.zeros_like(P)
        for fl in out_s: fl.draw(o,t,sc,lambda X,Y,z:(0.72,0.82,1.0))
        acc+=o*pane[...,None]
        for b,n in zip(BLB,BNZ): acc+=b*0.35*(0.5+0.5*n(t))*WM[...,None]
        f1=0.5+0.35*nA(t)+0.25*nC(t); f2=0.5+0.35*nB(t)+0.25*nD(t)
        for fm,gg,pp,f in ((fl1,g1,p1,f1),(fl2,g2,p2,f2)):
            acc+=fm[...,None]*np.array([1,0.8,0.5])*0.30*f+gg[...,None]*np.array([1,0.62,0.28])*0.12*f+pp[...,None]*np.array([1,0.6,0.25])*0.10*f
        acc+=ch[...,None]*np.array([1,0.7,0.35])*0.12*(0.6+0.4*nE(t))
        acc+=hz[...,None]*np.array([1,0.75,0.4])*0.10*(0.5+0.5*math.sin(TAU*2*t/T))
        acc+=st[...,None]*np.array([1,0.93,0.8])*0.16*(0.5+0.5*math.sin(TAU*4*t/T))
        for k,(gx,gy) in enumerate([(1330,520),(1360,560),(1300,560),(1330,600)]):
            u=((t/BAR)-k*0.25)%1.0; p=math.exp(-((u-0.5)/0.08)**2)
            if p>0.02: splat(acc,gx*sc,gy*sc,6*sc,(1,0.95,0.85),0.9*p)
        acc+=BK.draw(H,W,t)
        return screen(img,acc)
    return frame,(W,H)
if __name__=='__main__': run(build,'10d')
