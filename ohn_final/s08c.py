from common import *
import cv2
from treesway import Tree, Forest
from bokeh import Bokeh, scene_col
def build(sc):
    rng=np.random.default_rng(8)
    P=load('08c',sc); H,W=P.shape[:2]
    # --- moon up: fill old disk row-wise from the sky beside it (keeps horizontal cloud bands), paste moon higher
    MC=(1339,506); MR=57; NEWY=320
    yy,xx=np.mgrid[0:H,0:W].astype(np.float32)
    dmoon=np.hypot(xx-MC[0]*sc,yy-MC[1]*sc)
    malpha=np.clip((MR*sc-dmoon)/(1.6*sc),0,1).astype(np.float32)
    # moon's lower part is hidden behind the ridge: complete the disk by mirroring its upper rows
    Pm=P.copy(); cyp=int(round(MC[1]*sc))
    for y in range(int(526*sc),int((MC[1]+MR+3)*sc)+1):
        ys=2*cyp-y; w=min(1.0,max(0.0,(y/sc-526)/16))
        if 0<=ys<H: Pm[y]=P[y]*(1-w)+P[ys]*w
    Lm=Pm.mean(2); malpha=malpha*np.clip((Lm-0.36)/0.10,0,1)
    clean=P.copy(); y0,y1=int((MC[1]-MR-50)*sc),int((MC[1]+MR+8)*sc); xl,xr=int((MC[0]-MR-50)*sc),int((MC[0]+MR+50)*sc)
    Ps=cv2.GaussianBlur(P,(0,0),2*sc)
    for y in range(y0,min(y1,H)):
        L=Ps[y,max(0,xl-6):xl].mean(0); R=Ps[y,xr:xr+6].mean(0); n=xr-xl
        w=np.linspace(0,1,n)[:,None]; clean[y,xl:xr]=L*(1-w)+R*w
    rng2=np.random.default_rng(81); clean[y0:y1,xl:xr]+=rng2.normal(0,0.006,clean[y0:y1,xl:xr].shape).astype(np.float32)
    fillm=np.clip((MR*sc+46*sc-dmoon)/(34*sc),0,1)[...,None]*np.clip((570*sc-yy)/(2*sc),0,1)[...,None]
    base0=P*(1-fillm)+clean*fillm
    # moon sprite moved up (shift rows), sits behind the dome snow
    dy=int(round((MC[1]-NEWY)*sc)); M2=np.roll(Pm,-dy,axis=0); A2=np.roll(malpha,-dy,axis=0)[...,None]
    base0=base0*(1-A2)+M2*A2
    P=base0.astype(np.float32)
    # --- trees: each its own bend + branch-tier flutter
    rt=np.random.default_rng(88)
    TR=[Tree(rt,[(-40,-20),(190,-30),(330,150),(440,420),(480,760),(-40,800)],215,-10,760,230,16,4.5,sc,8),
        Tree(rt,[(505,245),(560,330),(650,560),(700,800),(320,800),(380,520),(470,340)],510,250,780,170,13,4.0,sc,7),
        Tree(rt,[(705,400),(770,410),(810,780),(650,780)],735,410,770,60,8,2.5,sc,5),
        Tree(rt,[(2290,360),(2420,380),(2440,720),(2270,720)],2350,370,700,70,8,2.5,sc,5),
        Tree(rt,[(2420,330),(2540,330),(2560,720),(2400,720)],2480,340,700,70,9,2.8,sc,5),
        Tree(rt,[(2530,300),(2660,300),(2660,720),(2520,720)],2590,320,700,70,10,2.8,sc,5),
        Tree(rt,[(1480,750),(1570,750),(1590,860),(1460,860)],1525,760,850,40,2,1.2,sc,3)]
    FO=Forest(P,sc,TR,feather=14)
    # --- lights: real bloom from each light's own pixels, own flicker
    Pw=P
    warm=((Pw[...,0]>0.5)&(Pw[...,0]-Pw[...,2]>0.15)).astype(np.float32)*(dmoon>(MR+20)*sc)*(np.hypot(xx-MC[0]*sc,yy-NEWY*sc)>(MR+20)*sc)
    groups=[(2330,560,2400,690),(2400,560,2620,690),(1795,730,1840,770),(1840,755,1980,835),(1425,830,1475,880),(1485,780,1570,860),(1270,825,1650,885)]
    BL=[]
    for x0,y0_,x1,y1_ in groups:
        m=np.zeros_like(warm); m[int(y0_*sc):int(y1_*sc),int(x0*sc):int(x1*sc)]=warm[int(y0_*sc):int(y1_*sc),int(x0*sc):int(x1*sc)]
        c=(Pw*m[...,None])
        b=cv2.GaussianBlur(c,(0,0),5*sc)*0.9+cv2.GaussianBlur(c,(0,0),18*sc)*1.4+cv2.GaussianBlur(c,(0,0),55*sc)*2.2
        BL.append(b.astype(np.float32))
    BN=[(pnoise(rng,0,5,40,90),pnoise(rng,0,4,6,16)) for _ in groups]
    pools=[(2470,705,200,40),(1890,850,150,30),(1460,890,170,28)]
    PL=[np.exp(-(((xx-x*sc)/(rx*sc))**2+((yy-y*sc)/(ry*sc))**2)).astype(np.float32) for x,y,rx,ry in pools]
    lit=[Flakes(rng,26,(x-150,y-200,x+150,y+40),laps=(1,1),size=(1.4,3.5),sway=(8,25),bright=(0.25,0.6)) for x,y,_,_ in pools]
    BK=Bokeh(np.random.default_rng(81),36,W,H,sc,colfn=scene_col(P,sc))
    D=poly_mask(H,W,[(734,-5),(564,118),(470,270),(560,330),(625,450),(660,600),(720,760),(1100,800),(1700,790),(2300,760),(2300,734),(2254,590),(2176,393),(2045,197),(1887,-5)],sc,8)
    # snow inside the dome: water-slow crystals, three depths
    NP=260; sp=fall_pos(rng,NP,(430,-30,2320,940),laps=(1,1),sway=(12,55)); sf=Flecks(rng,NP,size=(1.5,5.5),aspect=(0.55,0.95),spin=(3,10),base=(0.5,0.75),glint=(0.4,0.9))
    soft=Flakes(rng,70,(430,-30,2320,940),laps=(1,1),size=(5,14),sway=(20,60),bright=(0.10,0.28))   # near, out-of-focus
    out=Flakes(rng,60,(0,-20,2640,980),laps=(2,2),size=(1.5,5),sway=(15,40),bright=(0.10,0.30))       # faint snow outside the glass
    moon=glow(H,W,1339,318,120,sc); moon2=glow(H,W,1339,318,280,sc)
    def frame(t):
        colA=np.zeros_like(P); al=np.zeros(P.shape[:2],np.float32); gl=np.zeros_like(P)
        x,y,v=sp(t); sf.draw(colA,al,gl,x,y,t,sc,(0.86,0.9,1.0),v)
        base=FO.frame(t,P)
        img=comp(base,colA,al,gl,D)
        acc=np.zeros_like(P); s2=np.zeros_like(P)
        soft.draw(s2,t,sc,lambda X,Y,z:(0.8,0.86,1.0)); acc+=s2*D[...,None]
        o=np.zeros_like(P); out.draw(o,t,sc,lambda X,Y,z:(0.75,0.82,0.95)); acc+=o*(1-D[...,None])
        m=0.5+0.5*math.sin(TAU*2*t/T)
        acc+=moon[...,None]*np.array([1,0.97,0.88])*0.06*m+moon2[...,None]*np.array([0.7,0.8,1])*0.035*m
        fs=[]
        for b,(a1,a2) in zip(BL,BN):
            f=0.62+0.25*a1(t)+0.18*a2(t); fs.append(f); acc+=b*np.array([1,0.85,0.65],np.float32)*0.8*f
        for k,(pl,lf) in enumerate(zip(PL,lit)):
            f=fs[[1,3,6][k]]; acc+=pl[...,None]*np.array([1,0.6,0.25],np.float32)*0.10*f
            q=np.zeros_like(P); lf.draw(q,t,sc,lambda X,Y,z:(1.0,0.78,0.5)); acc+=q*f
        acc+=BK.draw(H,W,t)
        return screen(img,acc)
    return frame,(W,H)
if __name__=='__main__': run(build,'08c')
