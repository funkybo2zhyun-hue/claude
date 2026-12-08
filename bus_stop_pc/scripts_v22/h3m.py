import cv2,numpy as np,sys,subprocess
from fx import scroll,windows,winfx
import fx3
from fx2 import lights,lightfx,bokeh_setup,bokeh_apply,BEAT,lens_bokeh_setup,lens_bokeh_apply
PF=cv2.imread('H3_v18c.png').astype(np.float32)/255.
PP=PF
OW,OH=1320,480; FPS=30; T=1904/30; N=int(round(T*FPS))
P=cv2.resize(cv2.imread('H3_v18c.png'),(OW,OH),interpolation=cv2.INTER_AREA).astype(np.float32)/255.
# light field: where flakes catch light (lamps, shop, shelter, headlights)
L=cv2.GaussianBlur(P,(0,0),18)
Lum=L.max(2,keepdims=True)
LIGHT=np.clip(L*2.2,0,1)
COOL=np.array([0.78,0.70,0.62],np.float32)   # BGR cool white-blue for unlit flakes
# ---- foreground cutouts (plate coords) -> which snow layers pass behind them
def poly(pts,h=656,w=1808):
    m=np.zeros((h,w),np.uint8); cv2.fillPoly(m,[np.array(pts,np.int32)],1); return m
SHEL=poly([(135,95),(445,86),(682,170),(702,250),(752,500),(752,530),(480,565),(270,612),(135,632)])
POLE=np.zeros((656,1808),np.uint8)
for x0,y0,x1,y1 in [(733,78,812,242),(760,240,784,572),(746,298,800,452),(824,0,874,566),(1220,0,1264,478),(1774,0,1802,452)]: POLE[y0:y1,x0:x1]=1
BUS=poly([(1392,300),(1410,278),(1555,276),(1578,300),(1582,505),(1388,505)])
def occ(m,soft=1.5): return cv2.GaussianBlur(cv2.resize(m.astype(np.float32),(OW,OH),interpolation=cv2.INTER_AREA),(0,0),soft)
O_SH,O_PO,O_BU=occ(SHEL),occ(POLE),occ(BUS)
# per layer visibility: far tiny flakes hidden behind shelter, poles and bus; small flakes behind shelter (faint through glass) and poles; near flakes in front of all
VIS=[ (1-O_SH)*(1-O_PO)*(1-O_BU), (1-0.75*O_SH)*(1-O_PO), np.ones((OH,OW),np.float32), np.ones((OH,OW),np.float32)]
rng=np.random.default_rng(3)
M=40
LAY=[  # count, size px, speed range px/s (multiple of loop), sway amp, opacity, blur
 dict(n=2200,r=1.0,v=(22,34),A=(2,6),op=0.75,sig=0.6),
 dict(n=900, r=1.9,v=(40,60),A=(4,10),op=0.9,sig=0.9),
 dict(n=240, r=3.4,v=(70,100),A=(8,18),op=0.85,sig=1.5),
 dict(n=40,  r=7.5,v=(120,160),A=(14,30),op=0.5,sig=4.0)]
for l in LAY:
    n=l['n']; HH=OH+2*M
    k=np.round(rng.uniform(*l['v'],n)*T/HH).clip(1); l['vel']=k*HH/T
    l['y0']=rng.uniform(0,HH,n); l['x0']=rng.uniform(-20,OW+20,n)
    l['A']=rng.uniform(*l['A'],n); l['j']=rng.integers(3,9,n); l['ph']=rng.uniform(0,2*np.pi,n)
    l['j2']=rng.integers(11,23,n); l['ph2']=rng.uniform(0,2*np.pi,n)
    l['b']=rng.uniform(0.6,1.0,n); l['HH']=HH
def blink(o,rect,cyc,t,duty,strength=1.0):
    x0,y0,x1,y1=rect; ph=(cyc*t/T)%1.0
    a=float(np.clip(min(ph-duty[0],duty[1]-ph)/0.03,0,1)) if duty[0]<ph<duty[1] else 0.0
    if a==0: return o
    sub=PF[y0:y1,x0:x1]; lit=np.clip((sub.max(2)-0.25)/0.2,0,1)[...,None]*strength
    o[y0:y1,x0:x1]=o[y0:y1,x0:x1]*(1-0.85*a*lit)+sub*0.15*0.85*a*lit
    return o
# board cells (real board B) and their mirror reflection in the shelter glass (A), reflection follows its cell, weaker
BCELLS=[((505,204,541,244),11,(0.70,0.90),1.0),((552,204,610,244),17,(0.55,0.80),1.0),((620,204,655,244),7,(0.75,0.95),1.0),
        ((273,204,312,246),7,(0.75,0.95),0.8),((321,204,362,246),17,(0.55,0.80),0.8)]
wr=np.zeros(PF.shape[:2],np.uint8); wr[50:120,890:960]=1; wr[150:260,1400:1500]=1; wr[200:260,1510:1600]=1
breg=np.zeros(PF.shape[:2],np.uint8); breg[0:330,860:1400]=1; breg[0:420,1560:1808]=1; breg[0:120,860:960]=1
breg[0:60,1340:1400]=0                                   # street lamp stays on
LT=lights(PF,breg,thr=0.42,amin=10,amax=1500,seed=33)

PANES=[[(275,200),(455,205),(455,500),(275,505)],[(495,250),(600,250),(600,495),(495,495)]]
CAR=[]
for car,(every,ph,col,op) in enumerate([(16,0.40,(0.85,0.92,1.0),0.40),(32,0.85,(0.75,0.88,1.0),0.32)]):
    for i,pn in enumerate(PANES[::-1]):    # headlights of a car coming down the street slide right -> left over the glass
        CAR.append(dict(kind='sweep',poly=pn,x=(pn[1][0]+40,pn[0][0]-40),y0=200,w=10,halo=0.45,skew=-0.18,op=op,every=every,dur=1.4,ph=ph-i*0.9/(every*BEAT),col=col))
LCFG=[dict(kind='lamp',c=(1368,16,18),thr=0.8,cone=0,glow=0.40,pers=[16,32]),
      dict(kind='lamp',c=(1438,88,6),thr=0.6,cone=0,glow=0.35,pers=[32]),
      dict(kind='lamp',c=(1790,103,7),thr=0.6,cone=0,glow=0.35,pers=[16]),
      dict(kind='box',rect=(182,193,265,552),stutters=2,dep=(0.06,0.1),feather=1.5),           # ad lightbox
      dict(kind='box',rect=(748,316,792,442),thr=0.30,stutters=1,dep=(0.06,0.1)),             # route-info panel
      dict(kind='pool',poly=[(140,560),(300,555),(320,630),(120,640)],feather=10,link=3,gain=0.9),  # lightbox spill on pavement
      dict(kind='window',rect=(310,488,592,535),thr=0.3,orange=True,feather=1.2,dep=(0.10,0.14),pers=[32]),  # heated bench
      dict(kind='window',rect=(985,295,1090,350),thr=0.45,feather=1.2,dep=(0.10,0.16),pers=[16]),   # shop main sign
      dict(kind='window',rect=(868,305,985,350),thr=0.45,feather=1.2,dep=(0.08,0.12),pers=[32]),    # left awning light strip
      dict(kind='window',rect=(1090,315,1146,355),thr=0.45,feather=1.2,dep=(0.08,0.12),pers=[16,32]),
      dict(kind='cells',rect=(868,352,1145,482),thr=0.42,amin=40,dep=(0.05,0.12),pers=[16,32]),   # shop interior: each pane / poster its own
      dict(kind='box',rect=(1198,238,1230,302),thr=0.45,stutters=1,dep=(0.06,0.1)),                # vertical signs (neon tube stutter)
      dict(kind='box',rect=(1153,262,1182,307),thr=0.35,stutters=2,dep=(0.08,0.12)),
      dict(kind='box',rect=(1203,323,1227,362),thr=0.35,stutters=1,dep=(0.08,0.12)),
      dict(kind='shimmer',poly=[(870,482),(1390,482),(1390,525),(870,525)],thr=0.30,amp=0.12,k=5,sc=0.6,sx=34,sy=1.2),   # shop light on wet pavement
      dict(kind='shimmer',poly=[(1380,524),(1600,524),(1700,656),(1300,656)],thr=0.28,amp=0.14,k=7,sc=0.45,sx=26,sy=1.2), # bus headlight reflection on wet road
      dict(kind='shimmer',poly=[(1600,470),(1808,470),(1808,656),(1700,656)],thr=0.30,amp=0.10,k=4,sc=0.5,sx=30,sy=1.2),
      ]          # 재현 12/8: shelter glass sweep removed
FX3=fx3.setup(PF,LCFG,seed=7)
BOK=lens_bokeh_setup(OH,OW,n=26,seed=23,cols=[np.array(c,np.float32)/255. for c in [(80,160,255),(140,200,255),(220,230,250),(190,170,110),(90,180,240)]])
LAY=[]   # 재현 12/8: no falling snow
import grade
for _b in BOK: _b['op']*=0.4     # bokeh calmer over the darker base
for _b in BOK: _b['lives']=[(x0,y0,vx*1.5,vy*1.5) for x0,y0,vx,vy in _b['lives']]   # 재현 12/8 19:40: bokeh drift 1.5x
PFG,KEEP=grade.kill(PF)
def frame(t):
    acc=np.zeros((OH,OW,3),np.float32); alpha=np.zeros((OH,OW),np.float32)
    for li,l in enumerate(LAY):
        lay=np.zeros((OH,OW),np.float32)
        y=(l['y0']+l['vel']*t)%l['HH']-M
        w=2*np.pi*t/T
        x=l['x0']+l['A']*np.sin(l['j']*w+l['ph'])+0.25*l['A']*np.sin(l['j2']*w+l['ph2'])
        # motion streak: 4 samples over half a frame
        st=l['vel']/(2*FPS)
        for s in np.linspace(0,1,4):
            ys=y-st*s; xi=np.floor(x).astype(int); yi=np.floor(ys).astype(int); fx=x-xi; fy=ys-yi
            for dx,dy,wt in [(0,0,(1-fx)*(1-fy)),(1,0,fx*(1-fy)),(0,1,(1-fx)*fy),(1,1,fx*fy)]:
                xx=xi+dx; yy=yi+dy; m=(xx>=0)&(xx<OW)&(yy>=0)&(yy<OH)
                np.add.at(lay,(yy[m],xx[m]),wt[m]*l['b'][m]/4)
        e=(l['r']**2)*3.2
        lay=cv2.GaussianBlur(lay*e,(0,0),max(l['sig'],l['r']*0.6))
        a=np.clip(lay,0,1)*l['op']*VIS[li]
        alpha=1-(1-alpha)*(1-a)
    col=np.clip(COOL*0.75+LIGHT*1.2,0,1)
    base=PFG.copy()
    base=lightfx(base,LT,t)
    v=0.15*(0.5-0.5*np.cos(2*np.pi*(t/BEAT)/8)); base[210:240,505:660]*=1-v; base[208:235,268:345]*=1-0.8*v   # plain board + its glass reflection breathe together
    base=fx3.apply(base,FX3,t)
    base=cv2.resize(base,(OW,OH),interpolation=cv2.INTER_AREA)
    out=base*(1-alpha[...,None])+col*alpha[...,None]
    return lens_bokeh_apply(out,BOK,t,int(round((t)*30)))
if __name__=='__main__':
    if sys.argv[1]=='still':
        cv2.imwrite('h3i_3.png',np.clip(frame(3.0)*255,0,255).astype(np.uint8))
        Pm=(cv2.resize(PF,(OW,OH))*255/3).astype(np.float32)
        Pm[...,2]+=O_SH*150; Pm[...,1]+=O_PO*150; Pm[...,0]+=O_BU*200
        for x0,y0,x1,y1,mk,*_ in LT['E']: cv2.rectangle(Pm,(int(x0*OW/1808),int(y0*OH/656)),(int(x1*OW/1808),int(y1*OH/656)),(255,255,255),1)
        cv2.imwrite('h3h_map.png',np.clip(Pm,0,255).astype(np.uint8)); print('lights',len(LT['E']))
    else:
        p=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24','-s',f'{OW}x{OH}','-r',str(FPS),'-i','-','-c:v','ffv1','-pix_fmt','bgr0',sys.argv[2]],stdin=subprocess.PIPE)
        for i in range(N):
            p.stdin.write(np.clip(frame(i/FPS)*255+0.5,0,255).astype(np.uint8).tobytes())
            if i%300==0: print(i,flush=True)
        p.stdin.close(); p.wait()
