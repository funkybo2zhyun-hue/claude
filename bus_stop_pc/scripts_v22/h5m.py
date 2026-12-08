import cv2,numpy as np,sys,subprocess
from fx import bulbs,twinkle,scroll
import fx3
from fx2 import lights,lightfx,bokeh_setup,bokeh_apply,BEAT,lens_bokeh_setup,lens_bokeh_apply
OW,OH=1320,480; FPS=30; T=1904/30; N=int(round(T*FPS))
P=cv2.imread('H5_v18.png').astype(np.float32)/255.; H,W=P.shape[:2]
yy,xx=np.mgrid[0:H,0:W].astype(np.float32)
rng=np.random.default_rng(9)
lum=P.mean(2)
# ---------- 1. open water cutout (between bank line and fence rail), foreground objects cut out
Y0,Y1=397,446
WM=((yy>=Y0)&(yy<=Y1)).astype(np.uint8)
OCC=np.zeros((H,W),np.uint8)
for a,b in [(232,430),(724,756),(940,995),(1446,1484),(1526,1552),(1655,W)]: OCC[:,a:b]=1   # shelter posts, ad box, stop pole, lamp posts, cafe
OCC[396:420,425:760]=1      # shelter glass frame bar
OCC[:,552:576]=1            # door mullion
OCC[416:,190:240]=1         # grass left
OCC[420:,1570:1660]=1       # grass right
WM[OCC>0]=0
GLASS=((xx>=430)&(xx<724)).astype(np.float32)   # water seen through the shelter glass: weaker
depth=np.clip((yy-Y0)/(Y1-Y0),0,1)               # 0 far bank .. 1 near fence
# source with occluders filled by water so ripples never drag posts/grass into the water
band=np.zeros((H,W),np.uint8); band[Y0-4:Y1+5]=1
fill=((OCC>0)&(band>0)).astype(np.uint8)
P8=(P*255).astype(np.uint8); PW=cv2.inpaint(P8,fill,5,cv2.INPAINT_TELEA).astype(np.float32)/255.
# ---------- 2. each reflection column cut out separately
hp=lum-cv2.blur(lum,(41,1))
br=((hp>0.05)&(WM>0)).astype(np.uint8)
br=cv2.morphologyEx(br,cv2.MORPH_CLOSE,np.ones((9,1),np.uint8))
n,lab,st,cen=cv2.connectedComponentsWithStats(br,8)
cols=[k for k in range(1,n) if st[k,3]>=6]
COL=np.zeros((H,W),np.int32)
for i,k in enumerate(cols,1): COL[lab==k]=i
COLD=cv2.dilate(COL.astype(np.float32),np.ones((1,7),np.uint8)).astype(np.int32); COLD[WM==0]=0
nc=len(cols)+1
c_ky=rng.uniform(0.18,0.35,nc); c_ky3=rng.uniform(0.6,1.1,nc); c_w3=2*np.pi*rng.integers(70,130,nc)/T; c_ph3=rng.uniform(0,2*np.pi,nc); c_w=2*np.pi*rng.integers(55,110,nc)/T; c_ph=rng.uniform(0,2*np.pi,nc)
c_A=rng.uniform(0.6,1.1,nc); c_ky2=rng.uniform(0.7,1.3,nc); c_w2=2*np.pi*rng.integers(30,70,nc)/T; c_ph2=rng.uniform(0,2*np.pi,nc); c_B=rng.uniform(0.35,0.55,nc)
c_A[0]=0; c_B[0]=0
# dark water between the columns: gentle swell, three waves, own values per depth
WAV=[(rng.uniform(0.3,0.7),2*np.pi*rng.integers(25,55)/T*rng.choice([-1,1]),rng.uniform(0,2*np.pi),rng.uniform(0.5,1.0)) for _ in range(3)]
# ---------- 3. skyline lights (distant: faint atmospheric shimmer), bridge lamps stay steady
reg=np.zeros((H,W),np.uint8); reg[270:392,0:1655]=1; reg[350:396,1095:1660]=0
reg[OCC>0]=0; reg[:,232:430]=0
SKY=bulbs(P,reg,seed=5,cr=(40,80),dr=(0.12,0.3),halo_k=3)
lreg=reg.copy(); lreg[350:396,:]=0
LT=lights(P,lreg,thr=0.45,amin=2,amax=400,seed=35)          # each skyline window / tower light, BPM modes
creg=np.zeros((H,W),np.uint8); creg[340:470,1660:1808]=1     # riverside cafe windows
LC=lights(P,creg,thr=0.5,amin=20,amax=3000,seed=36,mix=(0.8,0.0,0.2))
BOK=lens_bokeh_setup(OH,OW,n=28,seed=25,cols=[np.array(c,np.float32)/255. for c in [(80,160,255),(140,200,255),(220,230,250),(200,160,80),(230,190,110)]])

PANES=[[(432,272),(560,272),(560,523),(432,523)],[(570,272),(735,272),(735,523),(570,523)]]
CAR=[]
for car,(every,ph,col,op,dirn) in enumerate([(16,0.20,(0.80,0.90,1.0),0.38,1),(32,0.70,(0.55,0.70,1.0),0.30,-1)]):
    for i,pn in enumerate(PANES if dirn>0 else PANES[::-1]):
        x0,x1=pn[0][0]-40,pn[1][0]+40
        if dirn<0: x0,x1=x1,x0
        CAR.append(dict(kind='sweep',poly=pn,x=(x0,x1),y0=272,w=9,halo=0.45,skew=0.22*dirn,op=op,every=every,dur=1.3,ph=ph-i*1.1/(every*BEAT),col=col))
ROAD=[(0,600),(1808,600),(1808,656),(0,656)]
CAR+=[dict(kind='sweep',poly=ROAD,x=(-300,2100),y0=600,w=170,skew=0,op=0.20,every=16,dur=7.5,ph=0.20+1.0/(16*BEAT),col=(0.7,0.85,1.0)),    # the same car's headlights along the road/curb
      dict(kind='sweep',poly=ROAD,x=(2100,-300),y0=600,w=140,skew=0,op=0.15,every=32,dur=8.0,ph=0.70+1.0/(32*BEAT),col=(0.5,0.65,1.0))]
LCFG=[dict(kind='lamp',c=(1640,72,18),thr=0.75,cone=520,cone_op=0.08,glow=0.40,pers=[16,32]),     # street lamp: bloom + light column + breathing
      dict(kind='lamp',c=(442,242,6),thr=0.55,cone=0,glow=0.5,pers=[32]),                        # shelter roof downlights
      dict(kind='lamp',c=(575,242,6),thr=0.55,cone=0,glow=0.5,pers=[16]),
      dict(kind='lamp',c=(660,242,6),thr=0.55,cone=0,glow=0.5,pers=[32]),
      dict(kind='box',rect=(268,300,392,504),stutters=2,dep=(0.06,0.1),feather=1.5),             # ad lightbox
      dict(kind='pool',poly=[(255,556),(410,556),(420,600),(245,600)],feather=10,link=4,gain=0.9),   # its spill on the pavement
      dict(kind='pool',poly=[(420,556),(745,556),(755,600),(415,600)],feather=12,link=2,gain=1.4),   # roof light on the pavement
      dict(kind='pool',poly=[(1440,555),(1808,555),(1808,612),(1430,612)],feather=18,link=0,gain=1.2), # lamp pool
      dict(kind='box',rect=(798,242,955,275),stutters=0,dep=(0.10,0.14)),                         # LED board breathing
      ]+CAR
FX3=fx3.setup(P,LCFG,seed=8)
# tower top aviation light
AV=[(1258,214)]
# ---------- 4. LED board: 2 rows x 3 cells, each cell own behaviour
R1,R2=(246,258),(258,271)
CELLS_OLD=[('scroll',(815,R1[0],852,R1[1]),3),('scroll',(815,R2[0],852,R2[1]),2),
       ('blink',(856,R1[0],889,R1[1]),11),('blink',(856,R2[0],889,R2[1]),7),
       ('static',None,0),('scroll',(892,R2[0],931,R2[1]),4)]
CELLS=[]
def blink(o,rect,cyc,t):
    x0,y0,x1,y1=rect; ph=(cyc*t/T)%1.0
    a=float(np.clip(min(ph-0.72,0.95-ph)/0.03,0,1)) if 0.72<ph<0.95 else 0.0
    if a==0: return o
    sub=P[y0:y1,x0:x1]; lit=np.clip((sub.max(2)-0.25)/0.2,0,1)[...,None]
    o[y0:y1,x0:x1]=o[y0:y1,x0:x1]*(1-0.85*a*lit)+sub*0.15*0.85*a*lit
    return o
# ---------- 5. bridge traffic lights (tiny headlights on the far deck)
DECK=356.; XA,XB=1100.,1650.
cars=[(d,rng.uniform(0,1),int(rng.integers(1,3)),(0.75,0.85,1.0) if d>0 else (0.35,0.45,1.0)) for d in (1,-1) for i in range(5)]
import grade
for _b in BOK: _b['op']*=0.4     # bokeh calmer over the darker base
for _b in BOK: _b['lives']=[(x0,y0,vx*1.5,vy*1.5) for x0,y0,vx,vy in _b['lives']]   # 재현 12/8 19:40: bokeh drift 1.5x
PG,KEEP=grade.kill(P); PWG,_=grade.kill(PW,keep=KEEP)
def frame(t):
    w=2*np.pi*t/T
    # water
    ci=COLD
    dx_col=c_A[ci]*(0.4+1.3*depth)*(np.sin(c_ky[ci]*yy-c_w[ci]*t+c_ph[ci])+0.45*np.sin(c_ky3[ci]*yy-c_w3[ci]*t+c_ph3[ci]))
    g_col=1+c_B[ci]*np.sin(c_ky2[ci]*yy-c_w2[ci]*t+c_ph2[ci])
    s=sum(a*np.sin(k*yy+0.015*xx+om*t+ph) for k,om,ph,a in WAV)/1.6
    dx=np.where(ci>0,dx_col,s*(0.3+1.0*depth))*(1-0.5*GLASS)
    g=np.where(ci>0,g_col,1.0); g=1+(g-1)*(1-0.4*GLASS)
    src=lightfx(lightfx(twinkle(PG.copy(),SKY,t),LT,t),LC,t)
    wat=cv2.remap(PWG,xx+dx.astype(np.float32),yy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)*g[...,None]
    m=WM[...,None].astype(np.float32)
    o=src*(1-m)+wat*m
    o=fx3.apply(o,FX3,t)
    # aviation light
    for x,y in AV:
        ph=(9*t/T)%1.0; a=np.clip(np.sin(np.pi*ph/0.4),0,1) if ph<0.4 else 0.0
        o[y-2:y+3,x-2:x+3]=o[y-2:y+3,x-2:x+3]*(0.55+0.45*a)
    # board
    for kind,r,c in CELLS:
        pass
    # bridge headlights
    lay=np.zeros((H,W,3),np.float32)
    for d,u0,k,col in cars:
        u=(u0+d*k*t/T)%1.0; x=XA+u*(XB-XA); y=DECK-(0.5 if d>0 else 1.5)
        for s_ in np.linspace(0,1,4):
            xs=x-d*(XB-XA)*k/T/FPS*0.5*s_; xi=int(xs); fx=xs-xi
            if 0<=xi<W-1: lay[int(y),xi]+=np.array(col)*(1-fx)*0.5; lay[int(y),xi+1]+=np.array(col)*fx*0.5
    lay=cv2.GaussianBlur(lay,(0,0),1.1)*7
    o=1-(1-np.clip(o,0,1))*(1-np.clip(lay,0,1))
    return o
def out(o,t=None): return cv2.resize(np.clip(o,0,1),(OW,OH),interpolation=cv2.INTER_AREA)
if __name__=='__main__':
    print('reflection columns',len(cols),'sky lights',SKY['n'],'building lights',len(LT['E']),'cafe',len(LC['E']))
    if sys.argv[1]=='still':
        v=(P*255).astype(np.uint8)//3; ov=v.copy()
        ov[(WM>0)&(COLD==0)]=(140,60,0)
        cc=rng.integers(80,255,(nc,3)); ov[COLD>0]=cc[COLD[COLD>0]]
        ov[SKY['idx']>0]=(255,255,255)
        for kind,r,c in CELLS:
            if r: cv2.rectangle(ov,r[:2],r[2:],(0,165,255) if kind=='scroll' else (255,0,255),1)
        cv2.imwrite('h5h_map.png',ov)
        for t in [0,0.5]: cv2.imwrite(f'h5h_{t}.png',(lens_bokeh_apply(out(frame(t)),BOK,t,int(round((t)*30)))*255).astype(np.uint8))
    else:
        p=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24','-s',f'{OW}x{OH}','-r',str(FPS),'-i','-','-c:v','ffv1','-pix_fmt','bgr0',sys.argv[2]],stdin=subprocess.PIPE)
        for i in range(N): p.stdin.write((lens_bokeh_apply(out(frame(i/FPS)),BOK,i/FPS,int(round((i/FPS)*30)))*255+0.5).astype(np.uint8).tobytes())
        p.stdin.close(); p.wait()
