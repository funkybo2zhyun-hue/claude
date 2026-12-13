import sys; sys.path.insert(0,'scripts'); from geo1 import *
import json,torch, torch.nn.functional as F, pickle, subprocess, os, math
from cloud1 import decks
dev='cuda'; N=3808; FPS=60; TAU=2*math.pi
D=pickle.load(open('tmp/layers.pkl','rb')); I=D['I'][...,::-1].copy(); base=D['base'][...,::-1].copy(); L=D['L']; QW=D['Q']
lin=lambda a: np.where(a<=.04045,a/12.92,((np.maximum(a,0)+.055)/1.055)**2.4).astype(np.float32)
def tol(a): return torch.where(a<=.0031308,a*12.92,1.055*a.clamp(min=1e-6)**(1/2.4)-.055)
T=lambda a: torch.tensor(np.ascontiguousarray(a),dtype=torch.float32,device=dev)
yy,xx=np.mgrid[0:H,0:W].astype(np.float32); Q=lambda *p: pm(poly(*p)); LW=np.array([.2126,.7152,.0722],np.float32)
z=np.load('tmp/sky.npz'); SKY=z['S']; SG=z['G'][:,::-1].copy()
# bright remains of the painted clouds along the sky edge go back to plain sky, so no still cloud crumbs stay behind the moving ones
m=cv2.dilate((SKY>.5).astype(np.uint8),np.ones((9,9),np.uint8)).astype(np.float32)*((xx>1268)&(xx<1297)&(yy>272)&(yy<359))
m=np.maximum(m*np.clip((base@LW-.42)/.1,0,1),0); SKY=np.maximum(SKY,cv2.GaussianBlur(m.astype(np.float32),(0,0),.5))
Il=lin(I); Bl=lin(base); lum=Il@LW; blum=base@LW
rs=np.random.RandomState(59)
def osc(t,terms): return sum(a*math.sin(TAU*c*t/N+p) for a,c,p in terms)
ss=lambda x: x*x*(3-2*x)
# ---------------------------------------------------------------- lights: every lamp breathes by itself, its spill follows
LT=[]        # name, source mask, spread(px), amp = +-share of the brightness you see, terms, hum
def soft(th,w=.12): return np.clip((lum-th)/w,0,1)
def add(name,m,spread,amp,main,hum=0.,big=None):
    p=(rs.rand()*TAU if big is None else big); q=rs.rand(2)*TAU
    LT.append((name,m.astype(np.float32),spread,amp,[(.80,main,p),(.16,{16:8,8:4,4:8}[main],q[0]),(.10,3,q[1])],hum))
add('no8',Q((250,50),(450,50),(450,450),(250,450)),120,0.19,8,big=0.)
add('no8band',Q((242,2),(450,2),(450,50),(242,50)),30,0.12,8)
add('star',Q((928,40),(1022,40),(1022,330),(928,330)),90,0.19,8,big=2.2)
add('starband',Q((920,4),(1030,4),(1030,40),(920,40)),24,0.12,16)
jam=Q((486,2),(646,2),(646,322),(486,322)); core=jam*np.clip((I[...,0]-.80)/.15,0,1); halo=jam*np.clip((I[...,0]-.12)/.15,0,1)*(1-core)
add('jamcore',core,46,.22,8,.010,big=4.4); add('jamhalo',halo,75,.26,8,big=4.55)
add('dong',Q((770,505),(890,505),(890,630),(770,630)),70,0.19,8,big=3.6)
add('bunsik',Q((672,658),(812,658),(812,706),(672,706)),52,0.19,8)
add('jebon',Q((948,448),(1028,448),(1028,548),(948,548)),46,0.17,8)
add('bug',Q((1750,200),(1846,200),(1846,326),(1750,326))*np.clip((I[...,1]-.25)/.2,0,1),40,0.24,8,.02)
add('jeju',Q((1752,0),(1915,0),(1915,192),(1752,192)),60,0.20,8)
add('whistle',Q((2092,134),(2240,112),(2240,396),(2092,418)),110,0.19,8,big=5.2)
add('whband',(Q((2070,108),(2260,84),(2260,414),(2070,440))-Q((2092,134),(2240,112),(2240,396),(2092,418))).clip(0)*soft(.05),30,0.13,16)
add('print',Q((1940,745),(2066,745),(2066,944),(1940,944)),85,0.19,8,big=1.2)
add('printband',(Q((1927,722),(2078,722),(2078,958),(1927,958))-Q((1940,745),(2066,745),(2066,944),(1940,944))).clip(0)*soft(.04),24,0.12,8)
add('card',Q((1812,826),(1912,826),(1912,948),(1812,948)),62,0.20,8,big=3.1)
for i,(a,c) in enumerate([(1905,1970),(1975,2016),(2020,2063),(2063,2112),(2120,2175),(2205,2262)]):
    add('shop%d'%i,Q((a,440),(c,425),(c,598),(a,598))*soft(.28),[60,60,60,70,80,90][i],[.22,.18,.24,.20,.23,.21][i],[8,16,8,8,16,8][i],big=[2.6,.4,4.4,3.3,1.6,5.4][i])
for i,(a,c) in enumerate([(2020,2112),(2112,2176),(2200,2262)]): add('door%d'%i,Q((a,608),(c,608),(c,960),(a,960))*soft(.22)*(1-Q((1915,715),(2086,715),(2086,960),(1915,960))),90,.18,8,big=[3.5,5.0,.8][i])
add('upwin',Q((1995,0),(2078,0),(2078,60),(1995,105))*soft(.3),70,0.20,8,big=.9)
add('sidewin',Q((1655,330),(1745,330),(1745,458),(1655,458))*soft(.3),50,0.20,8)
add('doorwin',Q((1684,590),(1718,590),(1718,626),(1684,626))*soft(.3),30,0.24,16); add('doorpink',Q((1678,632),(1718,632),(1718,760),(1678,760))*soft(.12),30,0.16,8)
# every far lantern down the street gets its own breath
fm=((lum>.55)&(xx>1128)&(xx<1475)&(yy>430)&(yy<672)).astype(np.uint8); fm=cv2.morphologyEx(fm,cv2.MORPH_OPEN,np.ones((2,2),np.uint8)); n,lb,sta,_=cv2.connectedComponentsWithStats(fm)
fars=sorted([i for i in range(1,n) if sta[i,4]>40],key=lambda i:-sta[i,4])[:30]
_c=(sta[:,:2]+sta[:,2:4]/2); OLD=json.load(open('keep/far_slots.json')); slot=[None]*30; pool=list(fars)      # same box keeps the breath it had in v59; the new blank box takes the free slot of the old lamp
for d_,j,i in sorted((float(np.hypot(*(_c[i]-OLD[j]))),j,i) for j in range(30) for i in pool):
    if d_<9 and slot[j] is None and i not in slot: slot[j]=i
pool=[i for i in pool if i not in slot]; slot=[s_ if s_ is not None else pool.pop(0) for s_ in slot]; fars=slot
for j,i in enumerate(fars): add('far%d'%j,np.clip(cv2.GaussianBlur((lb==i).astype(np.float32),(0,0),1.2)*1.6,0,1),34 if sta[i,4]>1500 else 20,rs.uniform(.20,.28),[8,8,16,8][j%4],big=(j*.618%1)*TAU)
# evening sun on walls and road: patches drift in strength as the clouds pass, never below the painted level by much
occ=np.max([l[1] for l in LT],0); warm=np.clip((I[...,0]-I[...,2]*1.06-.02)/.10,0,1)*np.clip((lum-.035)/.06,0,1)*(1-np.clip(occ*1.5,0,1))*(1-SKY)
road=Q((1290,640),(1450,740),(1700,960),(900,960),(1140,760)); rd_=np.clip((lum-.030)/.05,0,1)*(1-np.clip(occ*1.5,0,1))*road
for i,(a,c) in enumerate([(0,240),(240,480),(480,740),(740,1060),(1060,1300),(1300,1600),(1600,1800),(1800,2100),(2100,2640)]):
    w=np.clip((xx-a)/40+.5,0,1)*np.clip((c-xx)/40+.5,0,1); add('sun%d'%i,warm*w*(1-road),46,[.13,.12,.14,.13,.12,.12,.14,.12,.13][i],16,big=[.6,1.9,3.3,4.6,5.9,.9,2.3,3.7,5.0][i])
for i,(a,c) in enumerate([(640,730),(730,820),(820,960)]): add('road%d'%i,rd_*np.clip((yy-a)/30+.5,0,1)*np.clip((c-yy)/30+.5,0,1),55,.15,16,big=[1.5,2.7,3.9][i])
hs=lambda a: cv2.resize(a,(W//2,H//2),interpolation=cv2.INTER_AREA)
def bl(a,s): return cv2.GaussianBlur(a,(0,0),s)
E=[]; lh=hs(lum); cov=np.zeros((H//2,W//2),np.float32); SRC=[]
for n_,m,sp,*_ in LT:
    mh=hs(m); SRC.append(mh); cov=np.maximum(cov,mh); e=mh*lh; E.append(.55*bl(e,sp/2*.45)+.9*bl(e,sp/2)+1.0*bl(e,sp))
rest=lh*(1-cov); rest=.5*bl(rest,12)+.6*bl(rest,40)
# no lamp reaches the sky or the towers: daylight there
day=hs(np.maximum(SKY,Q((1296,24),(1480,24),(1480,440),(1296,440)))); tot=np.sum(E,0)+rest+.012
M=np.stack([np.clip(np.maximum(e/tot*(1-day),s*.96),0,1) for e,s in zip(E,SRC)]); M=M/np.maximum(M.sum(0),1)
Mt=T(M).reshape(len(LT),-1); names=[l[0] for l in LT]; iF=names.index('jebon'); print('lights',len(LT))
def light_d(t):
    v=[]
    for i,(n_,m,sp,a,tr,h) in enumerate(LT):
        d=1+a*(osc(t,tr)-.22)
        if h: d+=h*(math.sin(TAU*16*t/N)+.6*math.sin(TAU*8*t/N+1))/1.6
        if i==iF:     # the one old tube: a slow sag every 15.87 s, no flicker
            q=((t-520)%952)/60.
            if q<2.6: d-=.12*math.sin(math.pi*q/2.6)**2
        v.append(d)
    return np.array(v,np.float32)
def light_vec(t): return T(light_d(t)**2.2-1)
_w0=np.clip((Il[...,0]-Il[...,2])/(Il[...,0]+.02)/.25,0,1)*np.clip((Il[...,0]-Il[...,1]*.98)/(.06*Il[...,0]+.004),0,1); _w0=np.maximum(_w0*.35,np.clip((lum-.34)/.24,0,1))*(1-SKY)*np.clip(cv2.GaussianBlur((1-Q((1296,24),(1480,24),(1480,440),(1296,440))).astype(np.float32),(0,0),2),0,1); _w0=cv2.GaussianBlur(_w0.astype(np.float32),(0,0),3)
EW=T((.60,1.34,1.80))[:,None,None]; EX=1+(EW-1)*T(_w0)[None]
def shade(img,G,ex=None): g=G.clamp(min=.02)**(EX if ex is None else ex); return img*g/(1+(g-1).clamp(min=0)*img.clamp(0,1))
HG={'jam':(['jamcore'],1.5,1.),'bug':(['bug'],1.6,.8),'no8':(['no8'],.12,1.1),'wh':(['whistle'],.10,1.1),'star':(['star'],.10,1.)}
HL=[];HI=[]
for k_,(ns,ga,sc_) in HG.items():
    ix=[names.index(n) for n in ns]; c_=hs(Il*np.max([LT[i][1] for i in ix],0)[...,None]); HI.append(ix); HL.append((T(bl(c_,9*sc_)*ga*.5).permute(2,0,1),T(bl(c_,30*sc_)*ga*1.3).permute(2,0,1),float(np.mean([LT[i][3] for i in ix]))))
HDAY=T((1-day).astype(np.float32))
def halo(img,t):
    d=light_d(t); o=0
    for ix,(a,b,am) in zip(HI,HL): q=float(np.clip((d[ix].mean()-(1-.9*am))/(1.5*am),0,1.3)); o=o+a*.35*q+b*.34*q*q
    img+=F.interpolate((o*HDAY)[None],size=(H,W),mode='bilinear',align_corners=False)[0]
glow=Il*np.clip((lum-.12)/.3,0,1)[...,None]; gh=hs(glow); LMt=T(.9*bl(gh,14)+1.3*bl(gh,38)+1.5*bl(gh,95)).permute(2,0,1)
# ---------------------------------------------------------------- wind: shared gusts, every body answers with its own weight
BAR=N/32.; GUST=[(1.5,.8,1.),(6,.55,1.2),(10.5,1.,1.),(15.5,.6,.9),(20,.9,1.2),(25,.5,1.),(28.5,.75,1.)]
def gust(t):
    f=0
    for b,a,l in GUST:
        for o in (-N,0,N):
            q=(t-b*BAR-o)/60.; u=np.clip(q/(.6*l),0,1); d=np.clip((q-.9*l)/(1.8*l),0,1); f=f+a*ss(u)*(1-ss(d))
    return f
def resp(x,delay,per,ze,turb,ph):      # damped body on a spring, solved round the loop so that it closes; returned with full extent 1
    n=np.arange(3*N)-delay-x/W*240; F_=gust(n%N)+turb*(.6*np.sin(TAU*9*n/N+ph)+.5*np.sin(TAU*14*n/N+2*ph)+.4*np.sin(TAU*4*n/N+3*ph)); w=TAU/(per*60); th=v=0.; o=np.zeros(3*N)
    for i in range(3*N):
        for _ in range(2): v+=(w*w*(F_[i]-th)-2*ze*w*v)*.5; th+=v*.5
        o[i]=th
    o=o[2*N:]; o=o-(o.max()+o.min())/2*.6; return (o/(o.max()-o.min())).astype(np.float32)
class Crop:
    def __init__(s,a,c,pad=14):
        ys,xs=np.nonzero(a>.004); s.y0,s.y1=max(0,ys.min()-pad),min(H,ys.max()+pad+1); s.x0,s.x1=max(0,xs.min()-pad),min(W,xs.max()+pad+1)
        A=T(a[s.y0:s.y1,s.x0:s.x1]); C=T(c[s.y0:s.y1,s.x0:s.x1]).permute(2,0,1); s.P=torch.cat([C*A[None],A[None]])[None]
        s.h,s.w=s.P.shape[2:]; s.Y,s.X=torch.meshgrid(torch.arange(s.h,device=dev)+s.y0+0.,torch.arange(s.w,device=dev)+s.x0+0.,indexing='ij')
    def warp(s,sx,sy):
        g=torch.stack([(sx-s.x0)/(s.w-1)*2-1,(sy-s.y0)/(s.h-1)*2-1],-1)[None]; return F.grid_sample(s.P,g,mode='bicubic',padding_mode='border',align_corners=True)[0].clamp(0,1)
    def over(s,img,p,shade=None,occ=None):
        a=p[3:]; c=p[:3] if shade is None else p[:3]*shade
        if occ is not None: a=a*occ; c=c*occ
        v=img[:,s.y0:s.y1,s.x0:s.x1]; v.mul_(1-a).add_(c)
# ---------------------------------------------------------------- wires: one layer, one continuous bend field (no strand can tear), ends tied
_a=D['WA'][...,None]; _pm=np.clip(Il-(1-_a)*Bl,0,None); _bb=np.clip((blum-.30)/.1,0,1)[...,None]; _c=np.where(_a>.02,np.minimum(_pm/np.maximum(_a,.02),1),Il); _k=np.clip((_a-.45)/.4,0,1); _c=np.minimum(_c,np.maximum(Il,.015))*(1-_k)+Il*_k; _c=Il*(1-_bb)+_c*_bb
WC=Crop(D['WA'],_c.astype(np.float32),pad=22); WR={}; _w=[];_f=[]; sl=(slice(WC.y0,WC.y1),slice(WC.x0,WC.x1))
for j,(k,(p,h,pp,cyc,r)) in enumerate(WIRES.items()):
    q,ln=QW[k]; ch=q[-1]-q[0]; nrm=np.array([-ch[1],ch[0]])/np.hypot(*ch); nrm=-nrm if nrm[1]<0 else nrm
    nrm=nrm*.75+np.array([.0,1])*.25 if abs(ch[0])>abs(ch[1])*.5 else np.array([1.,.0]); nrm/=np.hypot(*nrm)
    _w.append(1/(np.maximum(D['dist'][k][sl]-(19+14*np.clip((135-yy[sl])/50,0,1) if k=='H' else h*.7),0)+3.5)**2.2); _f.append(D['sp'][k][sl])
    heavy=k in('H','I'); WR[k]=dict(n=nrm,pp=pp,x=q[:,0].mean(),d=resp(q[:,0].mean(),rs.uniform(0,22),(3.9 if heavy else 1.7+1.5*math.sqrt(ln/300))*rs.uniform(.92,1.08),.16 if heavy else .12,rs.uniform(.28,.42),rs.rand()*TAU))
for k_,v_ in (('F',2.5),('C2',3.),('C',9),('B',9),('E',10),('L',9.5),('K',8)): WR[k_]['pp']=v_
for a,b,al in (('I2','I',0),('N2','N',0),('K','J',12),('L','J',16),('C2','C',0),('F','C',0),('B','C',3),('E','C',8)): WR[a]['d']=np.roll(WR[b]['d'],al)     # strands lying on each other ride together
_w=np.stack(_w); _w/=_w.sum(0); _f=np.stack(_f); WN=T(np.array([WR[k]['n'] for k in WIRES]))
WS1=T(_w*np.sin(np.pi*_f)); WS2=T(_w*np.sin(2*np.pi*_f)*np.minimum(1,1.)); ph2=rs.rand(len(WIRES))*TAU
GA=np.array([min(1.,gust(t)) for t in range(N)],np.float32)
def wire_d(k,t): r=WR[k]; return r['pp']*1.28*r['d'][int(t)%N]*(.8+.6*GA[int(t-r['x']/W*240)%N])
# a strand that ends on another strand follows it there, so joints never shear
KS=list(WIRES); HOST={}
for k in KS:
    for e,p in ((0,QW[k][0][0]),(1,QW[k][0][-1])):
        best=None
        for h_ in KS:
            if h_==k or (k,h_) in (('I','I2'),('H','I'),('B','C2'),('B','A'),('J','K'),('N','M'),('N','N2'),('C','A')): continue
            q=QW[h_][0]; d=np.hypot(*(q-p).T); i=d.argmin(); f=i/(len(q)-1); lim=WIRES[h_][1]+7
            if d[i]<lim and .04<f<.96 and (best is None or d[i]<best[0]): best=(d[i],h_,f)
        if best: HOST[(k,e)]=best[1:]
print('joints',{k:(v[0],round(v[1],2)) for k,v in HOST.items()})
FT=T(_f); WTt=T(_w); NN=np.array([WR[k]['n'] for k in KS]); DR=None
def ends_(g):
    E=np.zeros((len(KS),2,2))
    for _ in range(4):
        for (k,e),(h_,f) in HOST.items(): j=KS.index(h_); E[KS.index(k),e]=math.sin(math.pi*f)*g[j]*NN[j]+(1-f)*E[j,0]+f*E[j,1]
    return E
def wires(img,t):
    gn=np.array([wire_d(k,t) for k in KS]); g=T(gn); g2=T([.07*WR[k]['pp']*math.sin(TAU*(17+j%5)*t/N+ph2[j]) for j,k in enumerate(KS)]); E=T(ends_(gn))
    d=WS1*g[:,None,None]+WS2*g2[:,None,None]; o=[]
    for c in (0,1): o.append((d*WN[:,c,None,None]+WTt*((1-FT)*E[:,0,c,None,None]+FT*E[:,1,c,None,None])).sum(0))
    WC.over(img,WC.warp(WC.X-o[0],WC.Y-o[1]))
# ---------------------------------------------------------------- awning hem: only the lowest strip lifts, both ends tied
ay0,ay1,ax0,ax1=518,590,405,770; AI=T(Il[ay0:ay1,ax0:ax1]).permute(2,0,1)[None]; AB=T(lin(L['aw_bg'][...,::-1])[ay0:ay1,ax0:ax1]).permute(2,0,1); aY,aX=torch.meshgrid(torch.arange(ay1-ay0,device=dev)+ay0+0.,torch.arange(ax1-ax0,device=dev)+ax0+0.,indexing='ij')
aw_r=((aY-530)/30).clamp(0,1)**1.6*(((aX-416)/90).clamp(0,1)*((757-aX)/70).clamp(0,1)); hem=574.5; aw_in=((aX-416)/3).clamp(0,1)*((756.5-aX)/2).clamp(0,1); AWD=resp(590,0,2.6,.14,.5,1.9)
def awning(img,t):
    a=TAU*24*t/N; d=aw_r*(3.2*AWD[int(t)%N]+.7*torch.sin((aX-416)*.032-a)+.3*torch.sin((aX-416)*.075-a*2+1)); hemy=hem+d
    g=torch.stack([(aX-ax0)/(ax1-ax0-1)*2-1,(aY-d-ay0)/(ay1-ay0-1)*2-1],-1)[None]; w=F.grid_sample(AI,g,mode='bicubic',padding_mode='border',align_corners=True)[0].clamp(0,1)
    k=((hemy-aY)/1.6+.5).clamp(0,1)*aw_in*(aw_r>0); v=img[:,ay0:ay1,ax0:ax1]; under=AB*(aw_r>0)*aw_in*((aY-556)/4).clamp(0,1)
    m=aw_in*((aY-530)/6).clamp(0,1)*((hem+5-aY)/2).clamp(0,1); new=w*k+AB*(1-k); v.mul_(1-m).add_(new*m)
# ---------------------------------------------------------------- sky
SY=380; sx0,sx1=716,1560; Sm=T(SKY[:SY,sx0:sx1]); SGt=T(np.repeat(SG[:SY,None],sx1-sx0,1)).permute(2,0,1); DK=[]
for (d,o,_),ph0,lap in zip(decks(),(0.,0.,(1213-480)/1000.,.04),(1,1,1,1)): DK.append((T(d).permute(2,0,1),o,ph0,lap))
CX=torch.arange(sx0,sx1,device=dev)
def strip(C,ph0,lap,t,X=CX,row=None):
    w=C.shape[2]; s=(t/N*lap+ph0)*w; i=math.floor(s); f=s-i; a=C[:,:,(X-i)%w]; return a*(1-f)+C[:,:,(X-i-1)%w]*f
def sky(img,t):
    c=SGt.clone()
    for C,o,p,l in DK: s=strip(C,p,l,t); a=s[3:]*o; c=c*(1-a)+s[:3]*o
    c=torch.where(c<=.04045,c/12.92,((c.clamp(min=0)+.055)/1.055)**2.4); v=img[:,:SY,sx0:sx1]; v.mul_(1-Sm).add_(c*Sm)
# ---------------------------------------------------------------- tower glass: the clouds pass over the panes, each pane slightly off its neighbour; a few rooms go on and off
gl=np.zeros((H,W),np.float32); 
for p,a in (((1343,30),(1480,30),(1480,438),(1343,438)),1.),(((1302,52),(1324,52),(1324,438),(1302,438)),.8),(((1036,76),(1082,76),(1082,180),(1036,130)),.8),(((1162,226),(1262,226),(1262,350),(1230,350),(1230,260),(1185,260),(1162,238)),.55),(((1036,30),(1100,30),(1100,70),(1036,70)),.45): gl=np.maximum(gl,Q(*p)*a)
gl*=np.clip((blum-.24)/.14,0,1)*(1-SKY)*np.clip((base[...,2]-base[...,0]+.05)/.1,0,1); gx0,gx1,gy1=1030,1486,442
G1=T(cv2.GaussianBlur(gl,(0,0),.6)[:gy1,gx0:gx1]); fl=np.floor((yy[:gy1,gx0:gx1]-1)/25.3); co=np.floor((xx[:gy1,gx0:gx1]-1345)/11.); rj=np.random.RandomState(4).uniform(-1,1,(40,80,2)).astype(np.float32)
jj=rj[fl.astype(int)%40,co.astype(int)%80]; RW,RH=760,440
rf=np.concatenate([cv2.GaussianBlur(np.random.RandomState(s).randn(RH,RW*3).astype(np.float32).reshape(RH,RW*3)[:,:RW].repeat(1,0),(0,0),.1)[None] for s in (1,)])[0]
def tile(w,h,seed,sx,sy):
    r=np.random.RandomState(seed); f=0
    for o,a in ((1,1),(2,.5),(4,.22)): n=np.tile(r.randn(h,w).astype(np.float32),(1,3)); n=cv2.GaussianBlur(n,(0,0),sigmaX=sx/o,sigmaY=sy/o)[:,w:2*w]; f=f+a*n/n.std()
    return f/f.std()
RF=T(1/(1+np.exp(-(tile(RW,RH,7,46,26)-.15)*3.4))); rix=T(xx[:gy1,gx0:gx1]+jj[...,0]*5).long(); riy=T((yy[:gy1,gx0:gx1]+jj[...,1]*5).clip(0,RH-1)).long()
def glass(img,t):
    s=t/N*RW; i=math.floor(s); f=s-i; r=RF[riy,(rix-i)%RW]*(1-f)+RF[riy,(rix-i-1)%RW]*f; v=img[:,:gy1,gx0:gx1]
    v.mul_(1-G1*.10+G1*r*.46).add_((G1*r)[None]*T((.050,.034,.044))[:,None,None])
ROOM=[]  # pane box, on from, for (fractions of the loop), strength
for i,(x0,y0,x1,y1,a,b,g) in enumerate([(1369,78,1389,100,.05,.42,1.),(1440,104,1459,124,.30,.40,.9),(1355,130,1377,150,.62,.50,.8),(1429,54,1448,73,.52,.36,.9),(1391,54,1409,73,.80,.38,.7),(1461,154,1477,177,.12,.45,1.),(1304,341,1321,352,.40,.45,.8),(1304,236,1321,252,.70,.40,.7),(1193,229,1209,243,.20,.45,.7),(1232,283,1246,298,.86,.42,.8),(1060,104,1078,124,.58,.38,.7)]):
    m=Q((x0+.5,y0+.5),(x1-.5,y0+.5),(x1-.5,y1-.5),(x0+.5,y1-.5))*np.clip((blum-.20)/.10,0,1); sp=cv2.GaussianBlur(m,(0,0),10)*(gl>.1)*.22; tx=np.clip(blum/(blum[y0+2:y1-2,x0+2:x1-2].mean()+1e-3),.35,1.35)**1.6
    Y0,Y1,X0,X1=max(0,y0-34),y1+34,x0-34,x1+34; c=np.array([(.80,.56,.27),(.76,.60,.36),(.86,.62,.33)][i%3],np.float32)*g*rs.uniform(.82,1.05); grad=1.12-.3*(yy-y0)/(y1-y0)
    ROOM.append((X0,Y0,T(m[Y0:Y1,X0:X1]*.80),T(sp[Y0:Y1,X0:X1]),T((c*(tx*grad)[...,None])[Y0:Y1,X0:X1]).permute(2,0,1).clamp(0,1),T(c)[:,None,None],a,b,rs.uniform(3.,6.)))
def rooms(img,t):
    for x0,y0,m,sp,c,cc,a,b,r in ROOM:
        u=((t/N-a)%1.)*N/60.; on=b*N/60.; e=ss(min(max(u/r,0),1))*(1-ss(min(max((u-on)/r,0),1)))
        if e>0: h,w=m.shape; v=img[:,y0:y0+h,x0:x0+w]; v.mul_(1-m*e).add_(c*m*e+sp*e*cc)
# ---------------------------------------------------------------- left bay of the lit shop: a TV behind the curtain (slow tint, no blinking)
tv=T(cv2.GaussianBlur(Q((1909,500),(1968,492),(1968,592),(1909,592))*np.clip((lum-.2)/.15,0,1),(0,0),1.)[480:600,1900:1980])
def tvp(img,t): v=.5+.28*math.sin(TAU*13*t/N)+.2*math.sin(TAU*21*t/N+2)+.12*math.sin(TAU*34*t/N+4); r=img[:,480:600,1900:1980]; r.mul_(1-tv[None]*v*T((.30,.10,-.22))[:,None,None])
# ---------------------------------------------------------------- air at the end of the street: soft haze breathing toward us and away (log-polar = true depth scaling)
vx,vy=1286,622; hx0,hx1,hy0,hy1=1120,1500,440,790; X_,Y_=xx[hy0:hy1,hx0:hx1]-vx,yy[hy0:hy1,hx0:hx1]-vy; rr=np.hypot(X_,Y_*1.15)+6; lr=np.log(rr)/math.log(2); th=np.arctan2(Y_,X_)/TAU+.5
HW,HH=512,512; r_=np.random.RandomState(12); hn=np.tile(r_.randn(HH,HW).astype(np.float32),(3,3)); hn=sum(a*(lambda n:n/n.std())(cv2.GaussianBlur(hn,(0,0),sigmaX=s*1.5,sigmaY=s)[HH:2*HH,HW:2*HW]) for s,a in ((40,1),(18,.5))); HNt=T(1/(1+np.exp(-hn*1.5)))[None,None]
hm=np.exp(-((X_/95)**2+((Y_+8)/62)**2)**.9)+.35*np.exp(-((X_/165)**2+((Y_-10)/90)**2)); hm*=1-np.clip((xx[hy0:hy1,hx0:hx1]-1476)/8,0,1); hm*=np.clip((xx[hy0:hy1,hx0:hx1]-1128)/30,0,1); HM=T(hm); lrT,thT=T(lr/4.),T(th)
hc=T(bl(gh,30)[hy0//2:hy1//2,hx0//2:hx1//2]).permute(2,0,1); hc=F.interpolate(hc[None],size=(hy1-hy0,hx1-hx0),mode='bilinear')[0]; hc=hc/(hc.mean()+.05)*.5
HP=F.pad(HNt,(0,1,0,1),mode='circular')
def haze(img,t,G):
    o=0
    for sgn,c,ph,w in ((1,5,0.,.6),(-1,3,.37,.4)):       # one sheet drifting toward us, a fainter one receding
        u=(thT+ph)%1.; v=(lrT-sgn*c*t/N+ph)%1.; o=o+w*F.grid_sample(HP,torch.stack([u*2-1,v*2-1],-1)[None],mode='bilinear',align_corners=True)[0,0]
    a=(HM*(.05+.36*o)).clamp(0,.6); c=T((.22,.145,.165))[:,None,None]*.55+hc*T((.20,.13,.10))[:,None,None]; v=img[:,hy0:hy1,hx0:hx1]; v.mul_(1-a*.45).add_(c*a)
# ---------------------------------------------------------------- moths
def moth(img,t,c,R,cyc,ph,size,blur=3.,op=.72):
    def pos(t): a=TAU*t/N; return (c[0]+R[0]*(.6*math.sin(cyc*a+ph)+.3*math.sin((cyc*2+3)*a+ph*2)+.14*math.sin(41*a+1)),c[1]+R[1]*(.6*math.cos((cyc+1)*a+ph)+.28*math.sin((cyc*2+1)*a+2)+.16*math.sin(53*a)))
    x,y=pos(t); q=TAU*t/N; an=-math.pi/2+.75*math.sin(5*q+ph)+.45*math.sin(11*q+2*ph)+.2*math.sin(23*q); n=int(size*1.6)+6; xi,yi=int(x)-n,int(y)-n; m=2*n+1
    Y,X=torch.meshgrid(torch.arange(m,device=dev)+yi-y,torch.arange(m,device=dev)+xi-x,indexing='ij'); cu,s=math.cos(an),math.sin(an); U=cu*X+s*Y; V=-s*X+cu*Y; A=0
    for k in range(4):
        f=.30+.70*abs(math.sin(TAU*(222*(t+k/4)/N)+ph)); A=A+sum(torch.sigmoid(blur*(1-((U+.30*V.abs()-.02*size)/(.34*size))**2-((V-sg*.44*size*f)/(.50*size*f))**2)) for sg in (-1,1)).clamp(0,1)
    A=(A/4).clamp(0,1)*op; B=torch.sigmoid((blur+1)*(1-(U/(.5*size))**2-(V/(.13*size))**2)); A=torch.maximum(A,B*op*1.2)
    col=T((.95,.50,.24))*(.16+1.5*LMt[:,int(y)//2,int(x)//2].mean()).clamp(max=1); v=img[:,yi:yi+m,xi:xi+m]; v.mul_(1-A).add_(A*col[:,None,None])
base_t=T(Bl).permute(2,0,1)
def frame(t):
    img=base_t.clone(); sky(img,t); glass(img,t); rooms(img,t)
    G=1+(light_vec(t)[None]@Mt).reshape(1,H//2,W//2); G=F.interpolate(G[None],size=(H,W),mode='bilinear',align_corners=False)[0]
    haze(img,t,G); wires(img,t); awning(img,t); tvp(img,t); img=shade(img,G); halo(img,t)
    moth(img,t,(905,560),(34,46),7,.4,8); moth(img,t,(2168,520),(60,60),6,2.2,9); moth(img,t,(470,300),(46,90),5,4.0,14,blur=1.8,op=.55)
    return tol(img.clamp(0,1)).clamp(0,1)
g_=torch.Generator(device=dev); g_.manual_seed(1); DITH=(torch.rand((1,H,W),generator=g_,device=dev)-.5)
def u8(x): return (x*255+.5+DITH*.6).clamp(0,255).byte().permute(1,2,0).contiguous().cpu().numpy()
