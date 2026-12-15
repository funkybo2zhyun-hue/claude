import sys; sys.path.insert(0,'scripts'); from geo import *
import torch, torch.nn.functional as F, pickle, subprocess, os, math
dev='cuda'; N=3808; FPS=60; TAU=2*math.pi
D=pickle.load(open('tmp/layers.pkl','rb')); I=D['I'][...,::-1].copy(); base=D['base'][...,::-1].copy(); L=D['L']
lin=lambda a: np.where(a<=.04045,a/12.92,((a+.055)/1.055)**2.4).astype(np.float32)
def tol(a): return torch.where(a<=.0031308,a*12.92,1.055*a.clamp(min=1e-6)**(1/2.4)-.055)
T=lambda a: torch.tensor(np.ascontiguousarray(a),dtype=torch.float32,device=dev)
# v58: the post covers the last lantern over its whole width; tassels are matted by their own darkness (no pale rim when they swing)
_lu=lambda a:a@np.array([.2126,.7152,.0722],np.float32)
_p=pm(poly((1786.6,640),(1826,640),(1826,735),(1786.6,735))); L['pole']['a']=np.maximum(L['pole']['a'],cv2.GaussianBlur(_p,(0,0),.5))
for _k,_y in (('l2',797),('l4',759),('l5',729)):
    _a=L[_k]['a'].copy(); _m=np.clip((_lu(base)-_lu(I)-.05)/.16,0,1); _a[_y:]=np.minimum(_a[_y:],_m[_y:]); L[_k]['a']=_a
Il=lin(I); Bl=lin(base); lum=Il@np.array([.2126,.7152,.0722],np.float32)
yy,xx=np.mgrid[0:H,0:W].astype(np.float32)
rs=np.random.RandomState(56)
def osc(t,terms): return sum(a*math.sin(TAU*c*t/N+p) for a,c,p in terms)      # c = whole cycles per loop
# ---------------------------------------------------------------- lights
LT=[]  # name, source mask, spread(px), amp, terms, hum
def soft(th,w=.12): return np.clip((lum-th)/w,0,1)
def add(name,m,spread,amp,main,hum=0.):
    p=rs.rand(3)*TAU; o={16:8,8:4,4:8}[main]
    LT.append((name,m.astype(np.float32),spread,amp,[(.62,main,p[0]),(.26,o,p[1]),(.2,2,p[2])],hum))
Q=lambda *p: pm(poly(*p))
add('nogari',Q((529,202),(784,202),(784,446),(529,446)),90,.085,8)
add('jamkkan',Q((966,42),(1096,42),(1096,312),(966,312)),85,.075,4)
add('bammudae',Q((1578,46),(1768,46),(1768,390),(1578,390)),110,.09,8)
add('bamframe',(Q((1538,0),(1800,0),(1800,435),(1538,435))-Q((1556,0),(1786,0),(1786,412),(1556,412))).clip(0)*soft(.25),60,.07,4)
add('golbaengi',Q((905,715),(955,715),(955,852),(905,852)),45,.08,16)
for i,(a,b) in enumerate([(1856,1911),(1911,1972),(1972,2030),(2030,2088)]):
    add('hof%d'%i,Q((a,44),(b,44),(b,118),(a,118))*soft(.35),34,.12,[8,16,4,8][i])
add('hofstrip',Q((1795,160),(2160,160),(2160,180),(1795,180))*soft(.3),35,.07,8)
add('hopeu',Q((380,548),(476,600),(476,656),(380,644))*soft(.2),30,.09,8)
add('tubes',Q((372,500),(560,600),(560,645),(372,560))*soft(.35),55,.09,16)
neon=Q((860,400),(912,440),(912,610),(860,570))*np.clip((Il[...,2]+Il[...,0]-.35)/.2,0,1); add('neon',neon,46,.11,8,.02)
add('neonframe',Q((845,340),(935,430),(935,690),(845,600))*soft(.42)*(1-neon),40,.05,4)
for i,(x0,y0,x1,y1) in enumerate([(2245,140,2318,225),(2318,95,2376,185),(2380,48,2446,155),(2446,0,2506,92),(2506,0,2570,60)]):
    add('uri%d'%i,Q((x0,y0),(x1,y0),(x1,y1),(x0,y1))*soft(.4)*((yy-(xx-2180)*-.62-390)<0),32,.12,[8,4,16,8,4][i],.008)
for i,(x,y,r) in enumerate(BULBS):
    d=np.hypot(xx-x,yy-y); m=np.clip(r+.5-d,0,1)
    for (x2,y2,r2) in BULBS[i+1:i+2]: pass
    for (x2,y2,r2) in BULBS[max(0,i-1):i]: m=m*(1-np.clip(r2+.5-np.hypot(xx-x2,yy-y2),0,1)) if i>13 else m
    add('b%d'%i,m,22,.13,[16,8,16,4][i%4])
for i,(x,y,r) in enumerate(GLOBES): add('g%d'%i,np.clip(r+.5-np.hypot(xx-x,yy-y),0,1),75,.11,[8,4,16][i])
add('street',Q((985,455),(1035,462),(1038,500),(985,490))*soft(.5),70,.09,8)
for i,(x,y) in enumerate([(1990,468),(1935,519),(1880,559),(1833,591),(1788,622)]): add('pend%d'%i,np.exp(-((xx-x)**2/18**2+(yy-y)**2/10**2)/2)*soft(.25),48,.13,[8,16,4,8,16][i])
add('ball',np.clip(18-np.hypot(xx-742,yy-714),0,1),60,.1,8)
add('lamp2',Q((675,680),(750,680),(750,702),(675,702))*soft(.4)*(np.hypot(xx-742,yy-714)>18),45,.07,4)
add('fluo',Q((505,130),(560,160),(560,192),(505,192))*soft(.35),55,.04,8)          # the one old tube
for i,k in enumerate(LAN): add('lan'+k,pm(LAN[k][0]),42,[.15,.13,.16,.12,.14][i],[8,16,8,4,16][i])
add('biglan',pm(BIG_BODY),60,.1,4)
add('pinksign',Q((1333,400),(1422,400),(1422,688),(1333,688)),55,.07,8)
add('strip',Q((1192,445),(1238,445),(1238,690),(1192,690))*soft(.35),40,.08,4)
add('chim',Q((1333,702),(1436,702),(1436,800),(1333,800))*soft(.4),40,.06,16)
add('box',Q((1460,808),(1612,808),(1612,900),(1460,900))*soft(.45),70,.09,8)
add('upwin',Q((2172,640),(2308,640),(2308,745),(2172,745))*soft(.4),55,.07,4)
add('rwin',Q((2390,690),(2640,640),(2640,960),(2390,960))*soft(.25),60,.07,8)
add('midwin',Q((1700,790),(1790,790),(1790,935),(1700,935))*soft(.2),45,.07,8)
for i,(x0,y0,x1,y1) in enumerate([(1228,825,1252,872),(1262,822,1280,846),(1134,868,1166,942),(1160,840,1190,930)]): add('far%d'%i,Q((x0,y0),(x1,y0),(x1,y1),(x0,y1))*soft(.35),26,.1,[8,4,16,8][i])
# v58: big surfaces breathe on an 8 s / 16 s cycle; the paper lantern and the signs sit a quarter breath apart so something is always moving
for n_,am_,ph_,o_ in (('biglan',.185,0.,2.5),('nogari',.130,1.45,2.6),('bammudae',.135,1.85,4.1),('jamkkan',.12,1.2,.3),('rwin',.10,.5,3.3),('pinksign',.10,2.2,1.9)):
    j_=[l[0] for l in LT].index(n_); l=LT[j_]; LT[j_]=(l[0],l[1],l[2],am_,[(.70,8,ph_),(.15,4,o_),(.10,3,o_*2)],l[5])
hs=lambda a: cv2.resize(a,(W//2,H//2),interpolation=cv2.INTER_AREA)
def bl(a,s): return cv2.GaussianBlur(a,(0,0),s)
E=[]; lh=hs(lum); cov=np.zeros((H//2,W//2),np.float32); SRC=[]
for n,m,sp,*_ in LT:
    mh=hs(m); SRC.append(mh); cov=np.maximum(cov,mh); e=mh*lh; E.append(.55*bl(e,sp/2*.45)+.9*bl(e,sp/2)+1.0*bl(e,sp))
rest=lh*(1-cov); rest=.5*bl(rest,12)+.6*bl(rest,40)
tot=np.sum(E,0)+rest+.012
M=np.stack([np.clip(np.maximum(e/tot,s*.96),0,1) for e,s in zip(E,SRC)])
over=np.maximum(M.sum(0),1); M=M/over
Mt=T(M).reshape(len(LT),-1); names=[l[0] for l in LT]; iF=names.index('fluo')
print('lights',len(LT))
def light_vec(t):
    v=[]
    for i,(n,m,sp,a,tr,h) in enumerate(LT):
        x=osc(t,tr); g=a*(x-.25)          # sits slightly below the painted level so highlights never clip
        if h: g+=h*(math.sin(TAU*223*t/N)+.6*math.sin(TAU*341*t/N+1))/1.6
        if i==iF:
            q=((t-380)%952)/60.           # once every 15.87 s, 0.9 s long
            if q<2.6: g-=.16*math.sin(math.pi*q/2.6)**2      # old tube sags once, softly - no flicker
        v.append(g)
    return T(np.array(v,np.float32))
# coloured light field used to tint steam
glow=Il*np.clip((lum-.12)/.3,0,1)[...,None]; gh=hs(glow); LM=.9*bl(gh,14)+1.3*bl(gh,38)+1.5*bl(gh,95)
LMt=T(LM).permute(2,0,1)
# ---------------------------------------------------------------- wind
def wind(t,x):   # gusts cross the street left to right, ~4.5 s over the full width
    u=t-x/W*270
    return .55*math.sin(TAU*4*u/N+.6)+.35*math.sin(TAU*8*u/N+2.1)+.22*math.sin(TAU*16*u/N+4.0)+.25*math.sin(TAU*1*u/N+1)
# ---------------------------------------------------------------- moving cut-outs
class Crop:
    def __init__(s,a,c,pad=14,box=None):
        ys,xs=np.nonzero(a>.004); s.y0,s.y1=max(0,ys.min()-pad),min(H,ys.max()+pad+1); s.x0,s.x1=max(0,xs.min()-pad),min(W,xs.max()+pad+1)
        A=T(a[s.y0:s.y1,s.x0:s.x1]); C=T(c[s.y0:s.y1,s.x0:s.x1]).permute(2,0,1); s.P=torch.cat([C*A[None],A[None]])[None]
        s.h,s.w=s.P.shape[2:]; s.Y,s.X=torch.meshgrid(torch.arange(s.h,device=dev)+s.y0+0.,torch.arange(s.w,device=dev)+s.x0+0.,indexing='ij')
    def warp(s,sx,sy):
        g=torch.stack([(sx-s.x0)/(s.w-1)*2-1,(sy-s.y0)/(s.h-1)*2-1],-1)[None]
        return F.grid_sample(s.P,g,mode='bicubic',padding_mode='border',align_corners=True)[0].clamp(0,1)
    def over(s,img,p,shade=None):
        a=p[3:]; c=p[:3] if shade is None else p[:3]*shade; v=img[:,s.y0:s.y1,s.x0:s.x1]; v.mul_(1-a).add_(c)
    def rot(s,th,piv):
        c,n=math.cos(th),math.sin(th); dx,dy=s.X-piv[0],s.Y-piv[1]; return s.warp(piv[0]+c*dx+n*dy,piv[1]-n*dx+c*dy)
# one wire layer, one continuous bend field: every bundle owns the field near itself and hands over smoothly
# where bundles cross or touch, so no strand can tear. Ends are pinned (sin profile = 0 at both anchors).
WA=D['WA']; WC=Crop(WA,Il,pad=22); WR={}
_w=[];_f=[]
for j,(k,(p,h,_,cyc)) in enumerate(WIRES.items()):
    q,_s,ln=wire_path(p); pts=np.array(p,float); ch=pts[-1]-pts[0]; nrm=np.array([-ch[1],ch[0]])/np.hypot(*ch)
    if nrm[1]<0: nrm=-nrm
    nrm=nrm*.75+np.array([0,1])*.25; nrm/=np.hypot(*nrm)
    sl=(slice(WC.y0,WC.y1),slice(WC.x0,WC.x1)); S=L[k]['s'][sl]; d=np.minimum(L[k]['d'][sl],400.)
    _w.append(1/(np.maximum(d-h*.6,0)+2.)**2.2); _f.append(S)
    pp=8+4*np.clip((ln-100)/290,0,1)                                      # wanted swing at mid-span, px at 2640
    WR[k]=dict(n=nrm,cyc=cyc,x=pts[:,0].mean(),ph=rs.rand()*TAU,ln=ln,pp=pp,a=1.)
for k in ('w7','w8'): WR[k].update({q:WR['w9'][q] for q in ('cyc','x','ph')})   # these lie against each other: same gust, same time
_w=np.stack(_w); _w/=_w.sum(0); _f=np.stack(_f)
# strands that enter the orange sign from its left edge stay tied to the still bundle outside it
_X,_Y=np.meshgrid(np.arange(WC.x0,WC.x1),np.arange(WC.y0,WC.y1)); _g=np.clip((_X-1345)/42,0,1); _g=_g*_g*(3-2*_g); _in=np.clip((_Y-440)/12,0,1)*np.clip((565-_Y)/50,0,1)*np.clip((L['w6']['d'][sl]-10)/10,0,1); _in=_in*(_X>1325)*(_X<1430); PIN=1-_in*(1-_g)
_w=_w*PIN
WN=T(np.array([WR[k]['n'] for k in WIRES],np.float32))
def wire_d(k,t):     # (fundamental, second mode) in px
    r=WR[k]; u=t-r['x']/W*270; c=r['cyc']
    g=.55*wind(t,r['x'])+.55*math.sin(TAU*c*u/N+r['ph']); g2=.10*math.sin(TAU*min(c*2,16)*u/N+r['ph']*2.3)
    return r['a']*g,r['a']*g2
for k,r in WR.items():
    d=[wire_d(k,t)[0] for t in range(0,N,8)]; r['a']=r['pp']/(max(d)-min(d))
WS1=T(_w*np.sin(np.pi*_f)); WS2=T(_w*np.sin(2*np.pi*_f))
def wires(img,t):
    g=T(np.array([wire_d(k,t) for k in WIRES],np.float32)); D=WS1*g[:,0,None,None]+WS2*g[:,1,None,None]
    dx=(D*WN[:,0,None,None]).sum(0); dy=(D*WN[:,1,None,None]).sum(0); WC.over(img,WC.warp(WC.X-dx,WC.Y-dy))
LC={k:Crop(L[k]['a'],lin(L[k]['c'][...,::-1]),pad=26) for k in LAN}
# v58: real damped pendulums pushed by shared gusts. A gust reaches each lantern a moment after its neighbour, they swing up together,
# then each settles at its own period (sqrt of its length). Solved twice around the loop so the state closes on itself.
BAR=N/32.
GUST=[(2,1.,1.),(7,.62,1.3),(11.5,.9,.9),(17,1.,1.15),(21.5,.6,1.),(26.5,.85,1.2)]   # bar, strength, length
def gust(t):
    f=0
    for b,a,l in GUST:
        for o in (-N,0,N):
            q=(t-b*BAR-o)/60.; u=np.clip(q/(.55*l),0,1); d=np.clip((q-.9*l)/(1.5*l),0,1); f=f+a*(u*u*(3-2*u))*(1-d*d*(3-2*d))
    return f
def pend(x,delay,per,ze,turb,ph,pp,R):
    n=np.arange(3*N)-delay-x/W*200; F=gust(n%N)+turb*(.6*np.sin(TAU*11*n/N+ph)+.5*np.sin(TAU*18*n/N+2*ph)+.3*np.sin(TAU*5*n/N+3*ph))
    w=TAU/(per*60); th=v=0.; o=np.zeros(3*N)
    for i in range(3*N):
        for _ in range(2): v+=(w*w*(F[i]-th)-2*ze*w*v)*.5; th+=v*.5
        o[i]=th
    o=o[2*N:]; o=o-(o.max()+o.min())/2*.55; return o*math.degrees(math.asin(pp/R))/(o.max()-o.min())
LP={}
for i,(k,(p,pv,ry,tl,am)) in enumerate(LAN.items()):
    R=(tl[3] if tl else p[:,1].max())-pv[1]; pp=[17,22,19,24,21][i]
    LP[k]=dict(R=R,pp=pp,th=pend(pv[0],[0,9,5,14,20][i],3.3*math.sqrt(R/100),[.10,.075,.09,.07,.08][i],[.26,.2,.3,.22,.25][i],[.3,2.5,4.4,1.2,5.6][i],pp,R))
def lan_th(k,t): return LP[k]['th'][int(t)%N]
def lantern(img,k,t): LC[k].over(img,LC[k].rot(math.radians(-lan_th(k,t)),LAN[k][1]))
BC=Crop(L['big']['a'],lin(L['big']['c'][...,::-1]),pad=24)
BTH=pend(200,0,6.4,.07,.5,1.1,27,960-BIG_PIV[1])
def big_th(t): return BTH[int(t)%N]
def biglan(img,t): BC.over(img,BC.rot(math.radians(-big_th(t)),BIG_PIV))
PC=Crop(L['paper']['a'],lin(L['paper']['c'][...,::-1]),pad=12); PL=Crop(L['pole']['a'],Il)
pu=((PC.Y-745)/215).clamp(0,1); pv_=((PC.X-2131)/190).clamp(0,1)
def paper(img,t):  # taped along the top edge; one bending sheet, lower right corner lifts most
    w=wind(t,2230); r=pu**2*(.45+.55*pv_); ph=TAU*16*t/N
    dx=r*(3.2*w+1.1*math.sin(ph+.5)); dy=-r*(1.6*w+.9*math.sin(ph-.6))-pu**2*pv_*1.2*math.sin(TAU*8*t/N+1)
    ripple=pu**1.5*torch.sin(pv_*3.4+pu*2.2-ph); dx=dx+.8*ripple
    sh=1+.10*pu*(torch.cos(pv_*3.4+pu*2.2-ph))*(.6+.4*w)
    PC.over(img,PC.warp(PC.X-dx,PC.Y-dy),sh)
# ---------------------------------------------------------------- sky gaps: two cloud decks
med=cv2.medianBlur((base*255).astype(np.uint8),31).astype(np.float32)/255; flat=1-np.clip((np.abs(base-med).max(-1)-.02)/.05,0,1)
sky=(np.maximum(Q((1328,26),(1392,26),(1394,108),(1300,108),(1312,86)),Q((1474,0),(1541,0),(1541,262),(1474,262)))*flat); sky=sky*np.clip((base[...,2]-np.maximum(base[...,0],base[...,1])-.06)/.06,0,1); sky=cv2.GaussianBlur(cv2.erode(sky.astype(np.float32),np.ones((3,3),np.uint8)),(0,0),1.4)
def tile(w,h,seed,sx,sy):
    r=np.random.RandomState(seed); f=np.zeros((h,w),np.float32)
    for o,a in ((1,1),(2,.5),(4,.27),(8,.13)):
        n=np.tile(r.randn(h,w).astype(np.float32),(1,3)); n=cv2.GaussianBlur(n,(0,0),sigmaX=sx/o,sigmaY=sy/o,borderType=cv2.BORDER_REFLECT)[:,w:2*w]; f+=a*n/n.std()
    return f/f.std()
skx0,skx1,sky1=1290,1550,300; skm=T(sky[:sky1,skx0:skx1])
C1=T(tile(508,sky1,3,60,17)); C2=T(tile(762,sky1,8,38,11))
def clouds(img,t):
    d=0
    for C,a,e,col in ((C1,.75,.15,(.055,.042,.088)),(C2,.6,.55,(.105,.052,.07))):
        w=C.shape[1]; o=(t/N*w); i=int(o); f=o-i; ix=(torch.arange(skx0,skx1,device=dev)-i)%w; s=C[:,ix]*(1-f)+C[:,(ix-1)%w]*f
        m=torch.sigmoid((s-e)*3.2)*a*skm; img[:,:sky1,skx0:skx1]+=m[None]*T(col)[:,None,None]
# ---------------------------------------------------------------- fans
FAN=[(1533.5,386,10.5,52,22,0.),(1533,546,11.5,60,-19,1.1),(877,66,8,54,25,2.),(875.5,214,8.5,74,-21,.4)]
FA=[]
for cx,cy,rx,ry,n,p in FAN:
    x0,x1,y0,y1=int(cx-rx-2),int(cx+rx+3),max(0,int(cy-ry-2)),int(cy+ry+3); u=(xx[y0:y1,x0:x1]-cx)/rx; v=(yy[y0:y1,x0:x1]-cy)/ry; r=np.hypot(u,v)
    FA.append((x0,x1,y0,y1,T(np.arctan2(v,u)),T(np.clip((.97-r)*9,0,1)*np.clip((r-.12)*8,0,1)),n,p))
def fans(img,t):
    for x0,x1,y0,y1,an,m,n,p in FA:
        b=.5+.5*torch.cos(3*an-TAU*3*n*t/N+p); b=b*b*(3-2*b); img[:,y0:y1,x0:x1]*=1+m*(.20-.48*b)
# ---------------------------------------------------------------- curtain + TV
cw=T((Q((2176,640),(2306,640),(2306,738),(2176,738))*np.clip((lum-.45)/.15,0,1))[640:738,2170:2310]); cx_=torch.arange(2170,2310,device=dev)+0.
tv=T(cv2.GaussianBlur((Q((1219,768),(1252,768),(1252,803),(1219,803))*np.clip((lum-.10)/.08,0,1)).astype(np.float32),(0,0),1.0)[755:815,1205:1265])
def rooms(img,t):
    o=6*math.sin(TAU*8*t/N)+3.5*math.sin(TAU*16*t/N+1.3); s=0
    for c,w,a in ((2203,9,.26),(2222,6,.14),(2282,11,.24),(2262,6,.12)): s=s+a*torch.exp(-((cx_-c-o*(1 if c<2240 else -.7))/w)**2)
    img[:,640:738,2170:2310]*=1-cw*s[None,:]
    v=.5+.2*math.sin(TAU*37*t/N)+.16*math.sin(TAU*61*t/N+2)+.12*math.sin(TAU*23*t/N+4)
    img[:,755:815,1205:1265]+=tv*T((.04,.10,.2))[:,None,None]*v
# ---------------------------------------------------------------- dust + moths
DU=[]
for (cx,cy,sx,sy,n) in ((1005,520,40,34,5),(1975,520,34,26,4),(1905,580,34,22,3),(742,760,34,24,3),(1668,600,60,50,3)):
    for _ in range(n): DU.append((cx+rs.randn()*sx*.7,cy+rs.randn()*sy*.7,rs.uniform(14,34),rs.uniform(10,24),rs.randint(1,4),rs.randint(1,4),rs.rand()*TAU,rs.rand()*TAU,rs.uniform(1.,2.1),rs.uniform(.1,.24)))
def dust(img,t,G):
    for cx,cy,ax,ay,a,b,p,q,r,o in DU:
        x=cx+ax*math.sin(TAU*a*t/N+p); y=cy+ay*math.sin(TAU*b*t/N+q)-4*math.sin(TAU*5*t/N+p); xi,yi=int(x)-8,int(y)-8
        Y,X=torch.meshgrid(torch.arange(17,device=dev)+yi-y,torch.arange(17,device=dev)+xi-x,indexing='ij'); g=torch.exp(-(X*X+Y*Y)/(2*r*r))
        o2=o*(.55+.45*math.sin(TAU*(a+3)*t/N+q)); img[:,yi:yi+17,xi:xi+17]+=g*o2*(LMt[:,min(479,int(y)//2),min(1319,int(x)//2)]*1.1+.05)[:,None,None]
def moth(img,t,c,R,cyc,ph,size):
    def pos(t):
        a=TAU*t/N; return (c[0]+R[0]*(.6*math.sin(cyc*a+ph)+.3*math.sin((cyc*2+3)*a+ph*2)+.14*math.sin(41*a+1)),c[1]+R[1]*(.6*math.cos((cyc+1)*a+ph)+.28*math.sin((cyc*2+1)*a+2)+.16*math.sin(53*a)))
    x,y=pos(t); q=TAU*t/N; an=-math.pi/2+.75*math.sin(5*q+ph)+.45*math.sin(11*q+2*ph)+.2*math.sin(23*q); xi,yi=int(x)-14,int(y)-14
    Y,X=torch.meshgrid(torch.arange(29,device=dev)+yi-y,torch.arange(29,device=dev)+xi-x,indexing='ij'); cu,s=math.cos(an),math.sin(an); U=cu*X+s*Y; V=-s*X+cu*Y
    A=0
    for k in range(4):   # sub-frame samples = motion blur of the wing beat (~7 Hz)
        f=.30+.70*abs(math.sin(TAU*(222*(t+k/4)/N)+ph)); A=A+sum(torch.sigmoid(3.0*(1-((U+.30*V.abs()-.02*size)/(.34*size))**2-((V-sg*.44*size*f)/(.50*size*f))**2)) for sg in (-1,1)).clamp(0,1)
    A=(A/4).clamp(0,1)*.72; B=torch.sigmoid(4*(1-(U/(.5*size))**2-(V/(.13*size))**2)); A=torch.maximum(A,B*.9)
    col=T((.95,.50,.24))*(.16+1.5*LMt[:,int(y)//2,int(x)//2].mean()).clamp(max=1); v=img[:,yi:yi+29,xi:xi+29]; v.mul_(1-A).add_(A*col[:,None,None])
# ---------------------------------------------------------------- steam
_k=torch.exp(-(torch.arange(5,device=dev)-2.)**2/(2*.9**2)); _k=_k/_k.sum(); KB=(_k[:,None]*_k[None])[None,None]
class Bil:      # three noise tiles scrolling up at slightly different speeds
    def __init__(s):
        s.h,s.w=640,704; s.T=[]
        for sd,sx,c in ((31,26,17),(32,24,16),(33,19,18)):
            r=np.random.RandomState(sd); f=0
            for o,a in ((1,1),(2,.55),(4,.3)):
                n=np.tile(r.randn(s.h,s.w).astype(np.float32),(3,3)); n=cv2.GaussianBlur(n,(0,0),sigmaX=sx/o,sigmaY=sx*1.25/o)[s.h:2*s.h,s.w:2*s.w]; f=f+a*n/n.std()
            s.T.append((T(f/f.std()),c))
    def at(s,t,y0,y1,x0,x1):
        o=[]
        for P,c in s.T:
            q=t/N*c*s.h; i=int(q); f=q-i; P=P[:,(torch.arange(x0,x1,device=dev))%s.w]; y=torch.arange(y0,y1,device=dev)+i; o.append(P[y%s.h]*(1-f)+P[(y+1)%s.h]*f)
        return o
BT=Bil()
class Steam:
    def __init__(s,f,x,yb,sc,gain,shift,back,flip=False,occ=None,soft_=1.,fade=None,pastel=.3,tint=(1,1,1),bl_=0.,gam=1.5,top=.95,lean=None,wid=None,dens=None,lim=None,lum=.62,er=None,brk=None):
        s.lum=lum; s.brk=brk
        s.gam=gam; s.top=top
        s.tint=T(tint)[:,None,None]; s.bl=bl_
        a=np.load(f,mmap_mode='r'); s.n=a.shape[0]; s.a=torch.tensor(np.array(a),device=dev); s.flip=flip; s.sh=shift; s.gain=gain; s.back=back; s.pastel=pastel
        h,w=int(a.shape[2]*sc),int(a.shape[3]*sc); s.h,s.w=h,w; s.x0,s.y0=int(x-w/2),int(yb-h); s.soft=soft_; ex=0
        if lean is not None: ex=260
        s.cx0,s.cx1=max(0,s.x0-ex//3),min(W,s.x0+w+ex); s.cy0,s.cy1=max(0,s.y0),min(H,s.y0+h)
        s.cx0-=s.cx0%2; s.cy0-=s.cy0%2; Y,X=np.mgrid[s.cy0:s.cy1,s.cx0:s.cx1].astype(np.float32); v=(Y-s.y0)/h; hp=np.clip((yb-Y)/h,0,1)
        ln=lean(hp) if lean is not None else 0*hp; wd=wid(hp) if wid is not None else 1+0*hp; u=(X-ln-x)/(w*wd)+.5
        s.gr=torch.stack([T(u*2-1),T(v*2-1)],-1)[None]; s.dens=T(dens(hp)) if dens is not None else 1.
        m=np.clip(u/.12,0,1)*np.clip((1-u)/.12,0,1)*np.clip(v/.28,0,1)*np.clip((1-v)/.05,0,1); m=m*m*(3-2*m)
        if fade is not None: m=m*fade(X,Y)
        if lim is not None: m=m*np.clip((X-lim[0])/(lim[1]-lim[0]),0,1)
        if occ is not None: m=m*(1-occ[s.cy0:s.cy1,s.cx0:s.cx1])
        s.m=T(m); d=26; s.er=T(er[2]*np.clip((er[1]-Y)/(er[1]-er[0]),0,1.3)**2) if er else 0.
        pad=F.pad(LMt[None],(60,60,60,60),mode='replicate')[0]
        cr=lambda dx,dy: F.interpolate(pad[None,:,60+(s.cy0+dy)//2:60+(s.cy0+dy)//2+(s.cy1-s.cy0+1)//2,60+(s.cx0+dx)//2:60+(s.cx0+dx)//2+(s.cx1-s.cx0+1)//2],size=(s.cy1-s.cy0,s.cx1-s.cx0),mode='bilinear')[0]
        s.Ll,s.Lr,s.Lb=cr(-70,0),cr(70,0),cr(0,70)
    def draw(s,img,t,G):
        k=(t/2+s.sh)%s.n; i=int(k); f=k-i; p=s.a[i].float()*(1-f)+s.a[(i+1)%s.n].float()*f
        if s.flip: p=p.flip(2)[[0,2,1,3]]
        if s.bl: p=F.conv2d(F.pad(p[:,None],(2,2,2,2),mode='replicate'),KB)[:,0]
        gr=s.gr; tx=1.
        if s.brk is not None:      # fine billows riding up with the steam: no smooth slabs or domes (whole tiles per loop = seamless)
            wb,amp,cut=s.brk; n1,n2,n3=BT.at(t,s.cy0,s.cy1,s.cx0,s.cx1); gr=gr+torch.stack([n1*amp*wb*2/s.w,n2*amp*wb*2/s.h],-1)[None]
            tx=1-wb*cut*torch.sigmoid((n3+.25*n1-.05)*3.2)
        p=F.grid_sample(p[None],gr,mode='bicubic',padding_mode='zeros',align_corners=False)[0].clamp(min=0)
        tau=p[0]*s.gain*s.dens*tx; tau=tau*(1-torch.exp(-(tau/(s.er+1e-3))**2)) if torch.is_tensor(s.er) else tau ; al=(1-torch.exp(-tau))**s.gam*s.top
        # painted look: gather tones into soft steps, keep edges round
        st=al*4.; q=torch.floor(st); fr=st-q; fr=fr*fr*(3-2*fr); fr=fr*fr*(3-2*fr); al2=(q+fr)/4.; al=al*(1-s.pastel)+al2*s.pastel; s.raw=al; al=al*s.m
        r=1/(p[0]+1e-3); g=G[:,s.cy0:s.cy1,s.cx0:s.cx1]
        R=s.tint*(s.Ll*(p[1]*r)+s.Lr*(p[2]*r)+s.Lb*(p[3]*r)*1.15)*s.lum*g; R=R/(1+.5*(R*T((.2126,.7152,.0722))[:,None,None]).sum(0))+T((.010,.010,.016))[:,None,None]; s.last=al
        v=img[:,s.cy0:s.cy1,s.cx0:s.cx1]; v.mul_(1-al*s.back).add_(R*al*s.soft)
potm=np.zeros((H,W),np.float32); pe=1-np.clip(((937+949)/2+6.5*np.sqrt(np.clip(1-((xx-1664)/64)**2,0,1))-yy)/2+.5,0,1); potm=pe

stack=np.maximum(Q((1336,960),(1336,884),(1340,852),(1369,852),(1370,822),(1374,816),(1401,817),(1403,832),(1440,825),(1440,960)),(xx>1432).astype(np.float32)); stack=cv2.GaussianBlur(stack,(0,0),.7)
