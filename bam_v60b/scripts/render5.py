import sys; sys.path.insert(0,'scripts'); from geo import *; from strg import *
import torch, torch.nn.functional as F, pickle, subprocess, os, math
dev='cuda'; N=3808; FPS=60; TAU=2*math.pi
D=pickle.load(open('tmp/layers.pkl','rb')); I=D['I'][...,::-1].copy(); base=D['base'][...,::-1].copy(); L=D['L']
lin=lambda a: np.where(a<=.04045,a/12.92,((a+.055)/1.055)**2.4).astype(np.float32)
def tol(a): return torch.where(a<=.0031308,a*12.92,1.055*a.clamp(min=1e-6)**(1/2.4)-.055)
T=lambda a: torch.tensor(np.ascontiguousarray(a),dtype=torch.float32,device=dev)
Il=lin(I); Bl=lin(base); lum=Il@np.array([.2126,.7152,.0722],np.float32)
yy,xx=np.mgrid[0:H,0:W].astype(np.float32)
rs=np.random.RandomState(56)
def osc(t,terms): return sum(a*math.sin(TAU*c*t/N+p) for a,c,p in terms)      # c = whole cycles per loop
# ---------------------------------------------------------------- lights
LT=[]  # name, source mask, spread(px), amp = +-share of the brightness you see, terms, hum
def soft(th,w=.12): return np.clip((lum-th)/w,0,1)
_gold=[0.]
def add(name,m,spread,amp,main,hum=0.,ph=None):
    _gold[0]=(_gold[0]+.61803)%1; p=(_gold[0] if ph is None else ph)*TAU; q=rs.rand(2)*TAU
    LT.append((name,m.astype(np.float32),spread,amp,[(.80,main,p),(.16,{16:8,8:4,4:8}[main],q[0]),(.10,3,q[1])],hum))
Q=lambda *p: pm(poly(*p))
add('nogari',Q((529,202),(784,202),(784,446),(529,446)),95,.19,8,ph=.00)
add('jamkkan',Q((966,42),(1096,42),(1096,312),(966,312)),90,.18,8,ph=.30)
add('bammudae',Q((1578,46),(1768,46),(1768,390),(1578,390)),115,.19,8,ph=.62)
add('bamframe',(Q((1538,0),(1800,0),(1800,435),(1538,435))-Q((1556,0),(1786,0),(1786,412),(1556,412))).clip(0)*soft(.25),60,.17,8,ph=.80)
add('golbaengi',Q((905,715),(955,715),(955,852),(905,852)),45,.18,8,ph=.45)
for i,(a,b) in enumerate([(1856,1911),(1911,1972),(1972,2030),(2030,2088)]):
    add('hof%d'%i,Q((a,44),(b,44),(b,118),(a,118))*soft(.35),40,.22,[8,16,8,8][i],ph=[.1,.35,.55,.8][i])
add('hofstrip',Q((1795,160),(2160,160),(2160,180),(1795,180))*soft(.3),40,.18,8)
add('hopeu',Q((380,548),(476,600),(476,656),(380,644))*soft(.2),34,.20,8)
add('tubes',Q((372,500),(560,600),(560,645),(372,560))*soft(.35),60,.20,8,ph=.2)
neon=Q((860,400),(912,440),(912,610),(860,570))*np.clip((Il[...,2]+Il[...,0]-.35)/.2,0,1); add('neon',neon,52,.24,8,.012,ph=.7)
add('neonframe',Q((845,340),(935,430),(935,690),(845,600))*soft(.42)*(1-neon),42,.17,8,ph=.78)
for i,(x0,y0,x1,y1) in enumerate([(2245,140,2318,225),(2318,95,2376,185),(2380,48,2446,155),(2446,0,2506,92),(2506,0,2570,60)]):
    add('uri%d'%i,Q((x0,y0),(x1,y0),(x1,y1),(x0,y1))*soft(.4)*((yy-(xx-2180)*-.62-390)<0),38,.22,[8,16,8,8,16][i],.006)
_rb=np.random.RandomState(59)
for i,(x,y,r) in enumerate(BULBS):
    d=np.hypot(xx-x,yy-y); m=np.clip(r+.5-d,0,1)
    for (x2,y2,r2) in BULBS[max(0,i-1):i]: m=m*(1-np.clip(r2+.5-np.hypot(xx-x2,yy-y2),0,1)) if i>13 else m
    add('b%d'%i,m,26,_rb.uniform(.31,.38),[8,8,16,8][_rb.randint(4)],ph=_rb.rand())      # own phase from a random draw: no chase
for i,(x,y,r) in enumerate(GLOBES): add('g%d'%i,np.clip(r+.5-np.hypot(xx-x,yy-y),0,1),80,.22,[8,8,16][i],ph=[.15,.6,.4][i])
add('street',Q((985,455),(1035,462),(1038,500),(985,490))*soft(.4),85,.26,8,ph=.9)
for i,(x,y) in enumerate([(1990,468),(1935,519),(1880,559),(1833,591),(1788,622)]): add('pend%d'%i,np.clip(2.2*np.exp(-((xx-x)**2/20**2+(yy-y)**2/11**2)/2),0,1)*soft(.14),62,.31,[8,16,8,8,16][i],ph=[.1,.75,.45,.9,.25][i])
add('ball',np.clip(18-np.hypot(xx-742,yy-714),0,1),75,.26,8,ph=.35)
add('lamp2',Q((675,680),(750,680),(750,702),(675,702))*soft(.4)*(np.hypot(xx-742,yy-714)>18),50,.15,16)
add('fluo',Q((505,130),(560,160),(560,192),(505,192))*soft(.35),55,.10,16)          # the one old tube
for i,b in enumerate(BLB): add('sb%d'%i,bulb_mask(b)*(yy>b['sy'][1]),58,[.33,.36,.31,.37,.34,.32][i],[8,16,8,8,16,8][i],ph=[.05,.5,.72,.33,.9,.18][i])
add('lsign',Q((506,835),(534,845),(534,960),(506,960))*soft(.3),50,.17,8)
add('pinksign',Q((1333,400),(1422,400),(1422,688),(1333,688)),65,.20,8,ph=.52)
add('strip',Q((1192,445),(1238,445),(1238,690),(1192,690))*soft(.35),55,.22,8,ph=.05)
add('redl',Q((1140,382),(1166,382),(1194,440),(1166,458))*soft(.30),45,.22,8,ph=.4)
add('chim',Q((1333,702),(1436,702),(1436,800),(1333,800))*soft(.4),52,.20,8,ph=.78)
add('box',Q((1460,808),(1612,808),(1612,900),(1460,900))*soft(.45),75,.16,8,ph=.28)
add('upwin',Q((2172,640),(2308,640),(2308,745),(2172,745))*soft(.4),60,.16,8,ph=.1)
for i,(x0,x1,a,c,ph) in enumerate([(2400,2460,.24,8,.0),(2476,2513,.26,16,.3),(2515,2553,.22,8,.55),(2554,2586,.27,8,.85),(2598,2640,.24,16,.7)]): add('rw%d'%i,Q((x0,690),(x1,690),(x1,960),(x0,960))*soft(.22),34,a,c,ph=ph)
for i,(x0,x1,a,c,ph) in enumerate([(1706,1734,.24,8,.6),(1736,1754,.22,16,.2),(1770,1798,.25,8,.95)]): add('mw%d'%i,Q((x0,790),(x1,790),(x1,935),(x0,935))*soft(.2),28,a,c,ph=ph)
for i,(x0,y0,x1,y1) in enumerate([(1228,825,1252,872),(1262,822,1280,846),(1134,868,1166,942),(1160,840,1190,930),(1228,772,1262,800)]): add('far%d'%i,Q((x0,y0),(x1,y0),(x1,y1),(x0,y1))*soft(.25),34,.23,[8,8,16,8,16][i])
hs=lambda a: cv2.resize(a,(W//2,H//2),interpolation=cv2.INTER_AREA)
def bl(a,s): return cv2.GaussianBlur(a,(0,0),s)
E=[]; lh=hs(lum); cov=np.zeros((H//2,W//2),np.float32); SRC=[]
for n,m,sp,*_ in LT:
    mh=hs(m); SRC.append(mh*(not n.startswith('sb'))); cov=np.maximum(cov,mh); e=mh*lh; E.append(.55*bl(e,sp/2*.45)+.9*bl(e,sp/2)+1.0*bl(e,sp))
rest=lh*(1-cov); rest=.5*bl(rest,12)+.6*bl(rest,40)
tot=np.sum(E,0)+rest+.012
M=np.stack([np.clip(np.maximum(e/tot,s*.96),0,1) for e,s in zip(E,SRC)])
over=np.maximum(M.sum(0),1); M=M/over
Mt=T(M).reshape(len(LT),-1); names=[l[0] for l in LT]; iF=names.index('fluo')
print('lights',len(LT))
ON=[l for l in os.environ.get('ONLY','').split(',') if l]
def light_d(t):          # brightness you see, 1 = as painted. Sits a little low so the peaks keep their colour
    v=[]
    for i,(n,m,sp,a,tr,h) in enumerate(LT):
        x=osc(t,tr); d=1+a*(x-.22)
        if h: d+=h*(math.sin(TAU*16*t/N)+.6*math.sin(TAU*8*t/N+1))/1.6
        if i==iF:
            q=((t-380)%952)/60.
            if q<2.6: d-=.10*math.sin(math.pi*q/2.6)**2      # old tube sags once, softly - no flicker
        if ON and not any(n.startswith(o) for o in ON): d=1.
        v.append(d)
    return np.array(v,np.float32)
def light_vec(t): return T(light_d(t)**2.2-1)
_w=np.clip((Il[...,0]-Il[...,2])/(Il[...,0]+.02)/.25,0,1)*np.clip((Il[...,0]-Il[...,1]*.98)/(.06*Il[...,0]+.004),0,1); _w=np.maximum(_w*.35,np.clip((lum-.55)/.2,0,1)); _w=_w*(1+.45*np.max([np.clip(r+2-np.hypot(xx-x,yy-y),0,1) for x,y,r in BULBS],0)); _w=cv2.GaussianBlur(_w.astype(np.float32),(0,0),3)
EW=T((.60,1.34,1.80))[:,None,None]; EX=1+(EW-1)*T(_w)[None]          # warm lamps cool down towards orange like a filament; violet neon and blue walls keep their hue
def shade(img,G,ex=None): g=G.clamp(min=.02)**(EX if ex is None else ex); return img*g/(1+(g-1).clamp(min=0)*img.clamp(0,1))
# halos that open and close with their tube: same light, wider when brighter
HG={'neon':(['neon'],1.5,.9),'hof':(['hof0','hof1','hof2','hof3'],.9,1.),'uri':(['uri%d'%i for i in range(5)],.8,1.),'mq':(['b%d'%i for i in range(21)],.32,.9),'pink':(['pinksign'],.22,1.1),'strip':(['strip','redl'],.4,.9),'tub':(['tubes','hopeu'],.45,1.)}
HL=[];HI=[]
for k_,(ns,ga,sc_) in HG.items():
    ix=[names.index(n) for n in ns]; c_=hs(Il*np.max([LT[i][1] for i in ix],0)[...,None]); HI.append(ix); HL.append((T(bl(c_,9*sc_)*ga*.5).permute(2,0,1),T(bl(c_,30*sc_)*ga*1.3).permute(2,0,1),float(np.mean([LT[i][3] for i in ix]))))
def halo(img,t):
    d=light_d(t); o=0
    for ix,(a,b,am) in zip(HI,HL):
        q=float(np.clip((d[ix].mean()-(1-.9*am))/(1.5*am),0,1.3)) if len(ix)<9 else None
        if q is None:       # marquee: halo follows the local bulb, done through G
            q=.5
        o=o+a*.35*q+b*.34*q*q
    img+=F.interpolate(o[None],size=(H,W),mode='bilinear',align_corners=False)[0]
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
BAR=N/32.
GUST=[(2,1.,1.),(7,.62,1.3),(11.5,.9,.9),(17,1.,1.15),(21.5,.6,1.),(26.5,.85,1.2)]   # bar, strength, length
def gust(t):
    f=0
    for b,a,l in GUST:
        for o in (-N,0,N):
            q=(t-b*BAR-o)/60.; u=np.clip(q/(.55*l),0,1); d=np.clip((q-.9*l)/(1.5*l),0,1); f=f+a*(u*u*(3-2*u))*(1-d*d*(3-2*d))
    return f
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
    pp=14+7*np.clip((ln-100)/290,0,1)                                      # wanted swing at mid-span, px at 2640
    WR[k]=dict(n=nrm,cyc=cyc,x=pts[:,0].mean(),ph=rs.rand()*TAU,ln=ln,pp=pp,a=1.)
for k,o in (('w7','w9'),('w8','w9'),('w4','w2'),('w11','w6'),('w10','w6')): WR[k].update({q:WR[o][q] for q in ('cyc','x','ph')})
for k,v in (('w4',9),('w2',13),('w11',10),('w10',10),('w12',10)): WR[k]['pp']=v   # these lie against each other: same gust, same time
_w=np.stack(_w); _w/=_w.sum(0); _f=np.stack(_f)
# strands that enter the orange sign from its left edge stay tied to the still bundle outside it
_X,_Y=np.meshgrid(np.arange(WC.x0,WC.x1),np.arange(WC.y0,WC.y1)); _g=np.clip((_X-1345)/42,0,1); _g=_g*_g*(3-2*_g); _in=np.clip((_Y-440)/12,0,1)*np.clip((565-_Y)/50,0,1)*np.clip((L['w6']['d'][sl]-10)/10,0,1); _in=_in*(_X>1325)*(_X<1430); PIN=1-_in*(1-_g)
_w=_w*PIN
WN=T(np.array([WR[k]['n'] for k in WIRES],np.float32))
def wire_d(k,t):     # (fundamental, second mode) in px
    r=WR[k]; u=t-r['x']/W*270; c=r['cyc']
    g=.55*wind(t,r['x'])+.55*math.sin(TAU*c*u/N+r['ph']); g2=.10*math.sin(TAU*min(c*2,16)*u/N+r['ph']*2.3)
    e=.8+.75*min(1.,gust(u)); return r['a']*g*e,r['a']*g2*e
for k,r in WR.items():
    d=[wire_d(k,t)[0] for t in range(0,N,8)]; r['a']=r['pp']/(max(d)-min(d))
WS1=T(_w*np.sin(np.pi*_f)); WS2=T(_w*np.sin(2*np.pi*_f))
def wires(img,t):
    g=T(np.array([wire_d(k,t) for k in WIRES],np.float32)); D=WS1*g[:,0,None,None]+WS2*g[:,1,None,None]
    dx=(D*WN[:,0,None,None]).sum(0); dy=(D*WN[:,1,None,None]).sum(0); WC.over(img,WC.warp(WC.X-dx,WC.Y-dy))
# v58: real damped pendulums pushed by shared gusts. A gust reaches each lantern a moment after its neighbour, they swing up together,
# then each settles at its own period (sqrt of its length). Solved twice around the loop so the state closes on itself.
def pend(x,delay,per,ze,turb,ph,pp,R):
    n=np.arange(3*N)-delay-x/W*200; F=gust(n%N)+turb*(.6*np.sin(TAU*11*n/N+ph)+.5*np.sin(TAU*18*n/N+2*ph)+.3*np.sin(TAU*5*n/N+3*ph))
    w=TAU/(per*60); th=v=0.; o=np.zeros(3*N)
    for i in range(3*N):
        for _ in range(2): v+=(w*w*(F[i]-th)-2*ze*w*v)*.5; th+=v*.5
        o[i]=th
    o=o[2*N:]; o=o-(o.max()+o.min())/2*.55; return o*math.degrees(math.asin(pp/R))/(o.max()-o.min())
# ---- bulb string: the cord is tied at both ends and swings as one piece; every bulb hangs from its own point on the cord, rides it and lags a little
CC=Crop(L['cord']['a'],Il,pad=34); CS=T(L['cord']['s'][CC.y0:CC.y1,CC.x0:CC.x1]); SH=Crop(L['shade']['a'],Il)
def nrm(a): return a/(a.max()-a.min())
SW1=nrm(pend(1680,0,3.97,.07,.30,.7,10,100))*26; SW2=nrm(pend(1680,40,2.6,.10,.5,2.9,10,100))*3.4
def prof(s_): return np.sin(np.pi*s_)**.8 if not torch.is_tensor(s_) else torch.sin(math.pi*s_.clamp(0,1)).clamp(min=0)**.8
def prof2(s_): return np.sin(2*np.pi*s_) if not torch.is_tensor(s_) else torch.sin(2*math.pi*s_.clamp(0,1))
def cord_d(s_,t): i=int(t)%N; d=SW1[i]*prof(s_)+SW2[i]*prof2(s_); return d,-.010*d*d+.06*d
SB=[]
for i,b in enumerate(BLB):
    x,y=b['at']; a=L['bulb%d'%i]['a']; c=Crop(a,Il,pad=30); gl=np.clip((lum-.22)/.16,0,1)*np.clip((yy-b['sy'][1]+3)/4,0,1); gl=cv2.GaussianBlur(gl.astype(np.float32),(0,0),.6); e=T((Il*a[...,None]*gl[...,None])[c.y0:c.y1,c.x0:c.x1]).permute(2,0,1); c.P=torch.cat([c.P,e[None]],1)
    sa=float(L['cord']['s'][int(round(y)),int(round(x))]); R=b['bot']-y
    SB.append(dict(c=c,at=(x,y),s=sa,th=np.radians(pend(x,[6,9,12,16,11,7][i],3.3*math.sqrt(R/100),[.09,.085,.10,.08,.09,.08][i],.28,[.3,.5,2.4,4.2,1.2,5.6][i],[8,8.5,10,11,10.5,9][i],R)),b=b,li=names.index('sb%d'%i)))
hal=torch.exp(-((torch.arange(161,device=dev)-80.)[:,None]**2+(torch.arange(161,device=dev)-80.)[None]**2)/(2*24.**2))*T((1.,.50,.20))[:,None,None]
def string(img,t,G):
    d=light_d(t)
    for q in SB:
        dx,dy=map(float,cord_d(q["s"],t)); th=-q['th'][int(t)%N]; vx,vy=q['b']['c'][0]-q['at'][0],q['b']['c'][1]-q['at'][1]; x=q['at'][0]+dx+math.cos(th)*vx-math.sin(th)*vy; y=q['at'][1]+dy+math.sin(th)*vx+math.cos(th)*vy; g=float(d[q['li']]); xi,yi=int(x),int(y); fx,fy=x-xi,y-yi
        hh=F.grid_sample(hal[None],F.affine_grid(torch.tensor([[[1.,0,-fx/80],[0,1.,-fy/80]]],device=dev,dtype=torch.float32),(1,3,161,161),align_corners=True),align_corners=True)[0]
        v=img[:,yi-80:yi+81,xi-80:xi+81]; v.add_(hh[:,:v.shape[1],:v.shape[2]]*max(0,g-.62)*.34*(1-v.clamp(0,1)))
    dx,dy=cord_d(CS,t); p=CC.warp(CC.X-dx,CC.Y-dy); CC.over(img,p)
    for q in SB:
        c=q['c']; dx,dy=map(float,cord_d(q["s"],t)); th=-q['th'][int(t)%N]; px,py=q['at']; co,si=math.cos(th),math.sin(th); X=c.X-px-dx; Y=c.Y-py-dy
        p=c.warp(px+co*X+si*Y,py-si*X+co*Y); g=torch.tensor(float(d[q['li']])**2.2,device=dev)**EW; e=p[4:7]; k=p[:3]-e+e*g/(1+(g-1).clamp(min=0)*e); v=img[:,c.y0:c.y1,c.x0:c.x1]; v.mul_(1-p[3:4]).add_(k.clamp(min=0))
    g=G[:,SH.y0:SH.y1,SH.x0:SH.x1]; SH.over(img,shade(SH.P[0],torch.cat([g.expand(3,-1,-1),torch.ones_like(g)]) if False else g.expand(3,-1,-1)) if False else torch.cat([shade(SH.P[0,:3],g,EX[:,SH.y0:SH.y1,SH.x0:SH.x1]),SH.P[0,3:]]))
PC=Crop(L['paper']['a'],lin(L['paper']['c'][...,::-1]),pad=12)
pu=((PC.Y-745)/215).clamp(0,1); pv_=((PC.X-2131)/190).clamp(0,1)
def paper(img,t):  # taped along the top edge; one bending sheet, lower right corner lifts most
    w=wind(t,2230); r=pu**2*(.45+.55*pv_); ph=TAU*16*t/N
    e=1+.5*min(1.,gust(t-60)); dx=r*e*(5.2*w+1.6*math.sin(ph+.5)); dy=-r*e*(2.4*w+1.2*math.sin(ph-.6))-pu**2*pv_*1.2*math.sin(TAU*8*t/N+1)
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
