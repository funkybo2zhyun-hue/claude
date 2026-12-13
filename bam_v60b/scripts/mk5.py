s=open('scripts/render.py',encoding='utf8').read()
def cut(a,b,new):
    global s; i=s.index(a); j=s.index(b,i); s=s[:i]+new+s[j:]
def rep(a,b):
    global s; assert s.count(a)==1,(s.count(a),a); s=s.replace(a,b)
rep("from geo import *","from geo import *; from strg import *")
cut("# v58: the post covers","lin(I); Bl=" if False else "Il=lin(I)","")
# ---- lights
cut("LT=[]  #","Q=lambda *p","""LT=[]  # name, source mask, spread(px), amp = +-share of the brightness you see, terms, hum
def soft(th,w=.12): return np.clip((lum-th)/w,0,1)
_gold=[0.]
def add(name,m,spread,amp,main,hum=0.,ph=None):
    _gold[0]=(_gold[0]+.61803)%1; p=(_gold[0] if ph is None else ph)*TAU; q=rs.rand(2)*TAU
    LT.append((name,m.astype(np.float32),spread,amp,[(.80,main,p),(.16,{16:8,8:4,4:8}[main],q[0]),(.10,3,q[1])],hum))
""")
cut("add('nogari'","hs=lambda","""add('nogari',Q((529,202),(784,202),(784,446),(529,446)),95,.19,8,ph=.00)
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
""")
rep("for n,m,sp,*_ in LT:\n    mh=hs(m); SRC.append(mh)","for n,m,sp,*_ in LT:\n    mh=hs(m); SRC.append(mh*(not n.startswith('sb')))")
cut("def light_vec(t):","# coloured light field","""ON=[l for l in os.environ.get('ONLY','').split(',') if l]
def light_d(t):          # brightness you see, 1 = as painted. Sits a little low so the peaks keep their colour
    v=[]
    for i,(n,m,sp,a,tr,h) in enumerate(LT):
        x=osc(t,tr); d=1+a*(x-.22)
        if h: d+=h*(math.sin(TAU*223*t/N)+.6*math.sin(TAU*341*t/N+1))/1.6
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
""")
rep("def light_vec(t): return","def light_vec(t): return")
# ---- wires: clearer gusts
rep("pp=8+4*np.clip((ln-100)/290,0,1)","pp=14+7*np.clip((ln-100)/290,0,1)")
rep("for k in ('w7','w8'): WR[k].update({q:WR['w9'][q] for q in ('cyc','x','ph')})","for k,o in (('w7','w9'),('w8','w9'),('w4','w2'),('w11','w6'),('w10','w6')): WR[k].update({q:WR[o][q] for q in ('cyc','x','ph')})\nfor k,v in (('w4',9),('w2',13),('w11',10),('w10',10),('w12',10)): WR[k]['pp']=v")
rep("    return r['a']*g,r['a']*g2","    e=.8+.75*min(1.,gust(u)); return r['a']*g*e,r['a']*g2*e")
# gust() must exist before the wires are scaled
i=s.index("BAR=N/32."); j=s.index("def pend("); gs=s[i:j]; s=s[:i]+s[j:]; k=s.index("# one wire layer, one"); s=s[:k]+gs+s[k:]
rep("LC={k:Crop(L[k]['a'],lin(L[k]['c'][...,::-1]),pad=26) for k in LAN}\n","")
cut("LP={}","PC=Crop(L['paper']","""# ---- bulb string: the cord is tied at both ends and swings as one piece; every bulb hangs from its own point on the cord, rides it and lags a little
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
""")
rep("; PL=Crop(L['pole']['a'],Il)","")
rep("dx=r*(3.2*w+1.1*math.sin(ph+.5)); dy=-r*(1.6*w+.9*math.sin(ph-.6))","e=1+.5*min(1.,gust(t-60)); dx=r*e*(5.2*w+1.6*math.sin(ph+.5)); dy=-r*e*(2.4*w+1.2*math.sin(ph-.6))")
rep("(.055,.042,.088)","(.055,.042,.088)"); rep("(.105,.052,.07)","(.105,.052,.07)")
open('scripts/render5.py','w',encoding='utf8').write(s)
m=open('scripts/main.py',encoding='utf8').read()
m=m.replace("scripts/render.py","scripts/render5.py").replace("lanm=np.clip(cv2.GaussianBlur(np.max([pm(LAN[k][0]) for k in LAN],0),(0,0),16)*1.25,0,1)","lanm=np.clip(cv2.GaussianBlur(np.max([bulb_mask(b) for b in BLB],0),(0,0),16)*1.25,0,1)")
i=m.index("    for k in LAN: lantern"); j=m.index("    dust(img,t,G)")
m=m[:i]+"""    paper(img,t)
    G=1+(light_vec(t)[None]@Mt).reshape(1,H//2,W//2); G=F.interpolate(G[None],size=(H,W),mode='bilinear',align_corners=False)[0]
    img=shade(img,G); halo(img,t); string(img,t,G)
"""+m[j:]
m=m.replace("out=sys.argv[4]","out=sys.argv[4]")
open('scripts/main5.py','w',encoding='utf8').write(m)
