import sys; sys.path.insert(0,'scripts'); from geo2 import *
import json,torch,torch.nn.functional as F,pickle,subprocess,os,math
R1=open('../loop_v59b_1/scripts/render1b.py',encoding='utf8').read(); cut=lambda a,b: R1[R1.index(a):R1.index(b)]
dev='cuda'; N=3808; FPS=60; TAU=2*math.pi
D=pickle.load(open('tmp/layers.pkl','rb')); I=D['I'][...,::-1].copy(); base=D['base'][...,::-1].copy(); QW=D['Q']; SKY=D['SK'].copy()
exec(cut("lin=lambda a","z=np.load"))
Il=lin(I); Bl=lin(base); lum=Il@LW; blum=base@LW; rs=np.random.RandomState(61)
exec(cut("def osc(","LT=[]")); LT=[]; exec(cut("def soft(","add('no8',"))
# ---- lamps
for i,(a,c) in enumerate([(262,306),(306,339),(339,377),(377,420)]): add('ep%d'%i,Q((a,8),(c,8),(c,64),(a,64))*soft(.22,.2),44,.2,8)
add('cheong',Q((624,97),(724,97),(724,285),(624,285)),110,.19,8); add('chband',Q((620,74),(730,74),(730,97),(620,97))*soft(.03),24,.12,8)
add('gwa',Q((1666,94),(1780,94),(1780,322),(1666,322)),120,.19,8); add('gwaband',(Q((1655,64),(1794,64),(1794,334),(1655,334))-Q((1666,94),(1780,94),(1780,322),(1666,322))).clip(0)*soft(.04),26,.12,8)
add('inswae',Q((1595,170),(1635,170),(1635,336),(1595,336)),50,.18,8); add('bantu',Q((844,400),(894,400),(894,522),(844,522))*soft(.10),36,.2,8); add('cheol',Q((933,408),(978,408),(978,488),(933,488)),46,.18,8)
add('jebon',Q((617,574),(664,574),(664,692),(617,692))*soft(.12),50,.19,8); add('h24',Q((700,578),(740,578),(740,630),(700,630))*soft(.05),24,.2,8)
add('bigA',Q((1574,-2),(1652,-2),(1652,160),(1574,160))*soft(.30),90,.18,8); add('bigB',Q((1316,94),(1365,94),(1365,322),(1316,322))*soft(.35),70,.18,8); add('bigB2',Q((1250,24),(1362,24),(1362,96),(1250,96))*soft(.32),50,.18,8)
add('bigC',Q((1168,343),(1263,343),(1263,410),(1168,410))*soft(.35),60,.18,8); add('bigC2',Q((1288,344),(1306,344),(1306,404),(1288,404))*soft(.35),24,.18,8)
add('bigD',Q((1324,345),(1388,345),(1388,512),(1324,512))*soft(.30),70,.18,8); add('bigE',Q((1197,428),(1244,428),(1244,558),(1197,558))*soft(.32),60,.18,8); add('bigF',Q((1398,392),(1438,392),(1438,478),(1398,478))*soft(.30),46,.18,8)
add('winA',Q((1376,-2),(1462,-2),(1462,70),(1376,155))*soft(.10),50,.18,8); add('winB',Q((1468,-2),(1528,-2),(1528,72),(1468,72))*soft(.10),46,.18,8); add('winC',Q((1376,215),(1462,155),(1462,268),(1376,336))*soft(.10),50,.18,8); add('winD',Q((1468,156),(1530,156),(1530,282),(1468,282))*soft(.10),46,.18,8)
add('winL',Q((718,334),(772,334),(772,430),(718,430))*soft(.15),30,.18,8); add('tube',Q((-2,222),(128,268),(128,284),(-2,240))*soft(.25),44,.18,8)
jb=Q((617,574),(664,574),(664,692),(617,692)); add('door',Q((602,538),(694,548),(694,748),(602,748))*soft(.16)*(1-jb),60,.18,8)
WIN=Q((1984,492),(2262,447),(2266,742),(1984,730)); add('shop',WIN*soft(.06,.10),95,.18,8); add('shopedge',Q((1962,490),(1984,490),(1982,742),(1962,742))*soft(.2),50,.18,8); add('edgeL',Q((1855,555),(1872,555),(1872,770),(1855,770))*soft(.2),40,.18,8)
fm=((lum>.50)&(xx>895)&(xx<1175)&(yy>428)&(yy<712)).astype(np.uint8)*(Q((930,400),(982,400),(982,494),(930,494))<.5); fm=cv2.morphologyEx(fm,cv2.MORPH_OPEN,np.ones((2,2),np.uint8)); n,lb,sta,_=cv2.connectedComponentsWithStats(fm)
fars=sorted([i for i in range(1,n) if sta[i,4]>30],key=lambda i:-sta[i,4])[:36]
for j,i in enumerate(fars): add('far%d'%j,np.clip(cv2.GaussianBlur((lb==i).astype(np.float32),(0,0),1.2)*1.6,0,1),34 if sta[i,4]>1200 else 20,rs.uniform(.20,.28),[8,8,16,8][j%4],big=(j*.618%1)*TAU)
occ=np.max([l[1] for l in LT],0); warm=np.clip((I[...,0]-I[...,2]*1.03-.02)/.10,0,1)*np.clip((lum-.030)/.06,0,1)*(1-np.clip(occ*1.5,0,1))*(1-SKY)
road=Q((985,690),(1085,690),(1330,830),(1640,960),(700,960),(890,800)); rd_=np.clip((lum-.028)/.05,0,1)*(1-np.clip(occ*1.5,0,1))*road
cone=Q((1818,-2),(1870,-2),(1960,90),(2012,250),(1818,320)); shut=Q((385,470),(600,470),(600,860),(385,860)); pan=Q((1440,318),(1578,318),(1578,500),(1440,500))
eave=Q((1780,470),(2400,345),(2400,405),(1780,492)); loc=np.max([cone,shut,pan,eave],0)
for nm,m in (('cone',cone),('shut',shut),('pan',pan),('eave',eave)): add(nm,m*np.clip((lum-.03)/.06,0,1)*(1-np.clip(occ*1.5,0,1)),40,.14,8)
for i,(a,c) in enumerate([(0,300),(300,620),(620,900),(900,1140),(1140,1330),(1330,1640),(1640,1850),(1850,2290),(2290,2640)]):
    w=np.clip((xx-a)/40+.5,0,1)*np.clip((c-xx)/40+.5,0,1); add('sun%d'%i,warm*w*(1-road)*(1-loc),46,.13,16)
for i,(a,c) in enumerate([(660,750),(750,830),(830,960)]): add('road%d'%i,rd_*np.clip((yy-a)/30+.5,0,1)*np.clip((c-yy)/30+.5,0,1),55,.15,16)
exec(cut("hs=lambda a","def light_d(t):").replace("Q((1296,24),(1480,24),(1480,440),(1296,440))","0*SKY").replace("names.index('jebon')","names.index('bantu')"))
_w0=np.clip((Il[...,0]-Il[...,2])/(Il[...,0]+.02)/.25,0,1)*np.clip((Il[...,0]-Il[...,1]*.98)/(.06*Il[...,0]+.004),0,1); _w0=np.maximum(_w0*.35,np.clip((lum-.34)/.24,0,1))*(1-SKY); _w0=cv2.GaussianBlur(_w0.astype(np.float32),(0,0),3)
exec(cut("EW=T(","HG={")); HDAY=T((1-day).astype(np.float32)); glow=Il*np.clip((lum-.12)/.3,0,1)[...,None]; gh=hs(glow)
exec(cut("BAR=N/32.","# ---------------------------------------------------------------- wires"))
# ---- wires
w_=cut("_a=D['WA']","# ---------------------------------------------------------------- awning")
i0=w_.index("for k_,v_ in (("); i1=w_.index("_w=np.stack(_w)")
w_=w_[:i0]+"for a,b,al in (('L3','L2',4),('L4','L2',6),('L5','L4',3),('L7','L6',8),('L8','L6',3),('L9','L7',5),('R1b','R1',2),('R7','R6',6),('R10','R9',4),('R3','R2',4),('R5','R3',6),('L18','L17',5),('L19','L17',9),('L15','L14',6),('L16','L14',10),('H3','H2',8),('D1','U1',0),('T2','T1',6),('W2','W1',5)): WR[a]['d']=np.roll(WR[b]['d'],al)     # strands lying on each other ride together\n"+w_[i1:]
w_=w_.replace("heavy=k in('H','I')","heavy=k in('H2','T1')").replace("pad=22","pad=26")
j0=w_.index("if h_==k or (k,h_) in"); j1=w_.index("continue",j0); w_=w_[:j0]+"if h_==k or h_ in('L14','L15','L16','L17','L18','L19','R9','R10','R11') or (k,h_) in (('L3','L2'),('L4','L2'),('R1','R1b'),('R1b','R1'),('W2','W1'),('T2','T1'),('L12','L10'),('H2','H3'),('L10','L12'),('U1','H3')): "+w_[j1:]
w_=w_.replace("E=T(ends_(gn))","E=T(ends_(gn))*0+T(ends_(gn))")
exec(w_)
# poles, crossarms and insulator tangles do not move: strands bend into them smoothly
_st=np.zeros((H,W),np.float32)
for p in ((1046,0,1176,27),(1088,24,1132,112),(1148,28,1186,92),(1148,96,1156,124),(1062,194,1118,203),(1206,0,1262,48),(1240,44,1262,130),(1240,118,1270,166),(1262,160,1275,290),(1112,200,1133,420),(1128,0,1149,420),(934,398,962,420),(934,350,962,398),(1084,352,1116,384),(1188,280,1240,345),(977,337,1002,362),(1006,374,1021,462),(905,230,937,400)): _st=np.maximum(_st,Q((p[0],p[1]),(p[2],p[1]),(p[2],p[3]),(p[0],p[3])))
STA=T(1-cv2.GaussianBlur(cv2.dilate(_st,np.ones((5,5),np.uint8)),(0,0),5))[WC.y0:WC.y1,WC.x0:WC.x1]
def wires(img,t):
    gn=np.array([wire_d(k,t) for k in KS]); g=T(gn); g2=T([.07*WR[k]['pp']*math.sin(TAU*(17+j%5)*t/N+ph2[j]) for j,k in enumerate(KS)]); E=T(ends_(gn)); d=WS1*g[:,None,None]+WS2*g2[:,None,None]; o=[]
    for c in (0,1): o.append((d*WN[:,c,None,None]+WTt*((1-FT)*E[:,0,c,None,None]+FT*E[:,1,c,None,None])).sum(0)*STA)
    WC.over(img,WC.warp(WC.X-o[0],WC.Y-o[1]))
# ---- sky: three painted strips, one direction, whole laps
z=np.load('tmp/sky.npz'); SY=480; sx0,sx1=616,1280; Sm=T(SKY[:SY,sx0:sx1]); SGt=T(np.repeat(z['G'][:SY,None,::-1],sx1-sx0,1)).permute(2,0,1); DK=[]
for k,ph0 in (('N',640.),('M',985.),('F',874.)): q=z[k]; DK.append((T(np.dstack([q[...,2::-1],q[...,3:]])).permute(2,0,1),ph0))
CX=torch.arange(sx0,sx1,device=dev); STARS=[(1012,44,1.5,5,.3,.80),(888,22,1.2,7,2.1,.62),(1034,128,1.1,6,4.0,.55),(1196,132,1.2,4,5.2,.62),(962,92,1.0,8,1.2,.5)]
SYY,SXX=torch.meshgrid(torch.arange(SY,device=dev)+0.,torch.arange(sx0,sx1,device=dev)+0.,indexing='ij')
def sky(img,t):
    c=SGt.clone(); tr=1.
    for C,x0 in DK:
        P=C.shape[2]; s=t/N*P; i=math.floor(s); f=s-i; a_=C[:,:,(CX-int(x0)-i)%P]*(1-f)+C[:,:,(CX-int(x0)-i-1)%P]*f; c=c*(1-a_[3:])+a_[:3]; tr=tr*(1-a_[3:]*2.2).clamp(min=0)
    for x,y,r,cy,p,a in STARS:
        b=.5+.5*math.sin(TAU*cy*t/N+p); d2=(SXX-x)**2+(SYY-y)**2; c=c+tr*(torch.exp(-d2/(2*r*r))*(.30+.70*b)*a+torch.exp(-d2/(2*(r*3.6)**2))*a*.16*b)*T((.95,.93,1.))[:,None,None]
    c=torch.where(c<=.04045,c/12.92,((c.clamp(min=0)+.055)/1.055)**2.4); v=img[:,:SY,sx0:sx1]; v.mul_(1-Sm).add_(c*Sm)
# ---- awning hems: the cloth hangs from its rod, the free edge rides a travelling wave
FB=cv2.imread('tmp/flapbg.png').astype(np.float32)[...,::-1]/255
class Flap:
    def __init__(s,rod,hem,amp,delay,per,waves,run,tl,tr):
        hx=np.array(hem,float); rx=np.array(rod,float); s.x0,s.x1=int(hx[0,0]),int(math.ceil(hx[-1,0])); X=np.arange(s.x0,s.x1+1); hy=PchipInterpolator(*hx.T)(X); ry=np.interp(X,*rx.T)
        if rx[0,0]>X[0]: k=(rx[1,1]-rx[0,1])/(rx[1,0]-rx[0,0]); ry=np.where(X<rx[0,0],rx[0,1]+(X-rx[0,0])*k,ry)
        s.y0,s.y1=max(0,int(min(ry.min(),hy.min()))-4),int(hy.max())+int(amp)+8; sl=(slice(s.y0,s.y1),slice(s.x0,s.x1+1)); s.sl=sl; s.h,s.w=s.y1-s.y0,s.x1+1-s.x0
        s.I=T(Il[sl]).permute(2,0,1)[None]; s.B=T(lin(FB[sl])).permute(2,0,1); s.Y,s.X=torch.meshgrid(torch.arange(s.h,device=dev)+s.y0+0.,torch.arange(s.w,device=dev)+s.x0+0.,indexing='ij')
        s.hy,s.ry=T(hy)[None],T(ry)[None]; s.v=((s.Y-s.ry)/(s.hy-s.ry)).clamp(0,1.15); e=((s.X-s.x0)/tl).clamp(0,1)*((s.x1-s.X)/tr).clamp(0,1); s.e=e*e*(3-2*e); s.amp=amp; s.d=resp((s.x0+s.x1)/2,delay,per,.13,.5,delay); s.wv,s.run=waves,run; s.ph=((s.X-s.x0)/(s.x1-s.x0))[:1]
    def __call__(s,img,t):
        a=0
        for cyc,nw,k,p in s.wv: a=a+k*torch.sin(TAU*(nw*s.ph-cyc*t/N)+p)
        j=[float(s.d[int(t-s.run*q)%N]) for q in (0,.25,.5,.75,1.)]; q=s.ph*4; i=q.long().clamp(0,3); J=T(j); u=q-i; u=u*u*(3-2*u); sw=J[i]*(1-u)+J[i+1]*u
        dh=s.amp*(1.0*sw+.30*a)*s.e; d=dh*s.v.clamp(max=1)**1.7; sx=.35*dh*s.v.clamp(max=1)**2
        g=torch.stack([(s.X-sx-s.x0)/(s.w-1)*2-1,(s.Y-d-s.y0)/(s.h-1)*2-1],-1)[None]; w=F.grid_sample(s.I,g,mode='bicubic',padding_mode='border',align_corners=True)[0].clamp(0,1)*(1+FSH*s.e*s.v.clamp(max=1)*(torch.cos(TAU*(s.wv[0][1]*s.ph-s.wv[0][0]*t/N)+s.wv[0][3]-.6)*.75+.25*sw))
        he=s.hy+dh; k=((he+1.2-s.Y)/1.6+.5).clamp(0,1); on=((s.Y-s.ry)/6).clamp(0,1)*((torch.maximum(he,s.hy)+4.5-s.Y)/2.5).clamp(0,1)*(s.e>0)*(s.e*8).clamp(0,1); v=img[:,s.sl[0],s.sl[1]]; v.mul_(1-on).add_((w*k+s.B*(1-k))*on)
from flaps2 import FLAPS
FSH=.30
FL_=[Flap(*f) for f in FLAPS]
def flaps(img,t):
    for f in FL_: f(img,t)
# ---- curtains: tied at the sash; above it the cloth only fills a little, below it the tail swings from the sash
class Curt:
    def __init__(s,box,edge,redge,tie,ml,mr,at,ab,delay,per):
        s.x0,s.y0,s.x1,s.y1=box; sl=(slice(s.y0,s.y1),slice(s.x0,s.x1)); s.sl=sl; s.h,s.w=s.y1-s.y0,s.x1-s.x0; Y=np.arange(s.y0,s.y1); L=PchipInterpolator(*np.array(edge,float).T)(Y); R=PchipInterpolator(*np.array(redge,float).T)(Y)
        s.Y,s.X=torch.meshgrid(torch.arange(s.h,device=dev)+s.y0+0.,torch.arange(s.w,device=dev)+s.x0+0.,indexing='ij'); L,R=T(L)[:,None],T(R)[:,None]
        w=((s.X-L+ml)/ml).clamp(0,1)*((R+mr-s.X)/mr).clamp(0,1); w=w*w*(3-2*w); top=edge[0][0]; y=s.Y; tail=((y-tie)/(edge[-1][0]-tie)).clamp(0,1.1)**1.35; up=torch.sin(math.pi*((y-top)/(tie-top)).clamp(0,1)).clamp(min=0)**1.3
        s.wt,s.wu=w*tail*at,w*up*ab; s.tail=((y-tie)/(edge[-1][0]-tie)).clamp(0,1); s.u=((s.X-L)/(R-L)).clamp(0,1); s.d=resp((s.x0+s.x1)/2,delay,per,.11,.45,delay+1); s.d2=resp((s.x0+s.x1)/2,delay+9,per*.8,.16,.5,delay+3)
    def __call__(s,img,t):
        D=T([float(s.d[int(t-q)%N]) for q in (0,9,18,27,36)]); q=s.tail*4; i=q.long().clamp(0,3); u=q-i; D=D[i]*(1-u)+D[i+1]*u
        dx=s.wt*(D+.16*torch.sin(TAU*(1.1*s.u+.6*s.tail-20*t/N)))+s.wu*(float(s.d2[int(t)%N])+.22*torch.sin(TAU*(1.3*s.u+(s.Y-s.y0)/260.-16*t/N)))
        v=img[:,s.sl[0],s.sl[1]]; g=torch.stack([(s.X-dx-s.x0)/(s.w-1)*2-1,(s.Y-s.y0)/(s.h-1)*2-1],-1)[None]; v.copy_(F.grid_sample(v[None].clone(),g,mode='bicubic',padding_mode='border',align_corners=True)[0].clamp(0,1))
CR=[Curt((2340,325,2540,960),[(325,2386),(420,2405),(520,2420),(635,2432),(735,2446),(745,2445),(810,2432),(885,2420),(960,2409)],[(325,2445),(735,2488),(960,2496)],738,44,26,15.,9.,3,3.1),
    Curt((1735,480,1850,880),[(480,1757),(560,1768),(640,1780),(712,1788),(760,1783),(830,1773),(875,1769)],[(480,1812),(712,1806),(875,1816)],713,12,10,5.,3.,14,2.5)]
def curtains(img,t):
    for c in CR: c(img,t)
# ---- dust in the shop light
_wm=WIN*(1-Q((2106,480),(2116,480),(2116,700),(2106,700)))*(1-Q((2098,670),(2130,670),(2130,735),(2098,735))); _wm=cv2.GaussianBlur(cv2.erode(_wm,np.ones((7,7),np.uint8)),(0,0),2.5); WMk=T(_wm); DU=[]; rd2=np.random.RandomState(5)
for i in range(22): DU.append((rd2.uniform(2000,2250),rd2.uniform(0,1),rd2.uniform(1.3,3.0),rd2.randint(1,3),rd2.uniform(8,26),rd2.randint(2,6),rd2.uniform(0,TAU),rd2.uniform(.10,.26),rd2.randint(4,9)))
def dust(img,t):
    for x,p,r,lap,ax,cx_,ph,a,cb in DU:
        u=(p-lap*t/N)%1.; y=430+330*u+7*math.sin(TAU*(cx_+3)*t/N+ph); X=x+ax*math.sin(TAU*cx_*t/N+ph)+6*math.sin(TAU*(cx_*2+1)*t/N+2*ph); f=math.sin(math.pi*u)**.6*(.6+.4*math.sin(TAU*cb*t/N+ph)); n=int(r*4)+2; xi,yi=int(X)-n,int(y)-n; sl=(slice(yi,yi+2*n+1),slice(xi,xi+2*n+1))
        Y_,X__=torch.meshgrid(torch.arange(2*n+1,device=dev)+yi-y,torch.arange(2*n+1,device=dev)+xi-X,indexing='ij'); m=torch.sigmoid((r-torch.hypot(X__,Y_))*2.2)*a*f*WMk[sl]; v=img[:,sl[0],sl[1]]; v.mul_(1-m).add_(m*T((1.,.82,.58))[:,None,None])
# ---- air at the end of the alley
h_=cut("vx,vy=1286,622","# ---------------------------------------------------------------- moths")
h_=h_.replace("vx,vy=1286,622; hx0,hx1,hy0,hy1=1120,1500,440,790","vx,vy=1018,668; hx0,hx1,hy0,hy1=880,1170,500,790").replace("hm*=1-np.clip((xx[hy0:hy1,hx0:hx1]-1476)/8,0,1); hm*=np.clip((xx[hy0:hy1,hx0:hx1]-1128)/30,0,1)","hm*=np.clip((1126-xx[hy0:hy1,hx0:hx1])/16,0,1)*np.clip((xx[hy0:hy1,hx0:hx1]-908)/26,0,1)").replace("(X_/95)**2+((Y_+8)/62)**2","(X_/62)**2+((Y_+10)/48)**2").replace("(X_/165)**2+((Y_-10)/90)**2","(X_/105)**2+((Y_-8)/70)**2")
exec(h_); base_t=T(Bl).permute(2,0,1); exec(cut("g_=torch.Generator","g_=torch.Generator") or R1[R1.index("g_=torch.Generator"):])
