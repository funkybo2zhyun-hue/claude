D60=pickle.load(open('tmp/layers60.pkl','rb')); R60=D60['R']; b60=D60['base'][...,::-1].copy(); Bl=lin(b60)
exec(open('scripts/sway.py',encoding='utf8').read())
# wires: bend field of v59 kept, drive slow, large, half-time
W60={'L1':11,'L2':16,'L3':10,'L4':15,'L5':14,'L6':20,'L7':15,'L8':12,'L9':12,'L10':20,'L12':14,'L13':17,'L14':8,'L15':8,'L16':6,'L17':9,'L18':9,'L19':10,'R1':14,'R1b':12,'R2':16,'R3':14,'R4':9,'R5':9,'R6':14,'R7':15,'R8':10,'R9':13,'R10':12,'H2':26,'H3':22,'U1':20,'D1':9,'D3':28,'D4':20,'M1':14,'T1':34,'T2':20,'W1':20,'W2':18}
for i,(k,r) in enumerate(WR.items()): r['ph']=((i*.37)%1-.5)*.8; r['slow']=.25+.5*min(1,max(0,(QW[k][1]-110)/230)); r['pp']=W60[k]*float(os.environ.get('WK','1'))
for a,b in (('L3','L2'),('L4','L2'),('L5','L2'),('L7','L6'),('L8','L6'),('L9','L6'),('R1b','R1'),('R7','R6'),('R10','R9'),('R3','R2'),('R5','R2'),('R4','R2'),('L18','L17'),('L19','L17'),('L15','L14'),('L16','L14'),('H3','H2'),('U1','H2'),('D1','H2'),('T2','T1'),('W2','W1'),('L12','L10'),('D4','D3')): WR[a].update({q:WR[b][q] for q in ('slow','ph')}); WR[a]['x']=.5*(WR[a]['x']+WR[b]['x'])
def wire_d(k,t): r=WR[k]; return r['a']*sw(t,r['x'],r['slow'],r['ph'])
for k,r in WR.items(): r['a']=1.; d=[wire_d(k,t) for t in range(0,N,8)]; r['a']=r['pp']/(max(d)-min(d))
def wires(img,t):
    gn=np.array([wire_d(k,t) for k in KS]); g=T(gn); g2=T([.05*wire_d(k,t-60) for k in KS]); E=T(ends_(gn)); d=WS1*g[:,None,None]+WS2*g2[:,None,None]; o=[]
    for c in (0,1): o.append((d*WN[:,c,None,None]+WTt*((1-FT)*E[:,0,c,None,None]+FT*E[:,1,c,None,None])).sum(0)*STA)
    WC.over(img,WC.warp(WC.X-o[0],WC.Y-o[1]))
# awnings: the hem lifts and falls with the wind, one long fold runs along it
def swd(x,slow,ph,lag=0): s=np.array([sw(t,x,slow,ph,lag) for t in range(N)]); return s/np.ptp(s)
_f=[]
for (rod,hem,amp,dl,per,wv,run,tl,tr),am,w2,run2,x,ph in zip(FLAPS,(38,36,17),([(8,1.5,.9,0.),(16,2.6,.25,1.)],[(8,1.7,.9,.5),(16,3.1,.25,2.)],[(8,1.1,.9,1.5),(16,1.9,.2,.3)]),(110,130,50),(240,1850,755),(0.,.3,-.4)):
    f=Flap(rod,hem,am,dl,per,w2,run2,tl,tr); f.d=swd(x,.3,ph); _f.append(f)
FL_[:]=_f
# curtains: own layers, tied at the sash
class Cur(Piece):
    def set(s,edge,redge,tie,at,ab,x,ph):
        Y=np.arange(s.y0,s.y0+s.h); L_,R_=[T(np.interp(Y,*np.array(e,float).T))[:,None] for e in (edge,redge)]; top,bot=edge[0][0],960 if edge[-1][0]>900 else edge[-1][0]
        s.tl=((s.Y-tie)/(bot-tie)).clamp(0,1.1); s.up=torch.sin(math.pi*((s.Y-top)/(tie-top)).clamp(0,1)).clamp(min=0)**1.3; s.u=((s.X-L_)/(R_-L_)).clamp(-.1,1.1); s.at,s.ab=at,ab; s.d=swd(x,.2,ph); s.d2=swd(x,.4,ph+.7); s.top=top; return s
    def draw(s,img,t):
        D=T([float(s.d[int(t-q)%N]) for q in (0,11,22,33,44)]); q=s.tl.clamp(max=1)*4; i=q.long().clamp(0,3); u=q-i; D=D[i]*(1-u)+D[i+1]*u; a=TAU*8*t/N
        f=2.6*s.u+1.4*s.tl-a; g=2.6*s.u+(s.Y-s.top)/170.-a; tl=s.tl**1.3
        dx=tl*s.at*(D+.10*torch.sin(f))+s.up*s.ab*(float(s.d2[int(t)%N])+.28*torch.sin(g)); s.put(img,dx,-tl*s.at*.10*D.abs(),sh=1+.13*tl*torch.cos(f)+.09*s.up*torch.cos(g))
def cpiece(n,pad): q=Cur(R60[n]['a'],lin(R60[n]['c'][...,::-1]),pad=pad); return q
CR[:]=[cpiece('cur1',44).set([(325,2386),(420,2405),(520,2420),(635,2432),(735,2446),(745,2445),(810,2432),(885,2420),(960,2409)],[(325,2445),(735,2488),(960,2496)],738,78,34,2430,.1),
       cpiece('cur2',30).set([(480,1757),(560,1768),(640,1780),(712,1788),(760,1783),(830,1773),(875,1769)],[(480,1812),(712,1806),(875,1816)],713,38,16,1790,-.3)]
def curtains(img,t):
    for c in CR: c.draw(img,t)
# bush behind the tin roof, plastic bag on the pole, two bracket signs, loose poster
BU,BG,JB,H4,PST=piece('bush',24),piece('bag',18),piece('jebon',22),piece('h24',20),piece('post',24)
BH=((512-BU.Y)/120).clamp(0,1.1)**1.3; BM=((BU.X>1290.5)&(BU.Y<531-(BU.X-1300)*.137)).float()
PV=((PST.Y-547)/86).clamp(0,1.1); PU=((PST.X-78)/60).clamp(0,1); GV_=((BG.Y-663)/52).clamp(0,1.1)**1.2
def hang(img,t):
    a=TAU*8*t/N; d=11*sw(t,1360,.2,.1); w=torch.sin((BU.X-1300)*.05+(BU.Y-500)*.04-a); BU.put(img,BH*(d+3.2*w),BH*(.15*abs(d)+2.2*torch.cos((BU.X-1300)*.05-a)),mask=BM)
    JB.swing(img,-math.radians(2.4)*sw(t,640,.3,.2),(612,580)); H4.swing(img,-math.radians(4.2)*sw(t,720,.2,-.4),(698,582))
    g=sw(t,110,.25,0.); r=PV**1.7; w=torch.sin(PV*3.2+PU*1.2-a); e=env(t-60); PST.put(img,r*(8*g+3.5*e*w)*(.75+.25*PU),-r*2.5*(1+g)-PV**2*PU*4*(1+g),sh=1+.16*PV*e*torch.cos(PV*3.2+PU*1.2-a))
EV[:]=[(['winA','winC'],650,1450,.40),(['winL'],1750,2450,.35),(['bigF'],2700,3400,.45),(['door'],150,560,.5)]
LMt=T(.9*bl(gh,14)+1.3*bl(gh,38)+1.5*bl(gh,95)).permute(2,0,1)
def setup_steam():
    global ST,SIGN
    SIGN=np.zeros((H,W),np.float32)
    for x0,y0,x1,y1 in ((600,60,755,306),(1628,56,1806,350),(1588,160,1642,346),(925,396,990,500),(842,396,896,524),(606,562,676,702)): SIGN=np.maximum(SIGN,cv2.GaussianBlur(Q((x0,y0),(x1,y0),(x1,y1),(x0,y1)),(0,0),8))
    p_=open('scripts/paint.py',encoding='utf8').read(); ns=globals(); exec(p_.split("SIGN=np.zeros")[0],ns); exec("class Paint"+p_.split("class Paint")[1].split("BA=((")[0],ns)
    BA=((.16,.30,.30),(.40,.36,.36),(.70,.40,.34)); tf=lambda a,b:(lambda h,X,Y:np.clip((b-h)/(b-a),0,1)**1.4*np.clip(h/.03,0,1))
    roof=cv2.GaussianBlur(Q((1290,534),(1440,512),(1640,489),(1640,620),(1290,620)),(0,0),.8)
    ST=[Paint('tmp/S_p.npy',878,856,64,1.9,1.9,260,1500,True,lambda h:.95+1.*np.clip(h,0,1),lambda h:30*np.clip(h,0,1),(3.4,6.,10.),1.5,BA,.34,tf(.25,1.),(1.,.62,.52),.95,.25,lit=(.5,1.))]
FLY=[Flight([(.02,-270,720),(.09,90,730),(.16,320,850),(.23,570,868),(.30,790,860),(.36,975,790),(.43,1010,1240)],152,109,24,17,.4),
     Flight([(.50,-270,640),(.58,80,560),(.65,205,320),(.72,450,320),(.775,505,560),(.80,505,680),(.86,470,860),(.92,500,1240)],136,98,22,18,2.8),
     Flight([(.16,1660,1240),(.23,1680,800),(.30,1830,600),(.37,2080,560),(.44,2330,640),(.51,2480,420),(.59,2930,330)],152,109,22,14,4.4),
     Flight([(.66,2440,-280),(.73,2420,120),(.80,2250,330),(.87,2060,620),(.94,2240,820),(1.02,2930,760)],136,98,26,20,1.7)]
for f_ in FLY:
    for t_ in range(f_.i0+3,int(f_.t1)-3,4):
        x_=f_.pos(t_)[0]; assert x_+f_.w*.6<1120 or x_-f_.w*.6>1520,(t_,x_)
