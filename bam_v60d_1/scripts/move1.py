D60=pickle.load(open('tmp/layers60.pkl','rb')); R60=D60['R']; b60=D60['base'][...,::-1].copy(); Bl=lin(b60)
def wire_d(k,t): return 0.
exec(open('scripts/sway.py',encoding='utf8').read())
# wires: the joints-follow-joints field stays, only the drive changes: slow, large, half-time
W60={'A':20,'B':26,'C':24,'C2':9,'E':28,'F':9,'G':18,'H':15,'I':17,'I2':15,'V1':12,'V2':14,'V3':13,'V4':15,'V5':14,'R1':17,'R2':17,'J':22,'K':18,'L':24,'M':24,'N':27,'N2':8,'O':12,'P':14,'Q':12,'S':14,'T':12}
for i,(k,r) in enumerate(WR.items()): r['ph']=((i*.37)%1-.5)*.8; r['slow']=.25+.5*min(1,max(0,(QW[k][1]-110)/230)); r['pp']=W60[k]*float(os.environ.get('WK','1'))
for a,b in (('I','H'),('I2','H'),('G','A'),('N2','N'),('K','J'),('L','J'),('M','J'),('N','J'),('C2','C'),('F','C'),('B','C'),('E','C'),('R1','R2'),('V2','V1'),('V4','V3'),('V5','V3'),('P','O'),('Q','O')): WR[a].update({q:WR[b][q] for q in ('slow','ph')}); WR[a]['x']=.5*(WR[a]['x']+WR[b]['x'])
def wire_d(k,t): r=WR[k]; return r['a']*sw(t,r['x'],r['slow'],r['ph'])
for k,r in WR.items(): r['a']=1.; d=[wire_d(k,t) for t in range(0,N,8)]; r['a']=r['pp']/(max(d)-min(d))
def wires(img,t):
    gn=np.array([wire_d(k,t) for k in KS]); g=T(gn); g2=T([.05*wire_d(k,t-60) for k in KS]); E=T(ends_(gn)); d=WS1*g[:,None,None]+WS2*g2[:,None,None]; o=[]
    for c in (0,1): o.append((d*WN[:,c,None,None]+WTt*((1-FT)*E[:,0,c,None,None]+FT*E[:,1,c,None,None])).sum(0))
    WC.over(img,WC.warp(WC.X-o[0],WC.Y-o[1]))
# cloth flap of the dark red awning: tied along its slanted top, the scalloped hem rolls
MA=piece('maro',24); MV=((MA.Y-(505+ (1640-MA.X)*.10))/80).clamp(0,1.15)**1.6
B1,B2,B0,SK_=piece('b1',18),piece('b2',18),piece('b0',14),piece('spike',16); DG,JB=piece('dong',24),piece('jebon',22)
hgt=lambda p,y0,h:((y0-p.Y)/h).clamp(0,1)**1.35
def bush(img,p,t,y0,h,x,amp,lo,hi,ph):   # stem foot fixed, crown leans; leaves at the outside answer a little later
    r=hgt(p,y0,h); d=amp*sw(t,x,.2,ph); w=torch.sin((p.X-x)*.07+(p.Y-y0)*.05-TAU*8*t/N); p.put(img,r*(d+1.8*w),r*(.18*abs(d)+1.1*w),mask=((p.X>lo)&(p.X<hi)).float())
def hang(img,t):
    q=TAU*8*t/N; g=sw(t,1620,.25,.1); w=torch.sin((MA.X-1595)*.085-(MA.Y-500)*.02-q); MA.put(img,MV*(8*g+2.2*w),MV*(2.5*g+4.5*env(t-120)*w),sh=1+.14*MV*torch.cos((MA.X-1595)*.085-(MA.Y-500)*.02-q))
    bush(img,B0,t,712,60,1400,5,1385,1411,.3); bush(img,B2,t,735,85,1530,8,1499,1557.5,-.2); bush(img,B1,t,742,120,1450,11,1424,1480.5,0.)
    r=hgt(SK_,712,38); SK_.put(img,r*(4.5*sw(t,1790,.2,.4)+1.3*torch.sin((SK_.X-1730)*.06-q)),r*0.)
    DG.swing(img,-math.radians(2.0)*sw(t,830,.45,.2),(831,497)); JB.swing(img,-math.radians(2.6)*sw(t,990,.3,-.2),(962,447))
# v60b: the WHISTLE board turns on its two wall brackets (axis = its right edge): a flat board, so one exact plane-to-plane map, no bending
WH,NT=piece('whis',22),piece('note',16); WQ=np.float32([(2070,107),(2270,82),(2270,417),(2070,438)])
def right_(img,t):
    d=7.5*sw(t,2170,.3,.15); k=.10*d; q=WQ+np.float32([(d,k),(0,0),(0,0),(d,-k)]); M_=T(cv2.getPerspectiveTransform(q,WQ)); X,Y=WH.X,WH.Y
    z=M_[2,0]*X+M_[2,1]*Y+M_[2,2]; WH.blit(img,WH.warp((M_[0,0]*X+M_[0,1]*Y+M_[0,2])/z,(M_[1,0]*X+M_[1,1]*Y+M_[1,2])/z),sh=1+.010*d)
    r=((NT.Y-652)/78).clamp(0,1.15)**1.5; a=(NT.Y-640)*.045-TAU*8*t/N; g=sw(t,2436,.25,.5); NT.put(img,r*(6*g+2.2*torch.sin(a)),r*(-2.2-2.0*g),sh=1+.22*r*torch.cos(a))
def awning(img,t):
    right_(img,t)
    a=TAU*8*t/N; d=aw_r*(6.5*sw(t,590,.2,.3)*.6+3.2*torch.sin((aX-416)*.026-a)); hemy=hem+d
    g=torch.stack([(aX-ax0)/(ax1-ax0-1)*2-1,(aY-d-ay0)/(ay1-ay0-1)*2-1],-1)[None]; w=F.grid_sample(AI,g,mode='bicubic',padding_mode='border',align_corners=True)[0].clamp(0,1)
    k=((hemy-aY)/1.6+.5).clamp(0,1)*aw_in*(aw_r>0); v=img[:,ay0:ay1,ax0:ax1]; m=aw_in*((aY-530)/6).clamp(0,1)*((hem+9-aY)/2).clamp(0,1); new=w*k+AB*(1-k); v.mul_(1-m).add_(new*m)
# clouds: three speeds, near deck 1000 px a loop
import cloud1
def decks60():
    cl=cloud1.cloud; far=cl(420,[(40,372,200,92,1),(190,370,170,74,2),(320,374,200,100,3)],10,3.2); mid=cl(760,[(150,208,170,84,21),(330,120,44,13,27),(440,186,120,52,22),(640,214,200,96,23)],30,3.2); near=cl(1000,[(140,92,300,104,31),(450,60,190,66,32),(740,104,330,118,33)],40,3.6,warp=4); return [(far,1.),(mid,1.),(near,.96)]
DK[:]=[(T(d).permute(2,0,1),o,ph0,1) for (d,o),ph0 in zip(decks60(),(0.,.55,.04))]
EV[:]=[(['upwin'],650,1450,.40),(['sidewin'],1800,2600,.40),(['doorwin','doorpink'],2750,3450,.42),(['shop5','door2'],150,560,.55)]
# steam: thin, painted, from the food cart's hood and from the flue behind the cabinets
def setup_steam():
    global ST,SIGN
    SIGN=np.zeros((H,W),np.float32)
    for x0,y0,x1,y1 in ((650,648,822,716),(760,492,904,642),(2060,80,2270,440),(1920,715,2090,960),(752,70,892,455),(1920,270,2070,450)): SIGN=np.maximum(SIGN,cv2.GaussianBlur(Q((x0,y0),(x1,y0),(x1,y1),(x0,y1)),(0,0),8))
    p_=open('scripts/paint.py',encoding='utf8').read(); ns=globals(); exec(p_.split("SIGN=np.zeros")[0],ns); exec("class Paint"+p_.split("class Paint")[1].split("BA=((")[0],ns)
    BA=((.16,.30,.30),(.40,.36,.36),(.70,.40,.34)); tf=lambda a,b:(lambda h,X,Y:np.clip((b-h)/(b-a),0,1)**1.4*np.clip(h/.03,0,1))
    cab=cv2.GaussianBlur(Q((1944,606),(2034,606),(2034,720),(1944,720)),(0,0),.8); hood=cv2.GaussianBlur(Q((655,655),(826,655),(826,720),(655,720)),(0,0),.8)
    ST=[Paint('tmp/S_p.npy',1978,628,64,2.3,2.45,325,0,False,lambda h:.95+1.15*np.clip(h,0,1),lambda h:44*np.clip(h,0,1),(2.9,5.6,10.),1.6,BA,.50,tf(.25,1.),(1.,.66,.52),1.0,.25,occ=cab,lit=(.80,1.)),
        Paint('tmp/S_p.npy',716,672,64,2.9,3.2,425,1500,True,lambda h:.95+1.2*np.clip(h,0,1),lambda h:-58*np.clip(h,0,1),(2.9,5.6,10.),1.6,BA,.50,tf(.25,1.),(1.,.62,.52),.95,.25,occ=hood,lit=(.80,1.))]
# v60c: same sheets, new ways: never over the middle panel and never in front of sign lettering (scripts/flycheck.py).
# left: one drifts over the shop front and shutter, one is lifted along the pole at the edge; right: one is lifted from the paper stacks under the signs, one falls past the poles
FLY=[Flight([(.03,-270,560),(.10,110,600),(.17,300,740),(.24,470,680),(.31,560,790),(.38,590,900),(.44,600,1240)],152,109,24,16,.4),
     Flight([(.52,-270,800),(.60,90,700),(.68,120,520),(.76,100,330),(.84,125,150),(.91,120,-280)],128,92,20,18,2.8),
     Flight([(.20,1655,1240),(.27,1660,860),(.34,1700,670),(.41,1860,600),(.48,2060,610),(.55,2230,680),(.62,2420,500),(.71,2930,420)],152,109,20,12,4.4),
     Flight([(.70,2420,-280),(.77,2440,130),(.84,2390,400),(.91,2370,640),(.98,2490,800),(1.06,2930,700)],128,92,26,20,1.7)]
for f_ in FLY:
    for t_ in range(f_.i0+3,int(f_.t1)-3,4):
        x_=f_.pos(t_)[0]; assert x_+f_.w*.6<1120 or x_-f_.w*.6>1520,(t_,x_)
