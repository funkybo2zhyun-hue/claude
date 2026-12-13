D60=pickle.load(open('tmp/layers60.pkl','rb')); R60=D60['R']; Bl=lin(D60['base'][...,::-1])
exec(open('scripts/sway.py',encoding='utf8').read())
setup_wires(lambda k,ln: {'w4':11,'w2':15,'w11':9,'w10':9,'w12':14,'w1':18,'w6':13,'w7':12,'w8':9,'w9':16,'w5':38,'w13':26,'w3':20}.get(k,18+20*min(1,max(0,(ln-100)/240))),(('w7','w9'),('w8','w9'),('w4','w2'),('w11','w6'),('w10','w6')))
SG1,SG2,HB=piece('swag1',44),piece('swag2',44),piece('hbox',2)
F1=sst(105,290,SG1.X)*sst(372,470,SG1.Y); F2=sst(112,235,SG2.X)*(1-sst(350,462,SG2.X))
HP=piece('hop',20); HPM=T(np.clip(yy-np.maximum(547.,545.5+(xx-379)*.486),0,1))[HP.y0:HP.y1,HP.x0:HP.x1]      # the board hangs under the tube lamp: never drawn over it
def swags(img,t):
    d=19*sw(t,250,.35,.2); SG2.put(img,F2*d*.35,F2*d+F2*2.)
    th=-math.radians(5.0)*sw(t,430,.3,.35); p_=HP.rot(th,(418,556)); HP.blit(img,p_*HPM)
    d=20*sw(t,330,.5,-.5); SG1.put(img,F1*d*.45,F1*d*.95)
CL=piece('cloth',36); ax,ay,bx,by=1628.,566.,1836.,384.; _l=math.hypot(bx-ax,by-ay); ux,uy=(bx-ax)/_l,(by-ay)/_l; nx_,ny_=-uy,ux
CU=((CL.X-ax)*ux+(CL.Y-ay)*uy)/_l; CV=(((CL.X-ax)*nx_+(CL.Y-ay)*ny_)/62).clamp(0,1.3)
if float(CV.max())<=0: nx_,ny_=-nx_,-ny_; CV=(((CL.X-ax)*nx_+(CL.Y-ay)*ny_)/62).clamp(0,1.3)
CK=CV**1.6
def cloth(img,t):
    g=sw(t,1730,.25,.1); q=TAU*8*t/N; w=torch.sin(6.2*(1-CU)-q+1.2*CV)       # one fold travels along the hem
    e=env(t-130); per=CK*(6*g+7*e*w); al=CK*(9*g+3*w); CL.put(img,per*nx_+al*ux,per*ny_+al*uy,sh=1+.16*CK*e*torch.cos(6.2*(1-CU)-q+1.2*CV))
PL_=piece('plate',24); GO=piece('gol',24); LP=[piece('lamp%d'%i,20) for i in range(5)]; LPV=[(1985,428),(1929,481),(1873,525),(1829,559),(1783,592)]
GR_=piece('green',24); FL=piece('flap',20); FW=piece('flower',14)
GV=((GR_.Y-(772+.10*(GR_.X-1000)*0))/58).clamp(0,1.2)**1.5; FV=(((FL.X-1166)*-.62+(FL.Y-786)*.78)/34).clamp(0,1.2)**1.3
def green(img,t):
    q=TAU*8*t/N; g=sw(t,1080,.25,.4); w=torch.sin((GR_.X-1000)/150*5-q); GR_.put(img,GV*(5*g+2*w),GV*(2.5*g+5.5*env(t-80)*w),sh=1+.12*GV*torch.cos((GR_.X-1000)/150*5-q))
    w=torch.sin((FL.Y-780)/60*4-q-.5); FL.put(img,FV*(5*g+3*w),FV*(2*g+2.5*w))
def lamp(img,i,t,G=None): LP[i].swing(img,math.radians([6.2,6.8,7.2,7.6,7.6][i])*sw(t,1985-i*50,.2,.25*i%1-.2,lag=[0,9,4,14,8][i]),LPV[i],G)
def hang_back(img,t):
    GO.swing(img,-math.radians(2.1)*sw(t,930,.4,.3),(930,690))
    for i in (4,3,2,1,0)[1:]: lamp(img,i,t)
    cloth(img,t); PL_.swing(img,-math.radians(3.6)*sw(t,1620,.3,-.1),(1613,437))
    fy=((786-FW.Y)/46).clamp(0,1)*((FW.X-508)/14).clamp(0,1); FW.put(img,fy*7*sw(t,520,.2,.8),fy*1.5*sw(t,520,.2,.8),mask=(FW.X>506.5).float())
    green(img,t)
def paper(img,t):       # taped along the top; the free bottom swings and one slow fold rolls down
    q=TAU*8*t/N; g=sw(t,2230,.3,0); r=pu**1.7; w=torch.sin(pu*3.6+pv_*1.3-q); e=env(t-168)
    PC.put(img,r*(13*g+4.5*e*w)*(.8+.2*pv_),-r*(1.2*g)-pu**2*pv_*(5*(1+g)),sh=1+.14*pu*e*torch.cos(pu*3.6+pv_*1.3-q))
PC=Piece(L['paper']['a'],lin(L['paper']['c'][...,::-1]),pad=36); pu=((PC.Y-745)/215).clamp(0,1); pv_=((PC.X-2131)/190).clamp(0,1)
# bulb string: cord 36 px at the middle, bulbs lag behind it
_s=np.array([sw(t,1680,.25,0.) for t in range(N)]); SW1=_s/np.ptp(_s)*38; _s=np.array([sw(t,1680,.2,1.5) for t in range(N)]); SW2=_s/np.ptp(_s)*5
for i,q in enumerate(SB): _s=np.array([sw(t,1680,.15,0.,lag=34+[0,8,3,12,6,10][i]) for t in range(N)]); q['th']=_s/np.ptp(_s)*math.radians([21,19,22,20,18,16][i])
class _S:           # the front lamp shade covers the cord end: it is the moving one
    pass
SH_MOV=True
FAN=[(a,b,c,d,int(np.sign(n)*[10,9,11,9][i]),p) for i,(a,b,c,d,n,p) in enumerate(FAN)]; FA=[(a,b,c,d,e,f,FAN[i][4],h) for i,(a,b,c,d,e,f,g,h) in enumerate(FA)]
# ---- sky: clouds that really travel, behind poles, wires and roofs
bb_=D60['base'][...,::-1]; sky=Q((1286,20),(1396,20),(1404,205),(1404,372),(1290,372),(1268,330),(1290,200))+Q((1470,0),(1543,0),(1543,225),(1470,300))
sky=np.clip(sky,0,1)*np.clip((bb_[...,2]-np.maximum(bb_[...,0],bb_[...,1])-.045)/.05,0,1)*np.clip((cv2.GaussianBlur(bb_,(0,0),1)@np.array([.21,.72,.07],np.float32)-.10)/.06,0,1)
sky=cv2.GaussianBlur(cv2.erode(cv2.morphologyEx(sky.astype(np.float32),cv2.MORPH_OPEN,np.ones((5,5),np.uint8)),np.ones((3,3),np.uint8)),(0,0),1.2)
skx0,skx1,sky1=1250,1550,380; skm=T(sky[:sky1,skx0:skx1]*np.clip((262-np.arange(sky1,dtype=np.float32))/75,0,1)[:,None]*(1-np.clip((np.arange(skx0,skx1,dtype=np.float32)-1488)/44,0,1))[None]); C1=T(puff(320,sky1,3,30,17)); C2=T(puff(762,sky1,12,46,25))
ss_=lambda a,b,x:((x-a)/(b-a)).clamp(0,1)**2*(3-2*((x-a)/(b-a)).clamp(0,1))
def clouds(img,t):
    v=img[:,:sky1,skx0:skx1]
    for C,c0,c1,a,e in ((C1,(.050,.044,.125),(.085,.062,.150),.60,.30),(C2,(.070,.050,.120),(.250,.135,.185),.85,.45)):
        w=C.shape[2]; o=t/N*w; i=math.floor(o); f=o-i; ix=(torch.arange(skx0,skx1,device=dev)-i)%w; s=C[:,:,ix]*(1-f)+C[:,:,(ix-1)%w]*f
        m=ss_(e-.16,e+.22,s[0])*a*skm; r=ss_(-1.1,1.1,s[1]); v.mul_(1-m).add_(m*(T(c0)[:,None,None]*(1-r)+T(c1)[:,None,None]*r))
EV[:]=[(['upwin'],700,1500,.40),(['far4'],1900,2500,.42),(['mw1','mw2'],2650,3350,.45),(['lamp2'],150,520,.5)]
# v60b: the newspaper is 1.65 x larger and never crosses the middle panel (x 1120-1520, over the singer)
FLY=[Flight([(.035,-270,600),(.10,90,660),(.17,330,770),(.24,600,850),(.31,840,720),(.37,960,500),(.42,900,180),(.47,940,-280)],152,109,34,20,.4),
     Flight([(.55,-270,300),(.62,120,420),(.69,380,690),(.76,640,620),(.83,880,790),(.89,960,520),(.94,900,170),(.99,950,-280)],128,92,30,20,2.8),
     Flight([(.26,1820,-280),(.32,1850,140),(.39,1960,430),(.46,2080,700),(.53,2260,800),(.60,2470,690),(.68,2930,520)],152,109,34,20,4.4),
     Flight([(.76,1900,-280),(.82,1860,180),(.89,1780,520),(.96,1900,760),(1.03,2120,690),(1.10,2380,780),(1.18,2930,600)],128,92,32,20,1.7)]
for f_ in FLY:
    for t_ in range(f_.i0+3,int(f_.t1)-3,4):
        x_=f_.pos(t_)[0]; assert x_+f_.w*.6<1120 or x_-f_.w*.6>1520,(t_,x_)
