# v60 shared motion kit: slow, large, half-time of 121 BPM (4 beats = N/16 = 238 f = 3.967 s; every period is 2 or 4 of those)
def env(u): return .74+.26*(.6*math.sin(TAU*1*u/N+.4)+.4*math.sin(TAU*3*u/N+2.2))       # now and then a stronger breath of wind
def sw(t,x,slow=.3,ph=0.,lag=0.):   # -1..1, pendulum ease; wind goes left to right, 3.3 s across the screen
    u=t-x/W*200-lag; return env(u)*((1-slow)*math.sin(TAU*8*u/N+ph)+slow*math.sin(TAU*4*u/N+ph*.5+.9))
def sst(a,b,x): q=((x-a)/(b-a)).clamp(0,1); return q*q*(3-2*q)
class Piece(Crop):
    def rot(s,th,piv):
        c,n=math.cos(th),math.sin(th); dx,dy=s.X-piv[0],s.Y-piv[1]; return s.warp(piv[0]+c*dx+n*dy,piv[1]-n*dx+c*dy)
    def put(s,img,dx,dy,G=None,sh=None,mask=None):
        p=s.warp(s.X-dx,s.Y-dy)
        if mask is not None: p=p*mask
        s.blit(img,p,G,sh)
    def blit(s,img,p,G=None,sh=None):
        c=p[:3]
        if sh is not None: c=c*sh
        if G is not None: sl=(slice(None),slice(s.y0,s.y1),slice(s.x0,s.x1)); c=shade(c,G[sl].expand(3,-1,-1),EX[sl])
        v=img[:,s.y0:s.y1,s.x0:s.x1]; v.mul_(1-p[3:]).add_(c)
    def swing(s,img,th,piv,G=None): s.blit(img,s.rot(th,piv),G)
def piece(n,pad=30): return Piece(R60[n]['a'],lin(R60[n]['c'][...,::-1]),pad=pad)
# ---- loose sheet of old newspaper, same paper as the stacks in the alley: painted texture on a bent sheet (16 strips), tumbling slowly
def _news(seed=4,w=276,h=198):
    r=np.random.RandomState(seed); nz=lambda s_:(lambda a:(a-a.mean())/a.std())(cv2.GaussianBlur(r.randn(h,w).astype(np.float32),(0,0),s_))
    t=np.ones((h,w),np.float32); k=np.zeros((h,w),np.float32)
    def rows(x0,x1,y0,y1,st,th,a):
        y=y0
        while y<y1-th:
            e=x1-(r.rand()<.22)*r.rand()*(x1-x0)*.6; cv2.line(k,(int(x0*8),int((y+r.rand()*.8)*8)),(int(e*8),int((y+r.rand()*.8)*8)),a*(.7+.3*r.rand()),th,cv2.LINE_AA,3); y+=st
    cv2.rectangle(k,(18,16),(150,27),.75,-1); rows(18,120,36,48,9,5,.6); cv2.rectangle(k,(18,56),(120,118),.50,-1); cv2.ellipse(k,(60,92),(24,17),0,0,360,.75,-1); cv2.ellipse(k,(92,84),(13,24),0,0,360,.62,-1)
    rows(18,66,128,184,6,2,.42); rows(73,120,128,184,6,2,.42); rows(130,188,42,184,6,2,.42); rows(197,256,18,96,6,2,.42); cv2.rectangle(k,(197,106),(256,150),.40,-1); rows(197,256,160,184,6,2,.42)
    k=cv2.GaussianBlur(k,(0,0),1.1)*(.80+.20*np.clip(nz(7),-1,1)); col=np.array([.62,.47,.36],np.float32)*(1+.07*nz(26)+.03*nz(3))[...,None]; crease=np.exp(-((np.arange(w)-w*.5)/2.2)**2)*.16; col=col*(1-crease[None,:,None])
    yy_,xx_=np.mgrid[0:h,0:w]; ed=np.minimum(np.minimum(xx_,w-1-xx_),np.minimum(yy_,h-1-yy_))+1.6*nz(5)+.8*nz(2); a=np.clip((ed-3.)/1.4,0,1); ol=np.clip((7.2-ed)/2,0,1)
    f=col*(1-k[...,None])+np.array([.055,.035,.045],np.float32)*k[...,None]; b=col*.80*(1-.16*k[:,::-1,None])
    z=lambda c:np.dstack([(c*(1-.86*ol[...,None])+.03*ol[...,None])*a[...,None],a]).astype(np.float32); return z(f),z(b)
NF,NB=_news()
def sheet(img,x,y,w,h,tilt,roll,pitch,curl,lit_=1.):
    R=int(max(w,h)*.8)+6; x0,y0=int(x)-R,int(y)-R; S_=3; k=16; th_,tw_=NF.shape[:2]
    ct,st_=math.cos(tilt),math.sin(tilt); cr,sr=math.cos(roll),math.sin(roll); cp,sp=math.cos(pitch),math.sin(pitch)
    def P(a,b):     # a,b in -1..1 on the sheet
        X=a*w/2; Y=b*h/2; Z=curl*w*(a*a-.33)+.45*curl*w*a*b
        X,Z=X*cr+Z*sr,-X*sr+Z*cr; Y,Z=Y*cp-Z*sp,Y*sp+Z*cp; return ((x-x0+X*ct-Y*st_)*S_-.5,(y-y0+X*st_+Y*ct)*S_-.5),Z
    Z=2*R*S_; c=np.zeros((Z,Z,4),np.float32); ed=np.linspace(-1,1,k+1); L_=[]
    for i in range(k):
        q=[P(ed[i],-1),P(ed[i+1],-1),P(ed[i+1],1),P(ed[i],1)]; L_.append((np.mean([v[1] for v in q]),i,np.float32([v[0] for v in q])))
    for _,i,p in sorted(L_,key=lambda v:v[0]):
        u0,u1=ed[i],ed[i+1]; e=p[1]-p[0]; g=p[3]-p[0]; fr=e[0]*g[1]-e[1]*g[0]>0; tx=NF if fr else NB
        ta,tb=(u0+1)/2*tw_-.5,(u1+1)/2*tw_-.5; sl=roll-2*math.atan(2*curl*(u0+u1)/2); sh=(1. if fr else .66)*(.52+.50*abs(math.cos(sl))+.16*math.sin(sl))
        qx0,qy0=np.maximum(np.floor(p.min(0)).astype(int)-3,0); qx1,qy1=np.minimum(np.ceil(p.max(0)).astype(int)+4,Z); pp=p-np.float32([qx0,qy0]); sz=(int(qx1-qx0),int(qy1-qy0))
        if sz[0]<2 or sz[1]<2: continue
        M_=cv2.getPerspectiveTransform(np.float32([(ta,-.5),(tb,-.5),(tb,th_-.5),(ta,th_-.5)]),pp); o=cv2.warpPerspective(tx,M_,sz,flags=cv2.INTER_LINEAR)
        m=np.zeros(sz[::-1],np.uint8); d=e/(np.hypot(*e)+1e-6)*.6; cv2.fillConvexPoly(m,np.round((pp+np.float32([-d,d,d,-d]))*16).astype(np.int32),255,cv2.LINE_8,4); m=(m>0)[...,None]
        o[...,:3]*=sh; v_=c[qy0:qy1,qx0:qx1]; c[qy0:qy1,qx0:qx1]=np.where(m&(o[...,3:]>0),o+v_*(1-o[...,3:]),v_)
    c=cv2.GaussianBlur(c,(0,0),.8); c=cv2.resize(c,(2*R,2*R),interpolation=cv2.INTER_AREA); X0,X1,Y0,Y1=max(0,x0),min(W,x0+2*R),max(0,y0),min(H,y0+2*R)
    if X0>=X1 or Y0>=Y1: return
    p=T(c[Y0-y0:Y1-y0,X0-x0:X1-x0]).permute(2,0,1); l=0
    for ox,oy in ((-60,0),(60,0),(0,-50),(0,50),(0,0)): l=l+LMt[:,min(H-1,max(0,int(y+oy)))//2,min(W-1,max(0,int(x+ox)))//2]*.2
    l=l/(1+l*.5); col=(T((.13,.12,.18))+1.25*l)*lit_; v=img[:,Y0:Y1,X0:X1]; a=p[3:]; v.mul_(1-a).add_(p[:3]*col[:,None,None])
from scipy.interpolate import PchipInterpolator as PC_
class Flight:       # way points (share of the loop, x, y); the sheet swoops like a leaf every 4 bars-beats on top
    def __init__(s,pts,w,h,sx,sy,ph,lit_=1.):
        a=np.array(pts,float); s.t0,s.t1=a[0,0]*N,a[-1,0]*N; q=np.arange(int(s.t0),int(s.t1)+1); g=lambda v:cv2.GaussianBlur(PC_(a[:,0]*N,v)(q)[None].astype(np.float64),(0,0),70,borderType=cv2.BORDER_REPLICATE)[0]
        s.x,s.y=g(a[:,1]),g(a[:,2]); s.w,s.h,s.sx,s.sy,s.ph,s.l=w,h,sx,sy,ph,lit_; s.i0=int(s.t0)
    def pos(s,t): i=int(t)-s.i0; q=TAU*8*t/N+s.ph; return s.x[i]+s.sx*math.sin(q),s.y[i]+s.sy*math.cos(2*q)-s.sy*.5*math.sin(q)
    def draw(s,img,t):
        for o in (0,N):
            tt=t+o
            if s.t0+2<tt<s.t1-2:
                x,y=s.pos(tt); q=TAU*8*tt/N+s.ph; sheet(img,x,y,s.w,s.h,-.10+.42*math.sin(q+.5),.95*math.sin(q-.6),.50*math.cos(q*.5+1),.16+.07*math.sin(q*2),s.l)
def moth2(img,t,c,R,cyc,ph,size):
    def pos(t): a=TAU*t/N; return c[0]+R[0]*(.82*math.cos(cyc*a+ph)+.18*math.sin((2*cyc+1)*a+ph)),c[1]+R[1]*(.82*math.sin(cyc*a+ph)+.18*math.cos((2*cyc-1)*a+2*ph))
    x,y=pos(t); x2,y2=pos(t+4); an=math.atan2(y2-y,x2-x); r=int(size*1.6); xi,yi=int(x)-r,int(y)-r; n=2*r+1
    if xi<0 or yi<0 or xi+n>W or yi+n>H: return
    Y,X=torch.meshgrid(torch.arange(n,device=dev)+yi-y,torch.arange(n,device=dev)+xi-x,indexing='ij'); cu,s_=math.cos(an),math.sin(an); U=cu*X+s_*Y; V=-s_*X+cu*Y
    f=.62+.38*math.sin(TAU*64*t/N+ph); A=sum(torch.sigmoid(2.6*(1-((U+.30*V.abs()-.02*size)/(.36*size))**2-((V-sg*.46*size*f)/(.52*size*f))**2)) for sg in (-1,1)).clamp(0,1)*.85
    B=torch.sigmoid(4*(1-(U/(.5*size))**2-(V/(.13*size))**2)); A=torch.maximum(A,B*.95); col=(T((.95,.62,.36))*(.20+1.7*LMt[:,int(y)//2,int(x)//2].mean())).clamp(max=1.1); v=img[:,yi:yi+n,xi:xi+n]; v.mul_(1-A).add_(A*col[:,None,None])
# ---- windows somebody switches off and on again (2.2 s each way)
EV=[]
def ev(t,a,b,d=132):
    o=0
    for k in (-N,0,N):
        q=lambda x: (lambda z:z*z*(3-2*z))(min(1,max(0,x/d))); o=max(o,q(t+k-a)*(1-q(t+k-b)))
    return o
_ld=light_d
def light_d(t,face=True):
    d=_ld(t,face)
    for ns,a,b,lv in EV:
        q=ev(t,a,b)
        if q>0:
            for n in ns: d[names.index(n)]*=1-(1-lv)*q
    return d
# ---- wires: same bend field, slow large swing
WPP={}
def wire_d(k,t):
    r=WR[k]; c=r['slow']; return r['a']*sw(t,r['x'],c,r['ph']),r['a']*.10*sw(t,r['x'],c,r['ph']+1.7)
def setup_wires(pp,grp):
    for i,(k,r) in enumerate(WR.items()): r['ph']=(i*.37)%1*.9-.45; r['slow']=.25+.5*min(1,max(0,(r['ln']-110)/200)); r['pp']=pp(k,r['ln'])
    for k,o in grp: WR[k].update({q:WR[o][q] for q in ('slow','x','ph')})
    for k,r in WR.items():
        r['a']=1.; d=[wire_d(k,t)[0] for t in range(0,N,8)]; r['a']=r['pp']/(max(d)-min(d))
def puff(w,h,seed,sx,sy):      # cloud heaps: density + a lit side (soft relief seen from the upper left), both wrap in x
    r=np.random.RandomState(seed); f=np.zeros((h,w),np.float32)
    for o,a in ((1,1),(2,.42),(4,.20),(7,.10)):
        n=np.tile(r.randn(h,w).astype(np.float32),(1,3)); n=cv2.GaussianBlur(n,(0,0),sigmaX=sx/o,sigmaY=sy/o,borderType=cv2.BORDER_REFLECT); n=n[:,w:2*w]/n.std(); f+=a*(n if o==1 else 1.2*(1-np.abs(n))*.8)
    f=(f-f.mean())/f.std(); b=cv2.GaussianBlur(np.tile(f,(1,3)),(0,0),2.2)[:,w:2*w]; q=b-np.roll(np.roll(b,-7,0),-4,1)*0-np.roll(np.roll(b,7,0),4,1); q=-q; q=-q/q.std(); return np.stack([f,q])
