s=open('scripts/sway.py',encoding='utf8').read()
i=s.index("# ---- loose sheets"); j=s.index("from scipy.interpolate import PchipInterpolator as PC_")
new='''# ---- loose sheet of old newspaper, same paper as the stacks in the alley: painted texture on a bent sheet (16 strips), tumbling slowly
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
        M_=cv2.getPerspectiveTransform(np.float32([(ta,-.5),(tb,-.5),(tb,th_-.5),(ta,th_-.5)]),p); o=cv2.warpPerspective(tx,M_,(Z,Z),flags=cv2.INTER_AREA if False else cv2.INTER_LINEAR)
        m=np.zeros((Z,Z),np.uint8); d=e/(np.hypot(*e)+1e-6)*.6; cv2.fillConvexPoly(m,np.round((p+np.float32([-d,d,d,-d]))*16).astype(np.int32),255,cv2.LINE_8,4); m=(m>0)[...,None]
        o[...,:3]*=sh; c=np.where(m&(o[...,3:]>0),np.where(m,o+c*(1-o[...,3:]),c),c)
    c=cv2.GaussianBlur(c,(0,0),.8); c=cv2.resize(c,(2*R,2*R),interpolation=cv2.INTER_AREA); X0,X1,Y0,Y1=max(0,x0),min(W,x0+2*R),max(0,y0),min(H,y0+2*R)
    if X0>=X1 or Y0>=Y1: return
    p=T(c[Y0-y0:Y1-y0,X0-x0:X1-x0]).permute(2,0,1); l=0
    for ox,oy in ((-60,0),(60,0),(0,-50),(0,50),(0,0)): l=l+LMt[:,min(H-1,max(0,int(y+oy)))//2,min(W-1,max(0,int(x+ox)))//2]*.2
    l=l/(1+l*.5); col=(T((.13,.12,.18))+1.25*l)*lit_; v=img[:,Y0:Y1,X0:X1]; a=p[3:]; v.mul_(1-a).add_(p[:3]*col[:,None,None])
'''
s=s[:i]+new+s[j:]; open('scripts/sway.py','w',encoding='utf8').write(s)
m=open('scripts/move5.py',encoding='utf8').read()
i=m.index("C1=T(tile(320"); j=m.index("ss_=lambda"); m=m[:i]+"C1=T(puff(320,sky1,3,30,17)); C2=T(puff(762,sky1,12,46,25))\n"+m[j:]
i=m.index("def clouds("); j=m.index("EV[:]="); m=m[:i]+'''def clouds(img,t):
    v=img[:,:sky1,skx0:skx1]
    for C,c0,c1,a,e in ((C1,(.050,.044,.125),(.085,.062,.150),.60,.30),(C2,(.070,.050,.120),(.250,.135,.185),.85,.45)):
        w=C.shape[2]; o=t/N*w; i=math.floor(o); f=o-i; ix=(torch.arange(skx0,skx1,device=dev)-i)%w; s=C[:,:,ix]*(1-f)+C[:,:,(ix-1)%w]*f
        m=ss_(e-.16,e+.22,s[0])*a*skm; r=ss_(-1.1,1.1,s[1]); v.mul_(1-m).add_(m*(T(c0)[:,None,None]*(1-r)+T(c1)[:,None,None]*r))
'''+m[j:]
m=m.replace("ss_=lambda","ss_=lambda",1); open('scripts/move5.py','w',encoding='utf8').write(m)
s=open('scripts/sway.py',encoding='utf8').read(); i=s.index("def cloud_tile"); s=s[:i]+'''def puff(w,h,seed,sx,sy):      # cloud heaps: density + a lit side (soft relief seen from the upper left), both wrap in x
    r=np.random.RandomState(seed); f=np.zeros((h,w),np.float32)
    for o,a in ((1,1),(2,.42),(4,.20),(7,.10)):
        n=np.tile(r.randn(h,w).astype(np.float32),(1,3)); n=cv2.GaussianBlur(n,(0,0),sigmaX=sx/o,sigmaY=sy/o,borderType=cv2.BORDER_REFLECT); n=n[:,w:2*w]/n.std(); f+=a*(n if o==1 else 1.2*(1-np.abs(n))*.8)
    f=(f-f.mean())/f.std(); b=cv2.GaussianBlur(np.tile(f,(1,3)),(0,0),2.2)[:,w:2*w]; q=b-np.roll(np.roll(b,-7,0),-4,1)*0-np.roll(np.roll(b,7,0),4,1); q=-q; q=-q/q.std(); return np.stack([f,q])
'''; open('scripts/sway.py','w',encoding='utf8').write(s)
