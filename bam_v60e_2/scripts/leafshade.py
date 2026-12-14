# shadow of a street tree that stands behind the viewer, thrown by a street lamp on a wall / shutter / road.
# Built like a tree: branch roots fixed outside the frame, a branch turns a little about its root, every twig turns more about its own joint, leaves ride their twig. Nothing is warped.
def _twig(L,leaf,seed,blur,S=2,wl=False):
    r=np.random.RandomState(seed); p=int(leaf*1.6); w,h=int(L+2*p),int(2*p+leaf*1.2); a=np.zeros((h*S,w*S),np.float32); cy=h/2; pt=lambda x,y:(int(round(x*S*16)),int(round(y*S*16)))
    bend=r.uniform(-.10,.10)*L; f=lambda u:(p+L*u,cy+bend*4*u*(1-u)*.5); P_=np.array([pt(*f(u)) for u in np.linspace(0,1,14)],np.int32); cv2.polylines(a,[P_],False,1.,int(max(1,leaf*.10*S)),cv2.LINE_AA,4)
    n=int(L/(leaf*(.40 if wl else .36))); 
    for i in range(n):
        u=(i+.6)/n; x,y=f(u); sd=1 if i%2 else -1; an=sd*math.radians((r.uniform(16,40) if wl else r.uniform(38,74))*(1-.45*u)); l=leaf*r.uniform(.72,1.15)*(1-.25*u**3); b=l*(r.uniform(.17,.25) if wl else r.uniform(.40,.56))
        q=np.linspace(0,1,16); wd=b*.5*np.sin(np.pi*q**.80)**.9*(1-.15*q); lx=np.r_[q*l,(q*l)[::-1]]; ly=np.r_[wd,-wd[::-1]]+np.r_[q,q[::-1]]**2*l*.10*sd; s0=leaf*.16
        X=x+(lx+s0)*math.cos(an)-ly*math.sin(an); Y=y+(lx+s0)*math.sin(an)+ly*math.cos(an); cv2.fillPoly(a,[np.array([pt(*v) for v in zip(X,Y)],np.int32)],1.,cv2.LINE_AA,4)
    x,y=f(1.); cv2.ellipse(a,(int(x+leaf*.45)*S,int(y)*S),(int(leaf*.52*S),int(leaf*.2*S)),0,0,360,1.,-1,cv2.LINE_AA)
    a=cv2.GaussianBlur(a,(0,0),blur*S); return cv2.resize(a,(w,h),interpolation=cv2.INTER_AREA),p,cy
class LeafShade:     # box = region on screen, mask = where the light falls, uv = (U,V) plane coordinates of that region, roots = [(x,y,direction deg,length)]
    def __init__(s,box,mask,uv,roots,leaf,seed,wx,lit=1.30,dark=.50,amp=1.,blur=1.6,step=.62,tl=(3.4,6.2),hang=False):
        x0,y0,x1,y1=box; s.sl=(slice(y0,y1),slice(x0,x1)); s.m=T(mask[y0:y1,x0:x1].astype(np.float32)); s.U,s.V=T(uv[0][y0:y1,x0:x1]),T(uv[1][y0:y1,x0:x1]); r=np.random.RandomState(seed); s.tw=[]; s.B=[]; s.lit,s.dk=lit,T(np.float32(dark)*np.float32((.94,1.,1.12)))[:,None,None]
        for j,(rx,ry,dg,ln) in enumerate(roots):
            s.B.append(dict(p=(rx,ry),a=math.radians(dg),amp=math.radians(r.uniform(1.6,2.4))*amp*(.5 if hang else 1),ph=r.uniform(-.5,.5),slow=r.uniform(.3,.5),wx=wx+j*60)); n=max(2,int(ln/(leaf*step*2.1)))
            for i in range(n):
                u=(i+.5)/n+r.uniform(-.15,.15)/n; sd=1 if i%2 else -1; L=leaf*r.uniform(*tl)*(1.1-.45*u); a,p,cy=_twig(L,leaf*r.uniform(.85,1.12),seed*100+j*20+i,blur,wl=hang); rest=(math.radians(90+r.uniform(-7,7))-math.radians(dg)) if hang else 0.
                s.tw.append(dict(b=j,d=ln*u,a=rest if hang else sd*math.radians(r.uniform(28,62)),amp=math.radians(r.uniform(4.5,8.5))*amp*sd**2,ph=r.uniform(-.8,.8),slow=r.uniform(.1,.35),lag=14+26*u,t=T(a)[None,None],p=p,cy=cy,q=r.randint(2)))
    def occ(s,t):      # all twigs of the tree in one batch
        if not hasattr(s,'TX'):
            mh,mw=max(k['t'].shape[2] for k in s.tw),max(k['t'].shape[3] for k in s.tw); s.TX=torch.cat([F.pad(k['t'],(0,mw-k['t'].shape[3],0,mh-k['t'].shape[2])) for k in s.tw])
        ba=[b['a']+b['amp']*sw(t,b['wx'],b['slow'],b['ph']) for b in s.B]; R=[]
        for k in s.tw:
            b=s.B[k['b']]; a0=ba[k['b']]; a=a0+k['a']+k['amp']*sw(t,b['wx'],k['slow'],k['ph'],lag=k['lag'])+k['amp']*.22*math.sin(TAU*(12+4*k['q'])*t/N+k['ph']*5)
            R.append((b['p'][0]+k['d']*math.cos(a0),b['p'][1]+k['d']*math.sin(a0),math.cos(a),math.sin(a),k['p'],k['cy']))
        R=T(np.array(R,np.float32))[:,:,None,None]; dx,dy=s.U[None]-R[:,0],s.V[None]-R[:,1]; h,w=s.TX.shape[2:]
        g=torch.stack([(dx*R[:,2]+dy*R[:,3]+R[:,4])/w*2-1,(-dx*R[:,3]+dy*R[:,2]+R[:,5])/h*2-1],-1)
        return 1-(1-.96*F.grid_sample(s.TX,g,mode='bilinear',padding_mode='zeros',align_corners=False)[:,0]).prod(0)
    def draw(s,img,t):
        o=s.occ(t); g=s.lit*(1-o)+s.dk*o; img[:,s.sl[0],s.sl[1]]*=1+(g-1)*s.m
