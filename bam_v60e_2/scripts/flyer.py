# old print flyers pasted on a roller shutter: held by the paste / tape at the top, the free bottom lifts off and settles. Blank, weathered paper: nothing printed on it.
def _flyer(w,h,seed,paper):
    r=np.random.RandomState(seed); S=4; Y,X=np.mgrid[0:h*S,0:w*S].astype(np.float32); X/=S; Y/=S; nz=lambda s_:(lambda a:a/a.std())(cv2.GaussianBlur(r.randn(h*S,w*S).astype(np.float32),(0,0),s_*S))
    r.rand(10); nz(5)                                                   # same torn outline as v60c
    # blank paper: only age. Yellowed edges, brown blots, one water stain soaking in from a side, rubbed patches. No stroke, line or box that could read as print.
    r2=np.random.RandomState(seed+70); nz2=lambda s_:(lambda a:a/a.std())(cv2.GaussianBlur(r2.randn(h*S,w*S).astype(np.float32),(0,0),s_*S)); sst_=lambda a,b,x:(lambda z:z*z*(3-2*z))(np.clip((x-a)/(b-a),0,1))
    n1,n2,n3=nz2(9),nz2(4),nz2(16); sd=1 if seed%2 and seed%4==3 else -1; wx_,wy_=w*(.5+.56*sd*(1 if seed<10 else -1)),h*(.62+.40*r2.rand()); d=np.hypot((X-wx_)/(w*.52),(Y-wy_)/(h*.40))+.13*n1+.05*n2       # soaks in from an edge: never a closed ring
    wet=1-sst_(.80,1.06,d); tide=np.exp(-((d-.97)/np.where(d<.97,.13,.035))**2)*(.55+.45*np.clip(n3,-1,1)); blot=sst_(.75,1.9,n1*.7+n3*.6); yel=np.clip(1-np.minimum(np.minimum(X,w-X),np.minimum(Y,h-Y))/(.20*w),0,1)**1.5*(.75+.25*np.clip(n1,-1,1))
    e=np.minimum(np.minimum(X,w-X),np.minimum(Y,h-Y))+.45*nz(6)+.18*nz(1.2)-.8; tear=np.clip((X-(w-13))+(Y-(h-11)),0,99); e=e-tear; a=np.clip(e/.7,0,1)
    p=np.array(paper,np.float32); c=p*(1+.07*nz(11)+.03*nz(2))[...,None]; c*=(1-.25*np.clip(1-Y/9,0,1))[...,None]; amb=np.array([.93,.72,.45],np.float32); c=c*(1-(1-amb)*np.clip(.16+.75*yel+.30*wet+.42*tide+.45*blot,0,1)[...,None]); c=c*(1-.10*np.clip(tide,0,1))[...,None]
    ol=np.clip((2.2-e)/1.2,0,1); c=c*(1-.86*ol[...,None])
    for tx_ in (.16,.84):                                              # two strips of brown tape
        d=np.maximum(np.abs(X-w*tx_+(Y-2)*.2)-6,np.abs(Y-2.5)-4.5); m=np.clip(.5-d,0,1)*.8; c=c*(1-m[...,None])+np.array([.055,.036,.028],np.float32)*m[...,None]
    g=lambda a_:cv2.resize(a_.astype(np.float32),(w,h),interpolation=cv2.INTER_AREA); return np.dstack([g(c*a[...,None]),g(a)])
class Flyer:        # top-left corner, size, shear of the shutter slats (dy/dx); lift = how far the free hem comes off, px
    def __init__(s,x,y,w,h,slope,rot,seed,paper,wx,ph,lift=20,fold=.30):
        P_=_flyer(w,h,seed,paper); s.t=T(P_).permute(2,0,1)[None]; s.w,s.h=w,h; p=46; s.x0,s.y0=x-p,y-p; s.H=min(H,y+h+p)-s.y0; s.W=min(W,x+w+p)-s.x0; s.p=p
        Y_,X_=torch.meshgrid(torch.arange(s.H,device=dev)-p+0.,torch.arange(s.W,device=dev)-p+0.,indexing='ij'); a=math.radians(rot); s.u=X_*math.cos(a)+Y_*math.sin(a); s.v=-X_*math.sin(a)+Y_*math.cos(a)-slope*X_; s.wx,s.ph,s.lf,s.fd=wx,ph,lift,fold
    def draw(s,img,t):
        q=TAU*8*t/N; l=.5+.5*sw(t,s.wx,.35,s.ph); l=max(0.,min(1.15,l*1.05)); rip=.10*math.sin(2*q+s.ph*3)
        u,v=s.u/s.w,s.v/s.h; m=((v-s.fd)/(1-s.fd)).clamp(0,1.3); cor=.55+.9*u.clamp(0,1)*(1 if s.ph>0 else 0)+(.9*(1-u.clamp(0,1)) if s.ph<=0 else 0); L_=(l+rip)*cor         # one corner comes off further than the other
        k=m**1.8; sy=v+k*L_*s.lf/s.h; sx=u-k*L_*.055*(1 if s.ph>0 else -1)-k*.035*sw(t,s.wx,.3,s.ph+1.); g=lambda a,b:torch.stack([a*2-1,b*2-1],-1)[None]
        P_=F.grid_sample(s.t,g(sx,sy),mode='bicubic',padding_mode='zeros',align_corners=False)[0].clamp(0,1)
        S_=F.grid_sample(s.t[:,3:],g(sx-.05-.10*k*L_,sy-.03-.10*k*L_),mode='bilinear',padding_mode='zeros',align_corners=False)[0]; S_=F.avg_pool2d(S_[None],9,1,4,count_include_pad=False)[0]
        o=img[:,s.y0:s.y0+s.H,s.x0:s.x0+s.W]; o.mul_(1-.55*S_); sh=1+.75*k.clamp(0,1)*L_-.35*torch.exp(-((m-.22)/.16)**2)*L_; o.mul_(1-P_[3:]).add_(P_[:3]*sh)
