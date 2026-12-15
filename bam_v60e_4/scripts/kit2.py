# v60c/d small movers: slack cables (a real hanging curve that swings about its two ends) and the top sheet of a paper stack
class Cable:        # a, b = fixed ends; sag in px; strands = [(sag factor, radius, along-shift, lag)]; th = swing angle, rad
    def __init__(s,a,b,sag,strands,wx,ph,th=.28,core=(.006,.011,.014),hi=(.10,.085,.085),ink=(.0015,.0025,.0035),shadow=.35,soff=(10,14),skew=0.,side=1.,drop=None,occ=None):
        s.a,s.b=np.array(a,float),np.array(b,float); s.sag,s.st,s.wx,s.ph,s.th=sag,strands,wx,ph,th; s.c=[T(v)[:,None,None] for v in (core,hi,ink)]; s.sh,s.so,s.sk,s.sd=shadow,soff,skew,side; m=sag*max(q[0] for q in strands); s.drop=drop
        x0,x1=min(a[0],b[0])-m*th-14,max(a[0],b[0])+m*th+14+soff[0]; y0,y1=min(a[1],b[1])-12,max(a[1],b[1])+m+16+soff[1]
        s.x0,s.x1,s.y0,s.y1=max(0,int(x0)),min(W,int(x1)),max(0,int(y0)),min(H,int(y1)); s.Y,s.X=torch.meshgrid(torch.arange(s.y0,s.y1,device=dev)+0.,torch.arange(s.x0,s.x1,device=dev)+0.,indexing='ij'); s.occ=None if occ is None else T(1-occ[s.y0:s.y1,s.x0:s.x1])
        # phases' range so that th is the real peak
        s.k=1/max(abs(sw(t,wx,.35,ph)) for t in range(0,N,16))
    def pts(s,t,f,lag,n=40):
        an=s.th*s.k*sw(t,s.wx,.35,s.ph,lag=lag); an2=.10*s.th*math.sin(TAU*16*(t-lag)/N+s.ph*2); u=np.linspace(0,1,n); w=4*u*(1-u); w2=np.sin(TAU*u)
        d=s.b-s.a; g=w*(1+s.sk*(u-.5)); x=s.a[0]+d[0]*u+s.sd*s.sag*f*(g*math.sin(an)+.25*w2*an2); y=s.a[1]+d[1]*u+s.sag*f*(g*math.cos(an)+.12*w2*an2); return np.stack([x,y],1)
    def dist(s,P,ox=0,oy=0):
        P=T(P); A,B=P[:-1],P[1:]; D=B-A; L=(D*D).sum(1); X=s.X[None]-ox; Y=s.Y[None]-oy; ux=X-A[:,0,None,None]; uy=Y-A[:,1,None,None]; q=((ux*D[:,0,None,None]+uy*D[:,1,None,None])/L[:,None,None]).clamp(0,1); dx,dy=ux-q*D[:,0,None,None],uy-q*D[:,1,None,None]
        d,i=(dx*dx+dy*dy).min(0); g=lambda a:a.gather(0,i[None])[0]; n=torch.stack([-D[:,1],D[:,0]],1)/L.sqrt()[:,None]; n=torch.where((n[:,1:]>0)|((n[:,1:]==0)&(n[:,:1]>0)),-n,n); side=g(dx*n[:,0,None,None]+dy*n[:,1,None,None]); return d.sqrt(),side     # side > 0 = the upper side, where the sky / sign light sits
    def draw(s,img,t):
        v=img[:,s.y0:s.y1,s.x0:s.x1]; k=1. if s.occ is None else s.occ; R=[(s.pts(t,f,lag),r) for f,r,lag in s.st]
        if s.sh: m=0; 
        for P,r in (R if s.sh else []): d,_=s.dist(P[::3] if len(P)%3==1 else P,*s.so); m=torch.maximum(m if torch.is_tensor(m) else 0*d,torch.exp(-(d/(r+3.5))**2))
        if s.sh: v.mul_(1-s.sh*m*k)
        for P,r in R:
            d,e=s.dist(P); a=(r+1.5-d).clamp(0,1)*k; c=s.c[2]; v.mul_(1-a).add_(c*a); a=(r-.1-d).clamp(0,1)*k; v.mul_(1-a).add_(s.c[0]*a); a=((1-((e-.38*r).abs()/(.40*r+.35)))*1.6).clamp(0,1)*(r-.1-d).clamp(0,1)*k; v.mul_(1-a).add_(s.c[1]*a)
class TopSheet:     # hinge p0->p1 (stays under the stack's string), free edge q0->q1 at rest; lift px
    def __init__(s,p0,p1,q0,q1,lift,tint,wx,ph,seed=4,back=.55,pad=14,tw=.7):
        s.h=np.float32([p0,p1]); s.f=np.float32([q0,q1]); s.lf,s.wx,s.ph,s.bk,s.tz=lift,wx,ph,back,tw; a=np.vstack([s.h,s.f]); s.x0,s.y0=(np.floor(a.min(0))-[pad,lift+pad]).astype(int); s.x1,s.y1=(np.ceil(a.max(0))+[pad,pad]).astype(int); s.y1=min(H,s.y1); s.x1=min(W,s.x1)
        n=NF if seed%2 else NF[::-1,::-1].copy(); tw=int(np.hypot(*(s.f[0]-s.h[0]))*3+30); th=int(max(np.hypot(*(s.h[1]-s.h[0])),14)*3); c=cv2.resize(n,(tw,th),interpolation=cv2.INTER_AREA); s.tx=np.dstack([np.clip(c[...,:3],0,None)*np.float32(tint)/.40,c[...,3]]); s.k=1/max(abs(sw(t,wx,.35,ph)) for t in range(0,N,16))
    def draw(s,img,t):
        S_=4; q=TAU*8*t/N; g=s.k*sw(t,s.wx,.35,s.ph); L=max(0.,.46+.46*g)**1.25; rp=.07*math.sin(2*q+s.ph*4); w,h=s.x1-s.x0,s.y1-s.y0; c=np.zeros((h*S_,w*S_,4),np.float32); n=14; tw,th=s.tx.shape[1],s.tx.shape[0]; o=np.float32([s.x0,s.y0])
        def P(u,e):     # u along the sheet from the hinge, e = 0/1 across; the near corner leaves a little earlier
            l=max(0.,L+rp*u+(e-.5)*s.tz*L); b=s.h[e]+(s.f[e]-s.h[e])*u*(1-.16*l*u); return (b+np.float32([0,-s.lf*l*u**1.9])-o)*S_
        sh=[np.float32([P(0,0),P(.999,0),P(.999,1),P(0,1)])]
        for i in range(n):
            u0,u1=i/n,(i+1)/n; p=np.float32([P(u0,0),P(u1,0),P(u1,1),P(u0,1)]); e=p[1]-p[0]; f_=p[3]-p[0]; r0=np.float32([s.h[0],s.f[0],s.f[1],s.h[1]]); a0=r0[1]-r0[0]; b0=r0[3]-r0[0]; fr=(e[0]*f_[1]-e[1]*f_[0])*(a0[0]*b0[1]-a0[1]*b0[0])>0
            slope=(P(u1,0)[1]-P(u0,0)[1])-(s.f[0][1]-s.h[0][1])/n*S_; k=(1.-.10*min(1,abs(slope)/(s.lf*S_/n))) if fr else s.bk; lo=np.floor(p.min(0)).astype(int)-2; hi=np.ceil(p.max(0)).astype(int)+3; lo=np.maximum(lo,0); hi=np.minimum(hi,[w*S_,h*S_]); sz=tuple(int(v) for v in hi-lo)
            if min(sz)<2: continue
            M_=cv2.getPerspectiveTransform(np.float32([(u0*tw,0),(u1*tw,0),(u1*tw,th),(u0*tw,th)]),p-np.float32(lo)); z=cv2.warpPerspective(s.tx,M_,sz,flags=cv2.INTER_LINEAR); m=np.zeros(sz[::-1],np.uint8); d=e/(np.hypot(*e)+1e-6)*.7; cv2.fillConvexPoly(m,np.round((p-np.float32(lo)+np.float32([-d,d,d,-d]))*16).astype(np.int32),255,cv2.LINE_8,4); m=(m>0)[...,None]&(z[...,3:]>0); z[...,:3]*=k
            v=c[lo[1]:hi[1],lo[0]:hi[0]]; c[lo[1]:hi[1],lo[0]:hi[0]]=np.where(m,z+v*(1-z[...,3:]),v)
        E_=np.array([P(u/20,1) for u in range(21)]+[P(1-u/20,0) for u in range(21)]); ol=np.zeros((h*S_,w*S_),np.float32); cv2.polylines(ol,[np.round(E_*16).astype(np.int32)],True,1.,int(1.1*S_),cv2.LINE_AA,4); ol=ol[...,None]*.85; c=c*(1-ol)+np.float32([.010,.010,.014,1])*ol
        c=cv2.resize(cv2.GaussianBlur(c,(0,0),.9),(w,h),interpolation=cv2.INTER_AREA); p=T(c).permute(2,0,1); v=img[:,s.y0:s.y1,s.x0:s.x1]
        r=np.zeros((h,w),np.float32); cv2.fillConvexPoly(r,np.round((np.float32([s.h[0],s.f[0],s.f[1],s.h[1]])-o+[0,1])*16).astype(np.int32),1.,cv2.LINE_AA,4); r=T(cv2.GaussianBlur(r,(0,0),1.6)); v.mul_(1-.55*min(1,L*1.6)*r); v.mul_(1-p[3:]).add_(p[:3])
