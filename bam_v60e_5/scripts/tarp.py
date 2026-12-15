# old weather tarp (방수포) tied along the edge of a wall / eave: painted cel folds in the palette of the tent already in the picture.
# Pinned at the tie points; below them it swings and one slow fold runs along the hem (8 s). top, hem = [(x,y)..] polylines, left to right.
def _tarp(top,hem,seed,ties,dark,mid,lit_,warm=.5,rag=1.,light=1,seams=(.36,.70),sag=8.,tears=((.27,.035,22),(.80,.05,13)),fold=46):
    r=np.random.RandomState(seed); S=3; pad=70; tx,ty=np.array(top,float).T; hx,hy=np.array(hem,float).T
    x0,x1=int(min(tx.min(),hx.min()))-pad,int(max(tx.max(),hx.max()))+pad; y0,y1=int(ty.min())-26,int(hy.max())+pad; w,h=x1-x0,y1-y0
    Y,X=np.mgrid[0:h*S,0:w*S].astype(np.float32); X=X/S+x0; Y=Y/S+y0
    nz=lambda s_,sy=None:(lambda a:a/a.std())(cv2.GaussianBlur(r.randn(h,w).astype(np.float32),(0,0),s_,sigmaY=sy or s_)); up=lambda a:cv2.resize(a,(w*S,h*S),interpolation=cv2.INTER_CUBIC)
    tt=np.sort(np.array([i/(ties-1) for i in range(ties)])+np.r_[0,(r.rand(ties-2)-.5)*.35/(ties-1),0]); l1=lambda n,s_:(lambda a:a/np.abs(a).max())(cv2.GaussianBlur(r.randn(1,n).astype(np.float32),(0,0),s_)[0])
    gx=X[0]; v0=np.zeros_like(X); x_a=np.interp(0,[0,1],[tx[0],tx[0]])
    # side edges hang from the first / last tie and lean a little
    q=((Y-np.interp(X,tx,ty))/(np.interp(X,hx,hy)-np.interp(X,tx,ty))); le=tx[0]+(hx[0]-tx[0])*q.clip(0,1.2)+4*np.sin(q*5+1); re=tx[-1]+(hx[-1]-tx[-1])*q.clip(0,1.2)+4*np.sin(q*4+2)
    U=(X-le)/(re-le); ub=U.clip(0,1); Tp=np.interp(tx[0]+ub*(tx[-1]-tx[0]),tx,ty); Hp=np.interp(hx[0]+ub*(hx[-1]-hx[0]),hx,hy)
    k=np.clip(np.searchsorted(tt,ub,side='right')-1,0,ties-2); f=(ub-tt[k])/(tt[k+1]-tt[k]); sg=sag*(4*f*(1-f))**.85*(.7+.3*np.sin(k*2.3+1)); Tp=Tp+sg
    rg=np.interp(ub,np.linspace(0,1,400),l1(400,20)*9+l1(400,5)*2.6*rag+l1(400,1.6)*1.2*rag); Hp=Hp+rg
    for c_,wd,dp in tears: Hp=Hp-np.where(ub<c_,np.clip(1-(c_-ub)/(wd*.35),0,1),np.clip(1-(ub-c_)/wd,0,1))**1.6*dp      # an old tear: one steep side, one curling away
    V=(Y-Tp)/(Hp-Tp); D_=Hp-Tp; px=(re-le)
    # folds as a relief: pulls that fan out of every tie, slack bows between the ties, long tubes down to the hem
    R=np.zeros_like(X); vv=V.clip(0,1.1)
    for i,u0 in enumerate(tt):
        for j in range(3):
            sl=(r.rand()-.5)*.34+(j-1)*.15; wd=(.010+.075*vv*(.6+.8*r.rand()))*1.; c_=u0+sl*vv**.8; R+=np.exp(-((ub-c_)/wd)**2)*wd*px*.50*np.exp(-vv*(.6+1.6*r.rand()))
    for i in range(ties-1):
        f_=(ub-tt[i])/(tt[i+1]-tt[i]); bow=(4*f_*(1-f_)).clip(0); 
        for d in (16,34): R+=((f_>0)&(f_<1))*np.exp(-(((Y-Tp)-d*(.25+.9*bow))/(4+.10*d))**2)*(2.4+.03*d)*bow**.5
    n=int(px.mean()/fold)+1
    for i in range(n):
        u0=(i+.5+.5*(r.rand()-.5))/n; wd=(.030+.045*r.rand())*(.45+.75*vv); c_=u0+(r.rand()-.5)*.10*(vv-.5)+.012*np.sin(vv*5+r.rand()*6); R+=np.exp(-((ub-c_)/wd)**2)*wd*px*.62*np.clip((vv-.10-.25*r.rand())/.35,0,1)
    R=cv2.GaussianBlur(R.astype(np.float32),(0,0),1.1*S); gx_=cv2.Sobel(R,cv2.CV_32F,1,0,ksize=3)/8*S; gy_=cv2.Sobel(R,cv2.CV_32F,0,1,ksize=3)/8*S
    s=-(light*gx_*1.0)-gy_*.55+up(nz(9,22))*.035; ss=lambda a,b,x:(lambda z:z*z*(3-2*z))(((x-a)/(b-a)).clip(0,1))
    a1=ss(.02,.16,s); a2=ss(.26,.38,s); sh_=ss(-.10,-.34,s) if False else ss(.10,.30,-s)
    wl=(warm+(1-warm)*(ub if light>0 else 1-ub))[...,None]; dk,md,lt=(np.array(c,np.float32) for c in (dark,mid,lit_))
    C=md[None,None]*(1+.0*X[...,None]); C=C*(1-a1[...,None]*.62*wl)+lt*.55*a1[...,None]*.62*wl; C=C*(1-a2[...,None]*.75*wl)+lt*a2[...,None]*.75*wl; C=C*(1-sh_[...,None]*.85)+dk*sh_[...,None]*.85
    C*=(1-.38*np.exp(-((Y-Tp)/15).clip(0)**1.2))[...,None]                                       # shadow right under the wall edge
    C*=(1+.09*up(nz(14))+.06*up(nz(2.2,9))+.10*np.clip(up(nz(30,60)),-1,1))[...,None]           # faded brushwork, rain streaks
    ink=np.array([.0035,.0055,.0075],np.float32); ov=lambda C,m,c:C*(1-m[...,None])+c*m[...,None]
    cr=np.clip((-cv2.Laplacian(cv2.GaussianBlur(-R,(0,0),1.2*S),cv2.CV_32F,ksize=3)*S*S/4-.050)/.05,0,1)*.0
    val=np.clip((cv2.GaussianBlur(sh_,(0,0),.8*S)-cv2.GaussianBlur(sh_,(0,0),2.6*S)-.16)/.10,0,1); C=ov(C,val*.55,ink)
    for sm in seams:                                                  # welded seams follow the cloth, with their stitching
        c_=ub-sm-.006*np.sin(vv*7); C=ov(C,np.clip(1.5-np.abs(c_*px),0,1)*.65,ink); C=ov(C,np.clip(1.3-np.abs(c_*px-3.2),0,1)*.35,lt*.8)
    hd=Hp-Y; C=ov(C,np.clip(1.-np.abs(hd-11),0,1)*.7,ink); C=ov(C,np.clip(1.2-np.abs(hd-8.6),0,1)*((np.sin(X*1.5)>.1)*.28),lt)
    sx_=np.minimum(X-le,re-X); A=np.clip(sx_*1.2+.5,0,1)*np.clip((Y-Tp)*1.2+.5,0,1)*np.clip(hd*1.2+.5,0,1)
    ol=np.maximum.reduce([np.clip(2.3-sx_,0,1),np.clip(2.1-(Y-Tp),0,1),np.clip(2.5-hd,0,1)]); rim=np.clip(1.4-np.abs(hd-3.6),0,1)*a1*.7+np.clip(1.3-np.abs((re-X if light>0 else X-le)-3.4),0,1)*.5
    C=ov(C,rim*wl[...,0],lt*1.15); C=ov(C,ol*.92,ink)
    for u0 in tt:                                                      # brass eyelet, loop of rope up to a nail in the wall edge
        x_=tx[0]+u0*(tx[-1]-tx[0]); y_=np.interp(x_,tx,ty); ex=x_+(3 if u0<.5 else -3)*(u0 in (tt[0],tt[-1]))*1.5; d=np.hypot(X-ex,Y-y_-7); C=ov(C,np.clip(4.4-d,0,1),ink); C=ov(C,np.clip(3.2-d,0,1)*np.clip(d-1.2,0,1),np.array([.16,.10,.06],np.float32))
        for o in (-2.2,2.2):
            t_=((Y-(y_-9))/16).clip(0,1); d=np.abs(X-(ex+o*np.sin(np.pi*t_)+(r.rand()-.5)*.6)); m=(Y>y_-10)&(Y<y_+7); a=np.clip(1.9-d,0,1)*m; C=ov(C,a,ink); A=np.maximum(A,a); a=np.clip(1.1-d,0,1)*m; C=ov(C,a,np.array([.13,.085,.055],np.float32))
        d=np.hypot(X-ex,Y-(y_-10)); a=np.clip(2.8-d,0,1); C=ov(C,a,ink); A=np.maximum(A,a)
    g=lambda a:cv2.resize(a.astype(np.float32),(w,h),interpolation=cv2.INTER_AREA); P_=np.dstack([g(C*A[...,None]),g(A)]); return P_,g(V.astype(np.float32)),g(U.astype(np.float32)),x0,y0
class Tarp(Crop):
    def __init__(s,top,hem,seed,ties=6,dark=(.0045,.0125,.0165),mid=(.018,.041,.050),lit=(.135,.098,.078),wx=100,ph=0.,sw_=17,wv=12,wl=150.,shadow=.5,occ=None,**k):
        P_,V,U,s.x0,s.y0=_tarp(top,hem,seed,ties,dark,mid,lit,**k); cx,cy=max(0,-s.x0),max(0,-s.y0); P_,V,U=P_[cy:,cx:],V[cy:,cx:],U[cy:,cx:]; s.x0+=cx; s.y0+=cy; P_,V,U=(a[:H-s.y0,:W-s.x0] for a in (P_,V,U))
        s.P=T(P_).permute(2,0,1)[None]; s.h,s.w=P_.shape[:2]; s.Y,s.X=torch.meshgrid(torch.arange(s.h,device=dev)+s.y0+0.,torch.arange(s.w,device=dev)+s.x0+0.,indexing='ij')
        V=cv2.GaussianBlur(V.clip(0,1.35),(0,0),4); s.v=(T(V)-.04).clamp(0,1.3)**1.45; s.wx,s.ph,s.sw,s.wv,s.wl,s.sh=wx,ph,sw_,wv,wl,shadow; s.occ=None if occ is None else T(1-occ[s.y0:s.y0+s.h,s.x0:s.x0+s.w])
    def draw(s,img,t):
        q=TAU*8*t/N; g=sw(t,s.wx,.35,s.ph); e=env(t-s.wx/W*200); a=s.X*TAU/s.wl-q+1.3*s.v+s.ph; b=s.X*TAU/(s.wl*.47)-q*2+2.2*s.v
        dx=s.v*(s.sw*g+.45*s.wv*e*torch.sin(a)); dy=s.v*(-.16*s.sw*abs(g)+s.wv*e*torch.sin(a+.9)+.16*s.wv*torch.sin(b)); p=s.warp(s.X-dx,s.Y-dy)
        v=img[:,s.y0:s.y0+s.h,s.x0:s.x0+s.w]; k=1. if s.occ is None else s.occ
        if s.sh: m=F.avg_pool2d(F.pad(p[3][None,None],(9,9,9,9),mode='replicate'),19,1); m=F.avg_pool2d(F.pad(m,(9,9,9,9),mode='replicate'),19,1)[0,0]; m=torch.roll(m,(9,-12),(0,1)); m[:9]=0; m[:,-12:]=0; v.mul_(1-s.sh*(m*k)[None])
        c=p[:3]*(1+.42*s.v.clamp(0,1)*torch.cos(a+.5)*e).clamp(min=.4); v.mul_(1-p[3:]*k).add_(c*k)
