# clear wind-break vinyl hung from the green awning in front of the right shop window (what Korean shops put up in winter): two sheets that overlap,
# fixed along the top under the awning hem, free at the bottom. Painted film: cel-hard fold streaks, weld seams, a taped hem. It swings as cloth: 0 at the top, most at the hem.
def _film(w,h,seed,warmside):
    r=np.random.RandomState(seed); S=2; c=np.zeros((h*S,w*S),np.float32); e=np.zeros_like(c); Y,X=np.mgrid[0:h*S,0:w*S].astype(np.float32); X/=S; Y/=S; v=Y/h
    n=int(w/34)
    for i in range(n):                                  # fold streaks: hard on one side, melting on the other, tapered, not evenly spaced
        x0=(i+.5+.55*(r.rand()-.5))*w/n; lean=(r.rand()-.5)*26; a,b=sorted(r.rand(2)*np.array([.45,.55])+np.array([0,.45])); wd=(2.5+r.rand()**2*17)*(.45+.75*v); cx=x0+lean*(v-.5)+5*np.sin(v*(3+2*r.rand())+r.rand()*6)
        d=(X-cx)/wd; m=np.clip((d+1)/(2.4/wd.clip(1)),0,1)*np.clip(1-d,0,1)**1.5; t=np.clip((v-a)/.10,0,1)*np.clip((b+.12-v)/.14,0,1); c=np.maximum(c,m*t*(.35+.65*r.rand()))
        if r.rand()<.7: d2=np.abs(X-cx+wd*1.25); e=np.maximum(e,np.clip(1.5-d2,0,1)*t*.8)                         # thin dark crease beside it
    for i in range(4):                                  # faint pulls below the hanging points, each its own way
        x0=(i+.3+.5*r.rand())*w/4; sl=(r.rand()-.5)*.8; d=(X-x0-sl*Y)/(2.4+.06*Y); c=np.maximum(c,np.clip(1-np.abs(d),0,1)**1.5*np.clip(1-Y/(50+50*r.rand()),0,1)*.30)
    for i in range(4):                                  # wide soft folds between the streaks
        x0=(i+.5+.5*(r.rand()-.5))*w/4; d=(X-x0-14*(r.rand()-.5)*v)/(16+16*r.rand()); c=np.maximum(c,np.clip(1-d*d,0,1)**2*np.clip((v-.12)/.3,0,1)*(.16+.16*r.rand()))
    hem=np.clip((Y-(h-17))/1.2,0,1); seam=np.clip(1.4-np.abs(Y-h*.47),0,1); side=np.maximum(np.clip(5-X,0,1),np.clip(X-(w-5),0,1))
    ln=np.maximum.reduce([np.clip(1.6-X,0,1),np.clip(X-(w-1.6),0,1),np.clip(Y-(h-2),0,1),np.clip(1.2-np.abs(Y-(h-17)),0,1)])
    q=np.clip((X/w if warmside else 1-X/w)*.5+.75*(1-v)-.10,0,1)[...,None]; hi=np.array([.46,.60,.52],np.float32)*(1-q)+np.array([1.,.80,.50],np.float32)*q     # lamp colour near the globe, street teal low down
    film=np.array([.075,.115,.105],np.float32); A=np.full_like(c,.16); C=np.ones((*c.shape,3),np.float32)*film*A[...,None]
    def ov(C,A,col,a): a=a[...,None]; return C*(1-a)+col*a,A*(1-a[...,0])+a[...,0]
    C,A=ov(C,A,np.array([.010,.018,.022],np.float32),e); C,A=ov(C,A,hi*.62,c*.62); C,A=ov(C,A,hi*.40,np.maximum(seam*.35,side*.28)); C,A=ov(C,A,np.array([.20,.135,.055],np.float32)*(1+.6*c[...,None]),hem*.88); C,A=ov(C,A,np.array([.012,.018,.022],np.float32),ln*.85)
    f=lambda a:cv2.resize(a,(w,h),interpolation=cv2.INTER_AREA); return np.dstack([f(C),f(A)])
class Film(Crop):
    def __init__(s,x,y,w,h,seed,warmside,wx,ph,amp):
        pad=64; P_=np.zeros((h+pad,w+2*pad,4),np.float32); P_[:h,pad:pad+w]=_film(w,h,seed,warmside); s.P=T(P_).permute(2,0,1)[None]; s.h,s.w=P_.shape[:2]; s.x0,s.y0=x-pad,y
        s.Y,s.X=torch.meshgrid(torch.arange(s.h,device=dev)+y+0.,torch.arange(s.w,device=dev)+x-pad+0.,indexing='ij'); s.v=((s.Y-y-6)/(h-6)).clamp(0,1.12)**1.35; s.wx,s.ph,s.amp=wx,ph,amp
    def draw(s,img,t):
        q=TAU*8*t/N; g=sw(t,s.wx,.35,s.ph); a=s.X*TAU/230-q+1.5*s.v; b=s.X*TAU/118-q*2+2.6*s.v+s.ph
        dx=s.v*(s.amp*g+9*torch.sin(a)+2.2*torch.sin(b)); dy=s.v*(-.10*s.amp*abs(g)+6*torch.sin(a+.8)); p=s.warp(s.X-dx,s.Y-dy)
        sh=(1+.55*s.v*torch.cos(a-.4)).clamp(min=.35); y1=min(H,s.y0+s.h); x1=min(W,s.x0+s.w); n,m=y1-s.y0,x1-s.x0; p=p[:,:n,:m]; v=img[:,s.y0:y1,s.x0:x1]; v.mul_(1-p[3:]).add_(p[:3]*sh[:n,:m])
VN=[Film(2446,372,236,548,7,False,2560,.75,30),Film(2254,372,208,536,3,True,2330,.15,32)]
