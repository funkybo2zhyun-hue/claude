# v58 painted steam: the solver only drives the motion. What lands on screen is drawn like an animation background:
# heavy blur (wider with height), 3 soft tone steps, dissolving tops, light only on the lit side, and a hard cap over sign lettering.
def gk(s):
    r=int(3*s+1); x=torch.arange(-r,r+1,device=dev)+0.; k=torch.exp(-x*x/(2*s*s)); return k/k.sum(),r
def gb(p,s):     # p: C,h,w
    k,r=gk(s); p=F.conv2d(F.pad(p[:,None],(0,0,r,r)),k[None,None,:,None]); return F.conv2d(F.pad(p,(r,r,0,0)),k[None,None,None,:])[:,0]
ssP=lambda a,b,x: ((x-a)/(b-a)).clamp(0,1)**2*(3-2*((x-a)/(b-a)).clamp(0,1))
SIGN=np.zeros((H,W),np.float32)
for p,e in (((1566,428),(1676,428),(1676,560),(1566,560)),6),(((1548,0),(1796,0),(1796,425),(1548,425)),8),(((1822,712),(2034,615),(2034,735),(1822,815)),8),(((2020,425),(2148,340),(2148,560),(2020,610)),8),(((1800,30),(2160,30),(2160,180),(1800,180)),8),(((500,190),(812,190),(812,470),(500,470)),8),(((850,345),(935,425),(935,690),(850,600)),8),(((897,697),(966,697),(966,862),(897,862)),8):
    SIGN=np.maximum(SIGN,cv2.GaussianBlur(Q(*p),(0,0),e))
class Paint:
    # x,yb: where the simulated pot centre / floor lands; sx: centre column in the field; ws,hs: px per cell; wid,lean: functions of height 0..1 (over Ht px)
    def __init__(s,f,x,yb,sx,ws,hs_,Ht,shift,flip,wid,lean,blur,gain,bands,amax,fade,tint,lum_,cap,occ=None,lim=None,lit=(.25,1.),side=(1.,1.)):
        a=np.load(f,mmap_mode='r'); s.n=a.shape[0]; s.a=torch.tensor(np.array(a),device=dev); nz,nx=a.shape[2:]; s.sh=shift; s.flip=flip; s.blur=blur; s.gain=gain; s.bands=bands; s.amax=amax; s.side=side
        if flip: sx=nx-1-sx
        hw=nx*ws*1.1+abs(float(lean(np.float32(1.))))
        s.cx0,s.cx1=max(0,int(x-hw))//2*2,min(W,int(x+hw))//2*2; s.cy0,s.cy1=max(0,int(yb-Ht))//2*2,min(H,int(yb))//2*2
        Y,X=np.mgrid[s.cy0:s.cy1,s.cx0:s.cx1].astype(np.float32); hp=(yb-Y)/Ht; s.hp=T(hp)
        u=sx+(X-x-lean(hp))/(ws*wid(hp)); v=nz-1-(yb-Y)/hs_
        s.gr=torch.stack([T((u+.5)/nx*2-1),T((v+.5)/nz*2-1)],-1)[None]
        m=np.clip(np.minimum(u,nx-1-u)/26,0,1); m=m*m*(3-2*m)*fade(hp,X,Y)
        if lim: q=np.clip((X-lim[0])/(lim[1]-lim[0]),0,1); m=m*q*q*(3-2*q)
        if occ is not None: m=m*(1-occ[s.cy0:s.cy1,s.cx0:s.cx1])
        s.m=T(m); s.cap=T(1-(1-cap)*SIGN[s.cy0:s.cy1,s.cx0:s.cx1])
        zz=torch.arange(nz,device=dev)+0.; s.zb=(1-zz/(nz-1))[None,:,None]
        pad=F.pad(LMt[None],(60,60,60,60),mode='replicate')[0]; hh,ww=s.cy1-s.cy0,s.cx1-s.cx0
        cr=lambda dx,dy: F.interpolate(pad[None,:,60+(s.cy0+dy)//2:60+(s.cy0+dy)//2+hh//2,60+(s.cx0+dx)//2:60+(s.cx0+dx)//2+ww//2],size=(hh,ww),mode='bilinear')[0]
        Ls=gb(.45*cr(0,0)+.35*cr(60,0)+.35*cr(-60,0)+.5*cr(0,70),14.); l=(Ls*T((.2126,.7152,.0722))[:,None,None]).sum(0)
        s.key=lit[0]+(lit[1]-lit[0])*ssP(.04,.42,l)                # unlit side almost vanishes
        c=Ls/(l[None]+.06); c=c/(c.max(0)[0][None]+1e-3); s.col=(.40*c+.60*T(tint)[:,None,None])*lum_*(.45+.55*ssP(.04,.5,l))
        s.cr=cr; s.last=None
    def draw(s,img,t,G):
        k=(t/2+s.sh)%s.n; i=int(k); f=k-i; p=s.a[i].float()*(1-f)+s.a[(i+1)%s.n].float()*f
        if s.flip: p=p.flip(2)[[0,2,1,3]]
        b0,b1,b2=gb(p,s.blur[0]),gb(p,s.blur[1]),gb(p,s.blur[2]); h=s.zb
        w1=ssP(.05,.45,h); w2=ssP(.45,.95,h); p=(b0*(1-w1)+b1*w1)*(1-w2)+b2*w2
        p=F.grid_sample(p[None],s.gr,mode='bicubic',padding_mode='zeros',align_corners=False)[0].clamp(min=0)
        d=1-torch.exp(-p[0]*s.gain)
        sl=(p[1]*s.side[0]+p[2]*s.side[1])/(p[0]+.02)             # which side of a fold faces the lanterns
        e=.5+.5*s.hp                                              # steps melt together as it climbs
        al=0
        for th,wd,a in s.bands: al=al+a*ssP(th-wd*e,th+wd*e,d)
        al=al*s.amax*s.m*s.key*(.72+.5*ssP(.15,.8,sl)); al=al*s.cap
        g=G[:,s.cy0:s.cy1,s.cx0:s.cx1]; R=s.col*(.85+.3*ssP(.15,.8,sl))*g
        s.last=al; v=img[:,s.cy0:s.cy1,s.cx0:s.cx1]; v.mul_(1-al).add_(R*al)
BA=((.12,.11,.32),(.34,.12,.34),(.60,.13,.34))
warm=(1.,.54,.41)
topf=lambda a,b: (lambda h,X,Y: np.clip((b-h)/(b-a),0,1)**1.4*np.clip((h-.0)/.03,0,1)*cone(h,X))
def cone(h,X): q=np.clip((1664+95+330*np.clip(h,0,1)**.8-X)/(40+110*np.clip(h,0,1)),0,1); return q*q*(3-2*q)
_o=1-(1-potm)*(1-.5*lanm)
A=Paint('tmp/P_p.npy',1664,955,112,3.0,3.3,690,0,True,lambda h:.95+.85*np.clip(h,0,1),lambda h:70*np.clip(h,0,1)+50*np.clip(h,0,1)**2,(2.6,5.0,9.),1.5,BA,.60,topf(.45,1.),warm,.95,.40,occ=_o,lim=(1562,1625),side=(.6,1.2))
A2=Paint('tmp/R_p.npy',1664,955,112,3.0,3.3,690,900,True,lambda h:.9+.6*np.clip(h,0,1),lambda h:60*np.clip(h,0,1)+50*np.clip(h,0,1)**2,(2.0,4.6,9.),1.7,BA,.52,topf(.22,.80),warm,1.2,.40,occ=_o,lim=(1562,1610),side=(.6,1.2))
boxm=cv2.GaussianBlur(Q((533,874),(540,867),(648,867),(655,874),(655,960),(533,960)),(0,0),.8)   # steam leaves a vent behind this box
B_=Paint('tmp/S_p.npy',612,884,64,1.7,1.75,236,500,False,lambda h:.95+1.*np.clip(h,0,1),lambda h:46*np.clip(h,0,1),(2.2,3.6,6.),1.5,BA,.40,topf(.2,1.),(1.,.50,.40),.85,.30,occ=boxm,lit=(.45,1.))
