# D0 loop v01 renderer: every motion periodic in T (integer cycles)
import numpy as np,cv2,json,pickle,sys,os,subprocess,math
T=2185; BEAT=T/64.0; FPS=60
PR=pickle.load(open('stage2/prep.pkl','rb'))
J=json.load(open('elements.json',encoding='utf8')); BL=J['bulbs']
H,W=PR['H'],PR['W']; C0=PR['C']
TAU=2*np.pi
def s01(i): return ((i*0.618034+0.137)%1.0)
# ---------- params (each element its own values)
STR={ # mode1 amp/cycles, mode2 amp/cycles, gust partial, sag breathing amp/cycles, phases
 'S1':dict(a1=14.0,k1=4,a1b=3.0,k1b=7,a2=4.0,k2=8,br=2.0,kb=2,ph1=0.3,ph1b=1.9,ph2=4.1,phb=0.7,hx=0.10),
 'S2':dict(a1=22.0,k1=3,a1b=4.5,k1b=5,a2=6.0,k2=7,br=4.0,kb=2,ph1=2.2,ph1b=5.0,ph2=0.9,phb=3.3,hx=0.12,span=(56,1905)),
 'S2b':dict(a1=9.0,k1=4,a1b=2.0,k1b=9,a2=2.5,k2=8,br=2.0,kb=2,ph1=0.4,ph1b=3.1,ph2=5.2,phb=1.2,hx=0.10,span=(1905,2590)),
 'S3':dict(a1=10.0,k1=5,a1b=2.0,k1b=8,a2=3.0,k2=9,br=3.0,kb=3,ph1=4.6,ph1b=2.7,ph2=2.5,phb=5.4,hx=0.10),
}
def s_of(k,x):
    if 'span' in STR.get(k,{}): xa,xb=STR[k]['span']
    else: (xa,_),(xb,_)=PR['strings'][k]['anch']
    return np.clip((x-xa)/(xb-xa),0,1)
def disp(k,x,t):
    x=np.asarray(x,float)
    if k=='S2':   # two spans, resting on the pole at x=1905
        a=disp1('S2',x,t); b=disp1('S2b',x,t); m=x<1905
        return np.where(m,a[0],b[0]),np.where(m,a[1],b[1])
    if k=='S3':   # tied to S2 at its left end, own small sway on top
        c=np.clip((1000-x)/300,0,1)*0.4+0.6
        c=np.where(x<1905,c*np.clip((1905-x)/250,0,1),0)
        a=disp1('S2',x,t); o=disp1('S3',x,t)
        return a[0]*c+o[0],a[1]*c+o[1]
    return disp1(k,x,t)
def disp1(k,x,t):
    p=STR[k]; s=s_of(k,x); tt=TAU*t/T
    m1=p['a1']*np.sin(tt*p['k1']+p['ph1'])+p['a1b']*np.sin(tt*p['k1b']+p['ph1b'])
    m2=p['a2']*np.sin(tt*p['k2']+p['ph2'])
    br=p['br']*np.sin(tt*p['kb']+p['phb'])
    dy=(m1+br)*np.sin(np.pi*s)+m2*np.sin(2*np.pi*s)
    dx=p['hx']*(m1*np.sin(np.pi*s)+m2*np.sin(2*np.pi*s))
    return dx,dy
# ---------- bulbs
LIT=('lit','lit_low')
BP=[]
for i,b in enumerate(BL):
    sp=PR['sprites'][i]; ax,ay=b['attach']
    L=max(6.0,math.hypot(b['x']-ax,b['y']-ay))
    n=int(np.clip(round(14*math.sqrt(40.0/L)),8,20)); n=int(np.clip(n+(-1,0,1)[i%3],8,21))
    Ln=np.clip((L-10)/80,0,1)
    BP.append(dict(L=L,n=n,amp_own=2.5+2.3*Ln,ph=TAU*s01(i),kdrive=1.0+1.2*Ln,lag=int(5+8*Ln),
        string=b['string'] or 'S2',u=float(s_of(b['string'] or 'S2',b['x'])),
        gain=(0.5 if b['state']=='lit_low' else 1.0) if b['state'] in LIT else 0.0))
# drive normalisation: vertical velocity of the attach point -> degrees
def att_vel(i,t):
    b=BL[i]; k=BP[i]['string']; ax=b['attach'][0]
    _,y1=disp(k,ax,t+0.5); _,y0=disp(k,ax,t-0.5); return y1-y0
VMAX={}
for k in STR:
    if k=='S2b': continue
    v=[abs(disp(k,1300 if k!='S3' else 1230,t+0.5)[1]-disp(k,1300 if k!='S3' else 1230,t-0.5)[1]) for t in range(0,T,5)]
    VMAX[k]=max(v)
def angle(i,t):
    p=BP[i]; v=att_vel(i,t-p['lag'])/VMAX[p['string']]
    return p['amp_own']*np.sin(TAU*p['n']*t/T+p['ph'])+1.0*p["kdrive"]*v
# ---------- beat light
def beat_amp(k):
    k%=64; bar=k//4; bi=k%4
    if bi==0: return 0.18 if bar<12 else 0.19+0.02*(bar-12)
    if bi==2: return 0.18
    return 0.08
def env(tau):
    tau=np.asarray(tau,float); a=np.where(tau<0,0,np.where(tau<2,tau/2,np.exp(-(tau-2)/8.0))); return a
def pulse(u,t):
    t=t%T; d=u*BEAT; acc=0.0
    for k in range(-2,65):
        tau=t-(k*BEAT+d); 
        if -1<tau<70: acc+=beat_amp(k)*float(env(tau))
    return acc
def bright(i,t): return 1.0+BP[i]['gain']*pulse(BP[i]['u'],t)
# ---------- floor light modulation
BX=np.array([b['x'] for b in BL],float); LITI=[i for i in range(len(BL)) if BP[i]['gain']>0]
MEANP=np.mean([pulse(u,t) for u in (0.0,0.5) for t in range(0,T,3)])
xs=np.arange(W,dtype=float)
WX=np.exp(-((xs[None,:]-BX[LITI][:,None])**2)/(2*320.0**2))
def floor_mod(t):
    t=t-4
    d=np.array([(bright(i,t)-1-BP[i]['gain']*MEANP) for i in LITI])
    m=(WX*d[:,None]).sum(0)/np.maximum(WX.sum(0),1e-6)
    return np.clip(m/0.12,-1,1)*0.06
# ---------- windows
WINS=[]
import collections
wid=PR['wid']; ws=J['windows']
cand=sorted(ws,key=lambda w:-w['area_px'])
pick=[];
for w in cand:
    if all(abs(w['x']-q['x'])+abs(w['y']-q['y'])>45 for q in pick): pick.append(w)
    if len(pick)==8: break
for j,w in enumerate(pick):
    idn=int(w['id'][1:])+1
    WINS.append(dict(id=w['id'],idn=idn,start=int(T*((0.08+0.113*j)%1.0)),dur=int(FPS*(3.0+0.6*((j*5)%6))),fade=30))
WM={w['idn']:(wid==w['idn']) for w in WINS}
def win_off(w,t):
    t=t%T; s=w['start']; e=s+w['dur']; f=w['fade']
    def ramp(x): return np.clip(x,0,1)
    v=0.0
    for sh in (-T,0,T):
        tt=t-sh; v=max(v,min(ramp((tt-s)/f),ramp((e-tt)/f)))
    v=0.5-0.5*np.cos(np.pi*v); return v
# ---------- glow stamps
GL=PR['glow']; COLK=np.array([1.0,0.43,0.12],np.float32)   # ~2700K in linear light
def glow_stamp(i):
    g=GL[i]; R=int(3*g['sig'][2])+2
    y,x=np.mgrid[-R:R+1,-R:R+1].astype(np.float32)
    return R,(x,y)
# ---------- compositing helpers
def over(dst,pm,x0,y0):
    h,w=pm.shape[:2]; X0,Y0=max(0,x0),max(0,y0); X1,Y1=min(W,x0+w),min(H,y0+h)
    if X1<=X0 or Y1<=Y0: return
    s=pm[Y0-y0:Y1-y0,X0-x0:X1-x0]; d=dst[Y0:Y1,X0:X1]
    d*=(1-s[...,3:4]); d+=s[...,:3]
def tone(x):   # identity up to 0.92 (rest frame = plate), soft shoulder above so pulses never flat-clip
    k=0.92; return np.where(x>k,k+(1-k)*np.tanh((x-k)/(1-k)),x).clip(0,1)
LUT=None
def to8(x):
    x=np.clip(x,0,1); y=np.where(x<=0.0031308,12.92*x,1.055*np.power(x,1/2.4)-0.055)
    return (y*255+0.5).astype(np.uint8)
K3=np.ones((3,3),np.uint8)
def _lohi(a):
    ap=np.pad(a,((1,1),(1,1),(0,0)))
    return cv2.erode(ap,K3)[1:-1,1:-1],cv2.dilate(ap,K3)[1:-1,1:-1]
for sp in PR['sprites']: sp['lo'],sp['hi']=_lohi(sp['sp'])
for lg in PR['LGT']: lg['lo'],lg['hi']=_lohi(lg['l'])
def warp_clean(a,lo,hi,M,S):
    # Lanczos, kept inside the linear-warped local min/max (no ringing halo)
    o=cv2.warpAffine(a,M,(S,S),flags=cv2.INTER_LANCZOS4,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
    l=cv2.warpAffine(lo,M,(S,S),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
    h=cv2.warpAffine(hi,M,(S,S),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
    return np.clip(o,l,h,out=o)
def pose(i,t):
    b=BL[i]; p=BP[i]; ax,ay=b['attach']
    dx,dy=disp(p['string'],np.array([float(ax)]),t)
    th=math.radians(angle(i,t)); return ax,ay,ax+float(dx[0]),ay+float(dy[0]),math.cos(th),math.sin(th)
def place(ax,ay,px,py,c,s_,x0,y0,h,w):
    R=int(math.hypot(max(abs(x0-ax),abs(x0+w-ax)),max(abs(y0-ay),abs(y0+h-ay))))+3
    X0=int(math.floor(px))-R; Y0=int(math.floor(py))-R; S=2*R+1
    M=np.array([[c,-s_,0],[s_,c,0]],np.float64)
    M[:,2]=[px-X0-(c*(ax-x0)-s_*(ay-y0)), py-Y0-(s_*(ax-x0)+c*(ay-y0))]
    return M,X0,Y0,S
def add(dst,a,x0,y0):
    h,w=a.shape[:2]; X0,Y0=max(0,x0),max(0,y0); X1,Y1=min(W,x0+w),min(H,y0+h)
    if X1>X0 and Y1>Y0: dst[Y0:Y1,X0:X1]+=a[Y0-y0:Y1-y0,X0-x0:X1-x0]
for L in PR['strings'].values():
    L['lo']=cv2.erode(L['pm'],K3); L['hi']=cv2.dilate(L['pm'],K3)
def render(t):
    t=t%T
    img=C0.copy()
    for w in WINS:
        v=win_off(w,t)
        if v>0: m=WM[w['idn']]; img[m]=img[m]*(1-v)+PR['off'][m]*v
    fm=floor_mod(t); img*=(1+PR['wf']*fm[None,:])[...,None]
    # strings: warp each layer by its own displacement field (inverse map per column)
    for k in ['S3','S2','S1']:
        L=PR['strings'][k]; pm=L['pm']; y0=L['y0']; h=pm.shape[0]
        dx,dy=disp(k,xs,t)
        mx=np.tile((xs-dx).astype(np.float32),(h,1)); my=(np.arange(h,dtype=np.float32)[:,None]-dy[None,:].astype(np.float32))
        my=np.ascontiguousarray(my)
        wpm=cv2.remap(pm,mx,my,cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
        # anti-ringing: keep the cubic result inside the local min/max of the source
        lo=cv2.remap(L['lo'],mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
        hi=cv2.remap(L['hi'],mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
        np.clip(wpm,lo,hi,out=wpm)
        d=img[y0:y0+h]; d+=wpm
    # bulbs: pendulum about the moving attach point. pass 1 bodies (over), pass 2 light/bloom (additive)
    order=sorted(range(len(BL)),key=lambda i:BL[i]['y'])
    P_={i:pose(i,t) for i in order}; BR={i:(bright(i,t) if BP[i]['gain']>0 else 1.0) for i in order}
    for i in order:
        sp=PR['sprites'][i]; h,w=sp['sp'].shape[:2]
        M,X0,Y0,S=place(*P_[i],sp['x0'],sp['y0'],h,w)
        out=warp_clean(sp['sp'],sp['lo'],sp['hi'],M,S)
        out[...,:3]*=BR[i]; out[...,3]=np.clip(out[...,3],0,1)
        over(img,out,X0,Y0)
    for i in order:
        lg=PR['LGT'][i]; h,w=lg['l'].shape[:2]
        M,X0,Y0,S=place(*P_[i],lg['x0'],lg['y0'],h,w)
        add(img,warp_clean(lg['l'],lg['lo'],lg['hi'],M,S)*BR[i],X0,Y0)
    return to8(tone(img))
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='still':
        for t in [int(a) for a in sys.argv[2].split(',')]:
            cv2.imwrite('stage2/still_%04d.png'%t,cv2.cvtColor(render(t),cv2.COLOR_RGB2BGR))
    elif mode=='part':
        cv2.setNumThreads(1)
        a,b,fn=int(sys.argv[2]),int(sys.argv[3]),sys.argv[4]
        ff=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','%dx%d'%(W,H),'-r','60','-i','-','-c:v','ffv1','-level','3','-g','1','-slices','16',fn],stdin=subprocess.PIPE)
        thumbs=[];mad=[];prev=render(a-1).astype(np.int16)
        for t in range(a,b):
            f=render(t); ff.stdin.write(f.tobytes())
            fi=f.astype(np.int16); mad.append(float(np.abs(fi-prev).mean())); prev=fi
            thumbs.append(cv2.resize(f,(440,160),interpolation=cv2.INTER_AREA))
        ff.stdin.close(); ff.wait()
        np.savez_compressed(fn+'.qc.npz',mad=np.array(mad),thumbs=np.array(thumbs),a=a,b=b)
