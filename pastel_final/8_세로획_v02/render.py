import numpy as np, cv2, sys, subprocess
from PIL import Image
import os
PKGDIR=os.path.dirname(os.path.abspath(__file__))
W,H=2640,960; T=2240; BEAT=70  # 51.4 BPM ballad pulse (half of measured 102.9)
A=np.asarray(Image.open(f'{PKGDIR}/plate.png').convert('RGB')).astype(np.float32)
BG=np.asarray(Image.open(f'{PKGDIR}/bg3.png').convert('RGB')).astype(np.float32)
z=np.load(f'{PKGDIR}/M3.npz'); M=[z[k] for k in z.files]; z=np.load(f'{PKGDIR}/Dm3.npz'); Dm=[z[k] for k in z.files]
RES=0.0
rng=np.random.default_rng(8)
def prep(m,vertical=True,up=False):
    ys,xs=np.nonzero(m>0.02); x0,y0,x1,y1=max(xs.min()-4,0),max(ys.min()-4,0),min(xs.max()+5,W),min(ys.max()+5,H)
    mm=m[y0:y1,x0:x1]; h,w=mm.shape
    gy=np.mgrid[0:h,0:w][0].astype(np.float32)
    o=gy/h if not up else 1-gy/h
    st=cv2.GaussianBlur(rng.standard_normal((h,w)).astype(np.float32),(0,0),sigmaX=1.2,sigmaY=9); st/=st.std()
    o=o+0.025*st
    dis=cv2.GaussianBlur(rng.random((h,w)).astype(np.float32),(0,0),sigmaX=2,sigmaY=8); dis=(dis-dis.min())/np.ptp(dis)
    dis=0.55*dis+0.45*(o-o.min())/np.ptp(o)
    rs=cv2.GaussianBlur(rng.standard_normal((h,w)).astype(np.float32),(0,0),sigmaX=1.0,sigmaY=6); rs/=rs.std()
    res=np.clip((rs-0.9)/1.2,0,1)*0.35*mm   # rubbed waxy streaks left behind
    return dict(box=(x0,y0,x1,y1),m=mm,o=o,dis=dis,res=res)
S=[prep(m,up=(i%2==1)) for i,m in enumerate(M)]
DS=[prep(m) for m in Dm]
NS=len(S)
# slow beats (32 per loop). erase [b,b+1), draw [b+1,b+1+dr). chorus = beat 16
EV={i:[] for i in range(NS)}
xs=np.argsort([s['box'][0] for s in S]); L=[int(i) for i in xs]
pick=[L[k] for k in (2,15,5,18,9,12, 0,17,7,20,4)]
starts=[0,2,4,6,8,10, 20,22,24,26,28]
for i,b in zip(pick,starts): EV[i].append((b,1,3))
for i in L: EV[i].append((15,1,2))
DEV=[]
dx=np.argsort([d['box'][0] for d in DS])
for j,i in enumerate(dx): DEV.append((i,21,22+j))
def alpha(s,f,evs):
    m=s['m']
    for b0,er,dr in evs:
        ER=er*BEAT; DR=dr*BEAT; GAP=0
        for off in (0,-T,T):
            t=f-(b0*BEAT+off)
            if 0<=t<ER:
                fd=t/ER; e=np.clip((s['dis']-fd*1.1+0.05)/0.1,0,1); return np.maximum(m*e,s['res']*min(1,fd*2))
            if ER+GAP<=t<ER+GAP+DR:
                q=(t-ER-GAP)/DR; q=1-(1-q)**1.5
                return np.maximum(m*np.clip((q*1.06-s['o'])/0.03,0,1),s['res'])
    return m
def dash_alpha(i,f):
    s=DS[i]; m=s['m']
    for j,b0,b1 in DEV:
        if j!=i: continue
        for off in (0,-T,T):
            t=f-off
            if b0*BEAT<=t<(b0+1)*BEAT:
                fd=(t-b0*BEAT)/BEAT; return m*np.clip((s['dis']-fd*1.1+0.05)/0.1,0,1)
            if (b0+1)*BEAT<=t<b1*BEAT: return m*0
            if b1*BEAT<=t<(b1+1)*BEAT:
                q=(t-b1*BEAT)/(1.0*BEAT); q=1-(1-q)**2; return m*np.clip((q*1.06-s['o'])/0.05,0,1)
    return m
ALLM=np.zeros((H,W),np.float32)
for s in S+DS:
    x0,y0,x1,y1=s['box']; ALLM[y0:y1,x0:x1]=np.maximum(ALLM[y0:y1,x0:x1],s['m'])
BASE=A*(1-ALLM[...,None])+BG*ALLM[...,None]
def frame(f):
    out=BASE.copy()
    for i,s in enumerate(S):
        x0,y0,x1,y1=s['box']; a_=alpha(s,f,EV[i])[...,None]
        out[y0:y1,x0:x1]=out[y0:y1,x0:x1]*(1-a_)+A[y0:y1,x0:x1]*a_
    for i,s in enumerate(DS):
        x0,y0,x1,y1=s['box']; a_=dash_alpha(i,f)[...,None]
        out[y0:y1,x0:x1]=out[y0:y1,x0:x1]*(1-a_)+A[y0:y1,x0:x1]*a_
    return np.clip(out,0,255).astype(np.uint8)
if __name__=='__main__':
    a,b=int(sys.argv[1]),int(sys.argv[2]); mode=sys.argv[3]
    if mode=='test':
        for f in range(a,b,int(sys.argv[4]) if len(sys.argv)>4 else 1):
            Image.fromarray(frame(f)).save(f'{PKGDIR}/t_{f:05d}.png')
    else:
        p1=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r','60','-i','-','-c:v','ffv1','-level','3','-pix_fmt','yuv444p',f'{PKGDIR}/part_{a:05d}.mkv'],stdin=subprocess.PIPE)
        for f in range(a,b):
            p1.stdin.write(frame(f).tobytes())
            if f%100==0: print(f,file=sys.stderr,flush=True)
        p1.stdin.close(); p1.wait()
