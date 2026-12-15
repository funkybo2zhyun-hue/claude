import numpy as np, cv2, sys, subprocess
from PIL import Image
import os
PKGDIR=os.path.dirname(os.path.abspath(__file__))
W,H=2640,960; T=2240; BEAT=70  # 51.4 BPM ballad pulse
A=np.asarray(Image.open(f'{PKGDIR}/plate.png').convert('RGB')).astype(np.float32)
BG=np.asarray(Image.open(f'{PKGDIR}/bg.png').convert('RGB')).astype(np.float32)
z=np.load(f'{PKGDIR}/pieces.npz'); PM=[z[k] for k in z.files]
rng=np.random.default_rng(9)
PCS=[]
for i,m in enumerate(PM):
    ys,xs=np.nonzero(m>0.02); x0,y0,x1,y1=max(xs.min()-6,0),max(ys.min()-6,0),min(xs.max()+7,W),min(ys.max()+7,H)
    mm=m[y0:y1,x0:x1]; h,w=mm.shape
    dist=cv2.distanceTransform((mm>0.5).astype(np.uint8),cv2.DIST_L2,5)
    gy,gx=np.mgrid[0:h,0:w].astype(np.float32); cy,cx=gy[mm>0.5].mean(),gx[mm>0.5].mean()
    ang=(np.arctan2(gy-cy,gx-cx)+np.pi+rng.uniform(0,2*np.pi))%(2*np.pi)/(2*np.pi)
    th=rng.uniform(0.5,1.0)*np.pi; d=(gx*np.cos(th)+gy*np.sin(th)); d=(d-d[mm>0.5].min())/(np.ptp(d[mm>0.5])+1e-6)
    K=np.zeros((25,25),np.float32); cv2.line(K,(int(12-11*np.sin(th)),int(12+11*np.cos(th))),(int(12+11*np.sin(th)),int(12-11*np.cos(th))),1,1); K/=K.sum()
    st=cv2.filter2D(rng.standard_normal((h,w)).astype(np.float32),-1,K); st/=st.std()
    o=np.where(dist<16, ang*0.38, 0.45+0.5*np.clip(d+0.05*st,0,1))
    o+=cv2.GaussianBlur(rng.standard_normal((h,w)).astype(np.float32),(0,0),2)*0.01
    dis=np.clip(1-d,0,1)*0.7+0.3*(st-st.min())/np.ptp(st); dis=(dis-dis.min())/np.ptp(dis)
    PCS.append(dict(box=(x0,y0,x1,y1),m=mm,o=o.astype(np.float32),dis=dis))
# v03 slow beats: 32 per loop, chorus = beat 16. erase [b,b+1), draw [b+1,b+1+dr)
order=[int(i) for i in np.argsort([p['box'][0] for p in PCS])]
alt=[order[k] for k in [0,5,1,6,2,7,3,8,4]]
EV={i:[] for i in range(len(PCS))}
starts=[0,2,4,6,8,10, 20,22,24,26,28]
for k,b in enumerate(starts): EV[alt[k%9]].append((b,1,2 if k%2 else 3))
for i in range(len(PCS)): EV[i].append((15,1,2))
def piece_alpha(p,i,f):
    for b,er,dr in EV[i]:
        ER=er*BEAT; DR=dr*BEAT
        for off in (0,-T,T):
            t=f-(b*BEAT+off)
            if 0<=t<ER: fd=t/ER; return p['m']*np.clip((p['dis']-fd*1.1+0.05)/0.08,0,1), fd
            if ER<=t<ER+DR:
                q=(t-ER)/DR; q=1-(1-q)**1.4
                return p['m']*np.clip((q*1.05-p['o'])/0.025,0,1), 0
    return p['m'],0
def frame(f):
    out=BG.copy()
    out=A.copy()
    for i,p in enumerate(PCS):
        x0,y0,x1,y1=p['box']; al,fd=piece_alpha(p,i,f)
        full=p['m'][...,None]
        reg=A[y0:y1,x0:x1]*(1-full)+BG[y0:y1,x0:x1]*full   # piece removed
        # smudge while erasing: colour slightly dragged into paper
        if fd>0:
            sm=cv2.GaussianBlur(A[y0:y1,x0:x1],(0,0),6)
            reg=reg*(1-0.35*full*(1-fd))+sm*0.35*full*(1-fd)
        a3=al[...,None]
        out[y0:y1,x0:x1]=reg*(1-a3)+A[y0:y1,x0:x1]*a3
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
