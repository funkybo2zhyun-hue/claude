import numpy as np, cv2, sys, subprocess
from PIL import Image
import os
PKGDIR=os.path.dirname(os.path.abspath(__file__))
W,H=2640,960; T=2240; BEAT=70     # 51.4 BPM ballad pulse, 32 beats per loop, chorus = beat 16
P=np.asarray(Image.open(f'{PKGDIR}/plate.png').convert('RGB')).astype(np.float32)
B=np.asarray(Image.open(f'{PKGDIR}/bg.png').convert('RGB')).astype(np.float32)
Ld=np.load(f'{PKGDIR}/layers.npz')
yy,xx=np.mgrid[0:H,0:W].astype(np.float32)
rng=np.random.default_rng(7)
def nzs(sx,sy=None,seed=0):
    g=np.random.default_rng(seed).standard_normal((H,W)).astype(np.float32)
    g=cv2.GaussianBlur(g,(0,0),sigmaX=sx,sigmaY=sy or sx); return g/np.abs(g).max()
RAG=nzs(1.2,seed=1); GR=nzs(1.0,seed=2)
def lin(v,m): lo,hi=v[m].min(),v[m].max(); return np.clip((v-lo)/(hi-lo+1e-6),0,1)
def tipround(m,o,k=0.04):
    dt=cv2.distanceTransform(m.astype(np.uint8),cv2.DIST_L2,5); mx=np.percentile(dt[m],95)+1e-6
    return o+k*(1-np.clip(dt/mx,0,1))**2
DIFF=P-B
# ---- layers: (weight map fa, order o)
Fr=Ld['Fr']; far=Ld['far']
o_r=tipround(Fr,lin(xx,Fr),0.03)+0.01*nzs(2,seed=3)
def hatch(F,step=22,seed=4):
    # pastel hatching: tilted strokes laid one after another; each stroke runs top->bottom along its band,
    # band borders wobble and strokes start a little early/late so the front is a row of separate strokes
    s=xx+0.55*yy+5*nzs(3,seed=seed)
    b=np.floor((s-s[F].min())/step); nb=b[F].max()+1
    jit=np.random.default_rng(seed).random(int(nb)+2)
    ys=lin(yy,F)
    fr=((s-s[F].min())/step)-b            # position across the stroke 0..1
    tip=0.06*(2*fr-1)**2                  # stroke centre leads -> rounded crayon tip
    D=0.4                                 # each stroke takes 40% of the pass: several strokes grow at once
    return ((b+jit[np.clip(b,0,nb).astype(int)])/(nb+1))*(1-D)+D*ys+tip*D+0.004*nzs(1.5,seed=seed+1)
o_p=hatch(Ld['Fp']); o_o=hatch(Ld['Fo'],16,seed=9)
DIS=(lambda d:(d-d.min())/np.ptp(d))(nzs(6,2,seed=5)); DIS=0.65*DIS+0.35*xx/W
LAY={'rib':(far,o_r),'pw':(Ld['fap'],o_p),'ow':(Ld['fao'],o_o)}
AMP={'rib':0.006,'pw':0.02,'ow':0.02}   # ribbon: thin ragged edge only (wide noise left detached holes that read as black specks)
REG={k:(v[0]>0).astype(np.float32) for k,v in LAY.items()}
# events: (layer, erase beat, draw beat, draw length in beats, order range)
EV=[('rib',0,1,3,(0,1)),('rib',15,16,3,(0,1)),
    ('rib',11,12,2,(0.5,1)),('rib',21,22,2,(0,0.5)),
    ('pw',5,6,2,(0,1)),('pw',25,26,2,(0,1)),
    ('ow',8,9,2,(0,1)),('ow',28,29,2,(0,1))]
def reveal(name,f):
    fa,o=LAY[name]; r=np.ones((H,W),np.float32)
    t=f/BEAT
    for nm,eb,db,dl,(a,b) in EV:
        if nm!=name: continue
        sel=((o>=a)&(o<b)) if (a,b)!=(0,1) else np.ones((H,W),bool)
        for off in (0,-32,32):
            tt=t-off
            if eb<=tt<db:      # rub out: grain-sized hard dissolve, no grey wash
                p=tt-eb; q=1-(1-p)**1.3; back=a-0.015+(b-a+0.015)*q*1.06; v=np.clip((o-back+AMP[name]*(RAG+0.6*GR))/0.004,0,1)   # rubbed off along the same stroke path
                r=np.where(sel,np.minimum(r,v),r)
            elif db<=tt<db+dl: # draw: front runs along the stroke order, crayon-tip shaped, full strength behind it
                q=(tt-db)/dl; q=1-(1-q)**1.5
                front=a-0.015+(b-a+0.015)*q*1.06
                v=np.clip((front-o+AMP[name]*(RAG+0.6*GR))/0.004,0,1)
                r=np.where(sel,np.minimum(r,v),r)
    return r
# floor glow that belongs to the ribbon: dims where the ribbon is gone
Bl=cv2.GaussianBlur(B,(0,0),3)
ref=np.min(cv2.GaussianBlur(B,(0,0),25)[:,900:1800],axis=1)[:,None,:]
G=np.clip(Bl-ref,0,None)
wy=np.clip((yy-872)/12,0,1); wx=np.clip((xx-900)/40,0,1)*np.clip((1800-xx)/40,0,1)
G=G*(wy*wx)[...,None]
colF=Fr.sum(0).astype(np.float32)
CORE=cv2.erode((np.load(f'{PKGDIR}/rib_al.npy')>0.5).astype(np.uint8),np.ones((3,3),np.uint8))>0
def frame(f):
    out=B.copy()
    rr=None
    for k in LAY:
        r=reveal(k,f)
        if k=='rib':
            # outside the ribbon body (warm haze / shadow around it) the grain front left isolated dark velvet
            # pixels ahead of the stroke: there the reveal follows the stroke softly, as light would
            # haze/shadow around the body follows how much of the NEARBY body is drawn (normalised), so the
            # ribbon's own dark shadow never shows next to an erased or not-yet-drawn part
            cov=np.where(CFB>1e-6,cv2.GaussianBlur(r*CF,(0,0),6)/np.maximum(CFB,1e-6),1.0)
            r=np.where(CORE,r,np.clip(cov,0,1)**2)
            rr=r
        out+=DIFF*(r*REG[k])[...,None]
    # ribbon coverage per column (normalised, smoothed along x)
    num=cv2.GaussianBlur((rr*Fr).sum(0)[None].astype(np.float32),(0,0),40)[0]; den=cv2.GaussianBlur(colF[None],(0,0),40)[0]
    cov=np.where(den>1e-3,num/(den+1e-6),1.0)
    out-=G*(0.8*(1-np.clip(cov,0,1)))[None,:,None]
    return np.clip(out,0,255).astype(np.uint8)
CF=CORE.astype(np.float32); CFB=cv2.GaussianBlur(CF,(0,0),6)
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
