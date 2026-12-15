import numpy as np, cv2, sys, subprocess
from PIL import Image
import os
PKGDIR=os.path.dirname(os.path.abspath(__file__))
W,H=2640,960; T=2240; BEAT=70   # 51.4 BPM ballad pulse, 32 beats/loop, chorus = beat 16
BG=np.asarray(Image.open(f'{PKGDIR}/bg.png').convert('RGB')).astype(np.float32)
AL=dict(np.load(f'{PKGDIR}/alpha.npz'))
INK=np.array([30,24,24],np.float32)
def move(a,dx,dy,sc=1.0):
    ys,xs=np.nonzero(a>0.01); cx,cy=(xs.min()+xs.max())/2,(ys.min()+ys.max())/2
    M=cv2.getRotationMatrix2D((cx,cy),0,sc); M[0,2]+=dx; M[1,2]+=dy
    return cv2.warpAffine(a,M,(W,H),flags=cv2.INTER_LINEAR)
AL['plus']=move(AL['plus'],176,0,0.85)     # off the 1520 fold, out of the centre face
AL['n1']=move(AL['n1'],-80,0); AL['n2']=move(AL['n2'],-100,0); AL['n3']=move(AL['n3'],-170,0)
yy,xx=np.mgrid[0:H,0:W].astype(np.float32)
rng=np.random.default_rng(3)
def nz(s=2): n=cv2.GaussianBlur(rng.standard_normal((H,W)).astype(np.float32),(0,0),s); return n/np.abs(n).max()
def box(a):
    ys,xs=np.nonzero(a>0.01); return xs.min(),ys.min(),xs.max()+1,ys.max()+1
def lin(v,m): lo,hi=v[m].min(),v[m].max(); return np.clip((v-lo)/(hi-lo+1e-6),0,1)
# strokes: list of (alpha, order 0..1)
SYM={}
def own_stroke(m,ang,cx,cy,excl_halfw):
    """pixels of the stroke running along angle ang (deg) through (cx,cy): per-u band of the stroke's own
    thickness measured away from the crossing, interpolated across it."""
    t=np.deg2rad(ang); u=(xx-cx)*np.cos(t)+(yy-cy)*np.sin(t); v=-(xx-cx)*np.sin(t)+(yy-cy)*np.cos(t)
    sel=m&(np.abs(v)<80)
    ui=np.round(u[sel]).astype(int); vi=v[sel]
    lo_u,hi_u=ui.min(),ui.max(); n=hi_u-lo_u+1
    top=np.full(n,np.nan); bot=np.full(n,np.nan)
    for k_ in range(n):
        uu=lo_u+k_
        if abs(uu)<excl_halfw: continue
        vv=vi[ui==uu]
        if len(vv)>2: top[k_]=np.percentile(vv,2); bot[k_]=np.percentile(vv,98)
    idx=np.arange(n); ok=~np.isnan(top)
    top=np.interp(idx,idx[ok],top[ok]); bot=np.interp(idx,idx[ok],bot[ok])
    top=cv2.GaussianBlur(top[None].astype(np.float32),(0,0),6)[0]; bot=cv2.GaussianBlur(bot[None].astype(np.float32),(0,0),6)[0]
    uc=np.clip(np.round(u).astype(int)-lo_u,0,n-1)
    inside=(v>=top[uc]-3)&(v<=bot[uc]+3)&(u>=lo_u-2)&(u<=hi_u+2)
    cen=(top+bot)/2
    return m&inside, u, (lo_u,cen)
def width_across(m,ang,cx,cy):
    t=np.deg2rad(ang); v=-(xx-cx)*np.sin(t)+(yy-cy)*np.cos(t); u=(xx-cx)*np.cos(t)+(yy-cy)*np.sin(t)
    sel=m&(np.abs(u)>60)&(np.abs(v)<np.abs(u)*0.5); return np.percentile(np.abs(v[sel]),95)+8
def cross(a,ang1,ang2,cx,cy):
    m=a>0.05
    w2=width_across(m,ang2,cx,cy); w1=width_across(m,ang1,cx,cy)
    s1,u1,C1=own_stroke(m,ang1,cx,cy,w2); s2,u2,_=own_stroke(m,ang2,cx,cy,w1)
    # crossing zone of stroke 1: don't cut the overlap out of the merged ink (that gives a solid block with
    # straight edges). Stroke 1 there carries its OWN crayon texture, transplanted from the part of the same
    # stroke just before the crossing; stroke 2 later covers the whole crossing with the original ink.
    t=np.deg2rad(ang1); R=w2+8
    t2=np.deg2rad(ang1+90); v1=(xx-cx)*np.cos(t2)+(yy-cy)*np.sin(t2)
    # mirror each half of the crossing onto the stroke just outside it (left half <- left arm, right half <- right arm)
    lo1,cen1=C1
    def cat(uu): return np.interp(uu,np.arange(len(cen1))+lo1,cen1)
    cu=cat(u1)
    def smp(dl):   # sample the stroke at u+dl, shifted across so its centre line meets this u's centre line
        dv=cat(u1+dl)-cu
        return cv2.remap(a,(xx+dl*np.cos(t)-dv*np.sin(t)).astype(np.float32),(yy+dl*np.sin(t)+dv*np.cos(t)).astype(np.float32),cv2.INTER_LINEAR)
    shL=smp(-2*R-2*u1); shR=smp(2*R-2*u1)
    jag=cv2.GaussianBlur(np.random.default_rng(11).standard_normal((H,W)).astype(np.float32),(0,0),3); jag/=np.abs(jag).max()
    wR=np.clip((u1+10*jag)/3+0.5,0,1)
    sh=(shL*(1-wR)+shR*wR)*(np.abs(v1)<80)
    r=np.clip((R-np.abs(u1)-10*jag)/3+0.5,0,1)            # 1 inside crossing, ramps to 0 just outside it
    a1=a*s1*(1-r)+sh*r
    s2m=(s2|(m&~s1))|(r>0)&m
    return [(a1,lin(u1,s1|(r>0))),(a*s2m,lin(u2,s2m))]
a=AL['tall']; m=a>0.05; x0,y0,x1,y1=box(a)
col=np.median(xx[m&(yy<y0+(y1-y0)*0.5)]); by=np.median(yy[m&(np.abs(xx-col)>40)])
st,sb=cross(a,90,0,col,by)          # stem first (top->bottom), then bar
SYM['tall']=[st,sb]
for k in ['n1','n2','n3','dot14']:
    a=AL[k]; m=a>0.05; x0,y0,x1,y1=box(a); cx,cy=(x0+x1)/2,(y0+y1)/2
    o=((np.arctan2(yy-cy,xx-cx)+np.pi)/(2*np.pi))*0.8+np.clip(np.hypot(xx-cx,yy-cy)/max(x1-x0,y1-y0),0,1)*0.2
    SYM[k]=[(a,o)]
for k in ['note7','dot12']:
    a=AL[k]; m=a>0.05; SYM[k]=[(a,lin(yy,m))]
a=AL['plus']; m=a>0.05; cy=np.median(yy[m]); cx=np.median(xx[m])
SYM['plus']=cross(a,0,90,cx,cy)
a=AL['x']; m=a>0.05; x0,y0,x1,y1=box(a); cx,cy=(x0+x1)/2,(y0+y1)/2
SYM['x']=cross(a,45,-45,cx,cy)
def tipround(s,o):
    # crayon tip: pixels near the stroke edge arrive a little later than the centre -> rounded tip, not a straight cut
    m=(s>0.05).astype(np.uint8); dt=cv2.distanceTransform(m,cv2.DIST_L2,5); mx=np.percentile(dt[m>0],95)+1e-6
    return o+0.05*(1-np.clip(dt/mx,0,1))**2
GR=(lambda g:g/np.abs(g).max())(cv2.GaussianBlur(np.random.default_rng(5).standard_normal((H,W)).astype(np.float32),(0,0),1.0))
for k in SYM: SYM[k]=[(s.astype(np.float32),(tipround(s,o)+0.02*nz()).astype(np.float32)) for s,o in SYM[k]]
DIS=(lambda d:(d-d.min())/np.ptp(d))(cv2.GaussianBlur(rng.random((H,W)).astype(np.float32),(0,0),sigmaX=6,sigmaY=2))
DIS=0.6*DIS+0.4*xx/W
RAG=nz(1.2)
# schedule: sym -> list of (erase beat, [draw beat per stroke])
SCH={'tall':[(1,[2,3])],'n1':[(5,[6]),(27,[28])],'n2':[(5,[7]),(27,[29])],'n3':[(5,[8]),(27,[30])],
     'x':[(10,[11,12])],'plus':[(15,[16,17])],'note7':[(20,[21])],'dot12':[(20,[22])],'dot14':[(24,[25])]}
def stroke_vis(f,er,db):
    # returns (visible fraction field type, value) for a stroke given one event
    t=f/BEAT
    if er<=t<er+1: return 'erase',(t-er)
    if er+1<=t<db: return 'gone',0
    if db<=t<db+1: q=t-db; return 'draw',1-(1-q)**1.6
    return None,0
def frame(f):
    out=BG.copy()
    for k,strokes in SYM.items():
        tot=np.zeros((H,W),np.float32)
        for si,(s,o) in enumerate(strokes):
            v=s
            for er,dbs in SCH[k]:
                for off in (0,-T,T):
                    st,p=stroke_vis(f-off,er,dbs[si])
                    if st=='erase': v=s*np.clip((DIS-p*1.15+0.08)/0.12,0,1)
                    elif st=='gone': v=s*0
                    elif st=='draw': v=s*np.clip((p*1.10-o+0.02*RAG+0.012*GR)/0.004,0,1)
            tot=np.maximum(tot,v)
        out=out*(1-tot[...,None])+INK*tot[...,None]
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
