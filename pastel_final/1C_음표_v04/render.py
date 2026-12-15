import numpy as np, cv2, sys, subprocess
from PIL import Image
import os
PKGDIR=os.path.dirname(os.path.abspath(__file__))
from collections import deque
W,H=2640,960; T=2240; BEAT=70; BOIL=7  # 51.4 BPM ballad pulse; BOIL=7
A=np.asarray(Image.open(f'{PKGDIR}/plate.png').convert('RGB')).astype(np.float32)
BG=np.asarray(Image.open(f'{PKGDIR}/bg.png').convert('RGB')).astype(np.float32)
LM=dict(np.load(f'{PKGDIR}/layers.npz'))
lab=cv2.cvtColor(A.astype(np.uint8),cv2.COLOR_RGB2LAB).astype(np.float32)
creamm=((lab[...,0]>150)&(lab[...,1]<155)).astype(np.float32)
creamm=cv2.GaussianBlur(cv2.dilate(creamm,np.ones((3,3),np.uint8)),(0,0),1.0)
RIM=LM['big']*creamm
BIGB=LM['big']*(1-creamm)
yy,xx=np.mgrid[0:H,0:W].astype(np.float32)
rng=np.random.default_rng(5)
def noise(s): 
    n=cv2.GaussianBlur(rng.standard_normal((H,W)).astype(np.float32),(0,0),s); return n/np.abs(n).max()
def dis():
    d=cv2.GaussianBlur(rng.random((H,W)).astype(np.float32),(0,0),2.5); return (d-d.min())/np.ptp(d)
def geodesic(mask,seeds,sc=4):
    m=cv2.resize((mask>0.3).astype(np.uint8),(W//sc,H//sc),interpolation=cv2.INTER_NEAREST)
    h,w=m.shape; D=np.full((h,w),-1.0); q=deque()
    for (x,y) in seeds:
        x//=sc;y//=sc
        ys,xs=np.nonzero(m); j=np.argmin((xs-x)**2+(ys-y)**2); D[ys[j],xs[j]]=0; q.append((ys[j],xs[j]))
    while q:
        y,x=q.popleft()
        for dy in (-1,0,1):
            for dx in (-1,0,1):
                Y,X=y+dy,x+dx
                if 0<=Y<h and 0<=X<w and m[Y,X] and D[Y,X]<0:
                    D[Y,X]=D[y,x]+(1.414 if dx and dy else 1); q.append((Y,X))
    D[D<0]=D.max()
    D=cv2.resize(D.astype(np.float32),(W,H),interpolation=cv2.INTER_LINEAR)
    return D/D.max()
# cable: bottom strand from its left end (bottom edge), top strand from the top edge
cab=LM['cable']
cb=cab.copy(); cb[:470]=0; ct=cab.copy(); ct[470:]=0
ys,xs=np.nonzero(cb>0.3); left=(xs.min(),ys[np.argmin(xs)])
o_b=geodesic(cb,[left]); ys,xs=np.nonzero(ct>0.3); top=(xs[np.argmin(ys)],ys.min())
o_t=geodesic(ct,[top])
O_CAB=np.where(yy<470,o_t,o_b)+noise(3)*0.01
D_CAB=dis()
# notes: order head(bottom) -> stem -> flag/beam (top), per note
O_N={};D_N={}
for k in ['flag','pair','small']:
    m=LM[k]; ys,xs=np.nonzero(m>0.3); y0,y1=ys.min(),ys.max()
    o=np.clip((y1-yy)/(y1-y0),0,1)
    if k=='pair':  # two heads: left head first, then right, stems, then beam
        o=np.clip((y1-yy)/(y1-y0),0,1)*0.8+np.clip((xx-xs.min())/(xs.max()-xs.min()),0,1)*0.2
    if k=='flag':  # flag note: head left-bottom, flag sweeps to right
        o=np.clip((xx-xs.min())/(xs.max()-xs.min()),0,1)
    O_N[k]=o+noise(3)*0.015; D_N[k]=dis()
O_R=np.clip((yy-0)/960,0,1)*0.6+np.clip(xx/740,0,1)*0.4+noise(3)*0.01; D_R=dis()
FO=BEAT; GAP=0
EVENTS={  # slow beat, draw beats (erase happens in the beat before)
 'cable':[(0,3),(16,3)],
 'flag':[(5,2),(24,2)],
 'pair':[(8,2),(27,2)],
 'small':[(11,2),(21,2)],
 'rim':[(13,2)],
}
def alpha_of(k,f,base,O,D):
    for b,nb in EVENTS[k]:
        for off in (0,-T,T):
            t=f-(b*BEAT+off)
            if -FO<=t<0:
                fd=(t+FO)/FO; return base*np.clip((D-fd*1.15+0.08)/0.12,0,1)
            if 0<=t<GAP: return base*0
            if GAP<=t<GAP+nb*BEAT:
                p=(t-GAP)/(nb*BEAT); p=1-(1-p)**1.5
                return base*np.clip((p*1.06-O)/0.03,0,1)
    return base
# v03: chorus event - a new cream line is drawn from the big note's head up to the small flag note (left third only)
def new_line():
    r=np.random.default_rng(21)
    P=np.array([(700,935),(860,905),(1000,800),(1035,640),(975,470),(890,330),(815,225)],np.float32)
    ts=np.linspace(0,1,len(P)); tt=np.linspace(0,1,400)
    px=np.interp(tt,ts,P[:,0]); py=np.interp(tt,ts,P[:,1])
    px=cv2.GaussianBlur(px[None],(0,0),25)[0]; py=cv2.GaussianBlur(py[None],(0,0),25)[0]
    px[0],py[0]=P[0]; 
    x0,y0,x1,y1=int(px.min()-40),int(py.min()-40),int(px.max()+40),min(H,int(py.max()+40))
    gy,gx=np.mgrid[y0:y1,x0:x1].astype(np.float32)
    best=np.full(gx.shape,1e9,np.float32); par=np.zeros(gx.shape,np.float32)
    for i in range(len(px)-1):
        a_=np.array([px[i],py[i]]); b_=np.array([px[i+1],py[i+1]]); ab=b_-a_; l2=(ab**2).sum()+1e-6
        t=np.clip(((gx-a_[0])*ab[0]+(gy-a_[1])*ab[1])/l2,0,1); qx=a_[0]+t*ab[0]; qy=a_[1]+t*ab[1]
        d=np.hypot(gx-qx,gy-qy); m=d<best; best[m]=d[m]; par[m]=(i+t[m])/(len(px)-1)
    wid=31+5*np.sin(par*7+1)+2*np.sin(par*23)
    e1=cv2.GaussianBlur(r.standard_normal(gx.shape).astype(np.float32),(0,0),1.3); e1/=e1.std()
    e2=cv2.GaussianBlur(r.standard_normal(gx.shape).astype(np.float32),(0,0),5); e2/=e2.std()
    al=np.clip((wid-best+2.2*e1+2.5*e2)/1.8,0,1)
    # broken dry-brush edge: drop-outs grow toward the edge
    edgeband=np.clip((best-(wid-9))/9,0,1)
    al*=np.clip(1-edgeband*np.clip(e1*0.6+0.5,0,1)*1.1,0,1)
    taper=np.clip(np.minimum(par/0.04,(1-par)/0.06),0,1); al*=taper
    tex=cv2.GaussianBlur(r.standard_normal(gx.shape).astype(np.float32),(0,0),1.2); tex/=tex.std()
    col=np.array([248,198,138],np.float32)
    NI=cv2.GaussianBlur(r.standard_normal((90,2400)).astype(np.float32),(0,0),sigmaX=14,sigmaY=0.8); NI/=NI.std()
    # signed side: which side of the path (use cross product with local direction approx via par gradient)
    sy_=np.clip((best*1.3).astype(int),0,89); sx_=np.clip((par*2399).astype(int),0,2399)
    st=NI[sy_,sx_]
    img=col[None,None]*(0.97+0.03*tex[...,None])
    dk=np.clip((st-1.5)/0.8,0,1)*np.clip((best-8)/14,0,1)
    img=img*(1-dk[...,None]*0.75)+np.array([60,55,70],np.float32)*dk[...,None]*0.75
    # wax skips on paper tooth + dark grain flecks like the real cable
    g_=cv2.cvtColor(BG[y0:y1,x0:x1].astype(np.uint8),cv2.COLOR_RGB2GRAY).astype(np.float32); tooth=g_-cv2.GaussianBlur(g_,(0,0),2.5)
    al*=np.clip(1-(tooth-10)/14,0.35,1)
    fl=cv2.GaussianBlur(r.standard_normal(gx.shape).astype(np.float32),(0,0),sigmaX=2.5,sigmaY=0.7); fl/=fl.std()
    img*= (0.93+0.07*np.clip(1-edgeband,0,1))[...,None]
    return dict(box=(x0,y0,x1,y1),al=al,img=img,o=par,dis=(lambda d:(d-d.min())/np.ptp(d))(cv2.GaussianBlur(r.random(gx.shape).astype(np.float32),(0,0),2.5)))
NL=new_line()
NL_T=(19,3,28,2)  # start beat, draw beats, fade start beat, fade beats
def draw_new_line(out,f):
    b0,nb,fb,fn=NL_T; x0,y0,x1,y1=NL['box']
    t=f-b0*BEAT
    if t<0 or f>=(fb+fn)*BEAT: return
    p=min(1,t/(nb*BEAT)); p=1-(1-p)**1.5
    a_=NL['al']*np.clip((p*1.04-NL['o'])/0.02,0,1)
    if f>=fb*BEAT:
        fd=(f-fb*BEAT)/(fn*BEAT); a_=a_*np.clip((NL['dis']-fd*1.15+0.08)/0.12,0,1)
    out[y0:y1,x0:x1]=out[y0:y1,x0:x1]*(1-a_[...,None])+NL['img']*a_[...,None]
def boil_maps(seed):
    r=np.random.default_rng(seed)
    def g(): return cv2.resize(r.standard_normal((H//24+2,W//24+2)).astype(np.float32),(W,H),interpolation=cv2.INTER_CUBIC)*0.9
    return xx+g(),yy+g()
BM=[boil_maps(s) for s in range(4)]
def frame(f):
    out=BG.copy()
    for k,base,O,D in [('cable',cab,O_CAB,D_CAB)]+[(k,LM[k],O_N[k],D_N[k]) for k in ['flag','pair','small']]+[('rim',RIM,O_R,D_R)]:
        al=alpha_of(k,f,base,O,D)[...,None]; out=out*(1-al)+A*al
    draw_new_line(out,f)
    al=BIGB[...,None]; out=out*(1-al)+A*al
    mx,my=BM[(f//BOIL)%4]
    pass  # no boil (재현: 아지랑이)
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
