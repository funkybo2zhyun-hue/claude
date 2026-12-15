import numpy as np, cv2, sys, subprocess
from PIL import Image
import os
PKGDIR=os.path.dirname(os.path.abspath(__file__))
W,H=2640,960; T=2240; BEAT=70; FLIP=70; REV=140; BOIL=7  # 51.4 BPM ballad: flip 1 beat, redraw 2 beats
g=np.load(f'{PKGDIR}/grid.npz')
A=np.asarray(Image.open(f'{PKGDIR}/plate.png').convert('RGB')).copy()
Bp=np.asarray(Image.open(f'{PKGDIR}/alt_f8a0.png').convert('RGB')).copy()
INS=20
def rect(xs,ys,c,r,INS=INS):
    x0=xs[c]+(INS if c>0 else 0); x1=xs[c+1]-(INS if c<4 else 0)
    y0=ys[r]+(INS if r>0 else 0); y1=ys[r+1]-(INS if r<1 else 0)
    return x0,y0,x1,y1
def icon_split(tile):
    lab=cv2.cvtColor(tile,cv2.COLOR_RGB2LAB).astype(np.float32)
    h,w=tile.shape[:2]; b=14
    border=np.concatenate([lab[b:2*b].reshape(-1,3),lab[-2*b:-b].reshape(-1,3),lab[:,b:2*b].reshape(-1,3),lab[:,-2*b:-b].reshape(-1,3)])
    med=np.median(border,0)
    d=np.linalg.norm(lab-med,axis=2)
    m=(d>38).astype(np.uint8)
    m=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((5,5),np.uint8))
    m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((9,9),np.uint8))
    E=22
    mfull=m.copy()
    m[:E]=0;m[-E:]=0;m[:,:E]=0;m[:,-E:]=0
    n,lb,st,_=cv2.connectedComponentsWithStats(m)
    keep=np.zeros_like(m)
    for i in range(1,n):
        x,y,ww,hh,a=st[i]
        if a>600: keep[lb==i]=1
    ff=np.pad(keep,1).copy(); cv2.floodFill(ff,np.zeros((h+4,w+4),np.uint8),(0,0),1)
    keep=keep|(1-ff[1:-1,1:-1])
    ez=np.ones_like(m); ez[E:-E,E:-E]=0
    keep=keep|(mfull&ez&cv2.dilate(keep,np.ones((51,51),np.uint8)))
    soft=cv2.GaussianBlur(cv2.dilate(keep,np.ones((3,3),np.uint8)).astype(np.float32),(0,0),1.2)
    mr=((d>38)&(lab[...,0]<med[0]-20)).astype(np.uint8)
    mr=cv2.morphologyEx(mr,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    n2,lb2,st2,_=cv2.connectedComponentsWithStats(mr)
    spk=np.zeros_like(m)
    kd=cv2.dilate(keep,np.ones((15,15),np.uint8))
    for i in range(1,n2):
        if 12<st2[i][4]<=900:
            cm=lb2==i
            if not (kd[cm].any()): spk[cm]=1
    spk[:3]=0;spk[-3:]=0;spk[:,:3]=0;spk[:,-3:]=0
    hole=cv2.dilate(keep|spk,np.ones((17,17),np.uint8))
    low=cv2.inpaint(tile,hole*255,15,cv2.INPAINT_TELEA).astype(np.float32)
    low=cv2.GaussianBlur(low,(0,0),10)*hole[...,None]+tile.astype(np.float32)*(1-hole[...,None])
    # find bg-only patch for grain
    P=72
    hb=cv2.dilate(hole,np.ones((9,9),np.uint8))
    ii=cv2.integral(hb)
    src=[]
    for yy in range(E,h-P-E,8):
        for xx in range(E,w-P-E,8):
            src.append((ii[yy+P,xx+P]-ii[yy,xx+P]-ii[yy+P,xx]+ii[yy,xx],yy,xx))
    src.sort(); z=[s_ for s_ in src if s_[0]==0]
    src=[(a_,b_) for _,a_,b_ in (z if len(z)>=8 else src[:max(8,len(src)//10)])]
    tf=tile.astype(np.float32)
    fill=low.copy()
    r=np.random.default_rng(h*w)
    win=np.outer(np.hanning(P),np.hanning(P)).astype(np.float32)**0.6
    ys,xs=np.nonzero(hole)
    lowb=cv2.GaussianBlur(low,(0,0),20)
    for _ in (range(int(len(ys)/(P*P)*10)+60) if len(ys) else []):
        sy,sx=src[r.integers(len(src))]
        j=r.integers(len(ys)); ty=min(max(ys[j]-P//2,0),h-P); tx=min(max(xs[j]-P//2,0),w-P)
        pt=tf[sy:sy+P,sx:sx+P]
        pt=pt-pt.mean((0,1))+lowb[ty+P//2,tx+P//2]
        g_=fill[ty:ty+P,tx:tx+P]; fill[ty:ty+P,tx:tx+P]=g_*(1-win[...,None])+pt*win[...,None]
    hs=cv2.GaussianBlur(hole.astype(np.float32),(0,0),4)[...,None]
    bg=fill*hs+tf*(1-hs)
    bg=np.clip(bg,0,255).astype(np.uint8)
    return bg,np.clip(soft,0,1),keep
OUTER=[(0,0),(1,0),(3,0),(4,0),(0,1),(1,1),(3,1),(4,1)]
BMAP={(0,0):(1,1),(1,0):(3,1),(3,0):(4,0),(4,0):(1,0),(0,1):(2,1),(1,1):(0,0),(3,1):(2,0),(4,1):(4,1)}
cells={}
Lp=cv2.cvtColor(A,cv2.COLOR_RGB2LAB)[...,0].astype(np.float32)
def inner_edge(c,r,side):
    xs,ys=g['ax'],g['ay']
    X0,X1,Y0,Y1=xs[c],xs[c+1],ys[r],ys[r+1]
    if side in('l','r'):
        band=Lp[int(Y0+(Y1-Y0)*.2):int(Y0+(Y1-Y0)*.8)]
        ref=np.median(band[:,int(X0+60):int(X1-60)])
        prof=[np.median(band[:,int(x)]) for x in (range(int(X0),int(X0)+45) if side=='l' else range(int(X1)-1,int(X1)-46,-1))]
    else:
        band=Lp[:,int(X0+(X1-X0)*.2):int(X0+(X1-X0)*.8)]
        ref=np.median(band[int(Y0+60):int(Y1-60)])
        prof=[np.median(band[int(y)]) for y in (range(int(Y0),int(Y0)+45) if side=='t' else range(int(Y1)-1,int(Y1)-46,-1))]
    dark=[i for i,v in enumerate(prof) if v<ref*0.6]
    k=(max(dark)+1 if dark else 8)-3
    return max(4,min(k,30))
def trimB(u0,v0,u1,v1):
    lab=cv2.cvtColor(Bp[v0:v1,u0:u1],cv2.COLOR_RGB2LAB).astype(np.float32)
    h,w=lab.shape[:2]
    ring=np.concatenate([lab[40:80].reshape(-1,3),lab[-80:-40].reshape(-1,3),lab[:,40:80].reshape(-1,3),lab[:,-80:-40].reshape(-1,3)])
    med=np.median(ring,0)
    d=np.linalg.norm(lab-med,axis=2)
    cm=np.median(d[h//5:4*h//5],0); rm=np.median(d[:,w//5:4*w//5],1)
    def cut(p):
        k=0
        while k<40 and p[k]>22: k+=1
        return k+(2 if k else 0)
    return u0+cut(cm),v0+cut(rm),u1-cut(cm[::-1]),v1-cut(rm[::-1])
Lp=cv2.cvtColor(A,cv2.COLOR_RGB2LAB)[...,0]
band=np.zeros((H,W),np.uint8)
for x in g['ax'][1:-1]: band[:,int(x)-28:int(x)+28]=1
for y in g['ay'][1:-1]: band[int(y)-28:int(y)+28]=1
LM=cv2.GaussianBlur(((Lp<80)&(band>0)).astype(np.float32),(0,0),0.8)[...,None]
AF=A.astype(np.float32)
for c,r in OUTER:
    x0,y0,x1,y1=rect(g['ax'],g['ay'],c,r,INS=4)
    ta=A[y0:y1,x0:x1].copy()
    bc,br=BMAP[(c,r)]
    u0,v0,u1,v1=rect(g['bx'],g['by'],bc,br,INS=22)
    tb=cv2.resize(Bp[v0:v1,u0:u1],(x1-x0,y1-y0),interpolation=cv2.INTER_AREA)
    fa=icon_split(ta); fb=icon_split(tb)
    cells[(c,r)]=dict(r=(x0,y0,x1,y1),A=(ta,)+fa,B=(tb,)+fb)
    Image.fromarray(fa[0]).save(f'{PKGDIR}/bgA_{c}{r}.png'); Image.fromarray((fa[1]*255).astype(np.uint8)).save(f'{PKGDIR}/mA_{c}{r}.png')
    Image.fromarray(fb[0]).save(f'{PKGDIR}/bgB_{c}{r}.png'); Image.fromarray((fb[1]*255).astype(np.uint8)).save(f'{PKGDIR}/mB_{c}{r}.png')
# static base: A with outer card areas replaced each frame
base=A.copy()
ink=np.array([38,26,26],np.float32)
rng=np.random.default_rng(7)
# schedule
# slow beats (32/loop): one card per 3 beats, chorus beat 16 = all cards flip together
IND=[1,4,7,10,20,23,26,29]
order=[(0,0),(4,1),(1,1),(3,0),(4,0),(0,1),(3,1),(1,0)]
events={k:[] for k in OUTER}
for b,k in zip(IND,order): events[k].append(b*BEAT)
for k in OUTER: events[k].append(16*BEAT)
for k in OUTER: events[k].sort()
print({k:[e//BEAT for e in v] for k,v in events.items()},file=sys.stderr)
# reveal order fields
def order_field(m,seed):
    h,w=m.shape; yy,xx=np.mgrid[0:h,0:w]
    r=np.random.default_rng(seed)
    if m.sum()==0: return np.zeros((h,w),np.float32)
    nz=cv2.GaussianBlur(r.random((h,w)).astype(np.float32),(0,0),3); nz=(nz-nz.min())/(np.ptp(nz)+1e-6)
    # angular sweep around icon centre = hand tracing the outline
    ys,xs=np.nonzero(m); cy,cx=ys.mean(),xs.mean()
    a0=r.uniform(0,2*np.pi)
    ang=((np.arctan2(yy-cy,xx-cx)-a0)%(2*np.pi))/(2*np.pi)
    dist=cv2.distanceTransform(m.astype(np.uint8),cv2.DIST_L2,5)
    edge=(dist<11)
    ang=ang.astype(np.float32)
    # fill: scribble strokes - diagonal bands
    ang2=r.uniform(0,np.pi); band=((xx*np.cos(ang2)+yy*np.sin(ang2))/ (h+w))
    dv=band[m>0]; band=(band-dv.min())/(np.ptp(dv)+1e-6)
    st=r.random((h,w)).astype(np.float32)
    L=41; k=np.zeros((L,L),np.float32); cc=L//2
    for t_ in range(-cc,cc+1): k[int(round(cc+t_*np.sin(ang2+np.pi/2))),int(round(cc+t_*np.cos(ang2+np.pi/2)))]=1
    st=cv2.filter2D(st,-1,k/k.sum()); st=(st-st.mean())/(st.std()+1e-6)
    o=np.where(edge,0.5*ang+0.06*nz,0.52+0.40*band+0.035*st).astype(np.float32)
    return np.clip(o,0,1)
for k in OUTER:
    cells[k]['oA']=order_field(cells[k]['A'][3],(k[0]*7+k[1]*3+11))
    cells[k]['oB']=order_field(cells[k]['B'][3],(k[0]*7+k[1]*3+11)+5)
# boil fields
def boil_maps(seed):
    r=np.random.default_rng(seed)
    def f():
        n=cv2.resize(r.standard_normal((H//24+2,W//24+2)).astype(np.float32),(W,H),interpolation=cv2.INTER_CUBIC)
        return n*0.9
    yy,xx=np.mgrid[0:H,0:W].astype(np.float32)
    return xx+f(),yy+f()
BM=[boil_maps(s) for s in range(4)]
def ease(t): return 4*t**3 if t<0.5 else 1-(-2*t+2)**3/2
PER=[T//4,T//5,T//6,T//8]
def icon_xf(k,f,amp):
    return 0.0,0.0  # v05: no sway/hop inside cells (재현: objects still)
def _old_icon_xf(k,f,amp):
    i=OUTER.index(k); ph=i*0.77
    ang=amp*1.8*np.sin(2*np.pi*f/(T/ (3+i%3))+ph)
    dy=amp*(4*np.sin(2*np.pi*f/(T/(4+i%2))+ph*1.3))
    # hop on own beats every 4 beats offset i
    bf=f%BEAT; bi=f//BEAT
    if (bi+i)%4==0 and bf<14: dy-=amp*7*np.sin(np.pi*bf/14)
    return ang,dy
def compose_face(face,k,f,amp,reveal):
    tile,bg,soft,hard=face
    h,w=bg.shape[:2]
    ang,dy=icon_xf(k,f,amp)
    M=cv2.getRotationMatrix2D((w/2,h/2),ang,1.0); M[1,2]+=dy
    it=cv2.warpAffine(tile,M,(w,h),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
    im=cv2.warpAffine(soft,M,(w,h),flags=cv2.INTER_LINEAR)
    if reveal is not None:
        im=im*reveal
    return (bg*(1-im[...,None])+it*im[...,None])
specks=[]
def frame(f):
    out=base.astype(np.float32)
    for k in OUTER:
        C=cells[k]; x0,y0,x1,y1=C['r']; w=x1-x0; h=y1-y0
        ev=events[k]
        n_before=sum(1 for e in ev if e<=f)  # flips started
        # current/next faces
        cur='A' if n_before%2==0 else 'B'
        evw=ev+[e-T for e in ev]
        active=[e for e in evw if e<=f<e+FLIP]
        revs=[e for e in evw if e+FLIP<=f<e+FLIP+REV]
        if active:
            e=active[0]; t=(f-e)/FLIP; th=np.pi*ease(t)
            frm='A' if (n_before-1)%2==0 else 'B'; to='B' if frm=='A' else 'A'
            if th<np.pi/2: face=compose_face(C[frm],k,f,0.0,None)
            else: face=compose_face(C[to],k,f,0.0,np.zeros((h,w),np.float32))
            sc=0.55+0.45*abs(np.cos(th)); lift=1+0.04*np.sin(th)
            # sub-pixel card: float scale + float centre (integer resize made the whole face jump by 1 px)
            cwf=w*sc*lift; chf=h*lift
            sx=cwf/w; sy=chf/h
            sh=0.15*np.sin(th)
            grad=np.linspace(1,1-sh,w,dtype=np.float32) if th<np.pi/2 else np.linspace(1-sh,1,w,dtype=np.float32)
            face=face*(0.72+0.28*sc)*grad[None,:,None]
            cx=(x0+x1)/2; cy=(y0+y1)/2
            M=np.float32([[sx,0,cx-cwf/2-x0+0.5*sx-0.5],[0,sy,cy-chf/2-y0+0.5*sy-0.5]])
            # canvas = cell plus margin for the lift
            mg=int(np.ceil(h*0.03))+2
            M2=M.copy(); M2[0,2]+=mg; M2[1,2]+=mg
            sig=0.5*max(0.0,1/sx-1)
            if sig>0.05: face=cv2.GaussianBlur(face.astype(np.float32),(0,0),sigmaX=sig,sigmaY=0.01)
            fw=cv2.warpAffine(face.astype(np.float32),M2,(w+2*mg,h+2*mg),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
            fm=cv2.warpAffine(np.ones((h,w),np.float32),M2,(w+2*mg,h+2*mg),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
            out[y0:y1,x0:x1]=C["A"][1].astype(np.float32)*0.62+ink*0.12
            a0=max(x0-mg,0); b0=max(y0-mg,0); a1=min(x1+mg,W); b1=min(y1+mg,H)
            sub=out[b0:b1,a0:a1]; fwc=fw[b0-(y0-mg):b1-(y0-mg),a0-(x0-mg):a1-(x0-mg)]; fmc=fm[b0-(y0-mg):b1-(y0-mg),a0-(x0-mg):a1-(x0-mg)][...,None]
            out[b0:b1,a0:a1]=sub*(1-fmc)+fwc*fmc
        elif revs:
            e=revs[0]; t=(f-e-FLIP)/REV
            p=1-(1-min(1,t))**1.6
            o=C['o'+cur]; rv=np.clip((p*1.08-o)/0.03,0,1).astype(np.float32)
            amp=min(1,t*0.7)
            face=compose_face(C[cur],k,f,amp*0.0,rv)
            out[y0:y1,x0:x1]=face
            # chalk specks at frontier
            fr=(np.abs(p*1.15-o-0.04)<0.03)&(C[cur][3]>0)
            ys,xs=np.nonzero(fr)
            if len(ys):
                rr=np.random.default_rng(f*13+OUTER.index(k))
                idx=rr.choice(len(ys),size=min(10,len(ys)),replace=False)
                for j in idx:
                    col=C[cur][0][ys[j],xs[j]].astype(np.float32)
                    specks.append([x0+xs[j],y0+ys[j],rr.uniform(-0.6,0.6),rr.uniform(0.3,1.2),rr.uniform(1.5,3.2),col,f])
        else:
            # settled: sway amount ramps in after reveal
            lastend=max([e+FLIP+REV for e in ev if e+FLIP+REV<=f]+[e+FLIP+REV-T for e in ev])
            amp=min(1,(f-lastend)/60)
            # also ramp out before next flip
            nxt=min([e for e in ev if e>f]+[e+T for e in ev]); amp=min(amp,max(0,(nxt-f)/40))
            # wrap: cell at frame 0 continuing from end of loop
            out[y0:y1,x0:x1]=compose_face(C[cur],k,f,amp,None)
    # specks
    keep=[]
    for s in specks:
        age=(f-s[6])%T
        if age>18: continue
        x=s[0]+s[2]*age; y=s[1]+s[3]*age+0.04*age*age
        a=1-age/18
        cv2.circle(out,(int(x),int(y)),int(s[4]),tuple(float(v) for v in s[5]),-1,lineType=cv2.LINE_AA) if a>0.5 else None
        keep.append(s)
    specks[:]=keep
    out=out.astype(np.float32)*(1-LM)+AF*LM
    mx,my=BM[(f//BOIL)%4]
    pass  # no boil (재현: 아지랑이)
    return np.clip(out,0,255).astype(np.uint8)
if __name__=='__main__':
    a,b=int(sys.argv[1]),int(sys.argv[2])
    mode=sys.argv[3]
    if mode=='test':
        for f in range(a,b):
            Image.fromarray(frame(f)).save(f'{PKGDIR}/t_{f:05d}.png')
    else:
        p1=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r','60','-i','-','-c:v','ffv1','-level','3','-pix_fmt','yuv444p',f'{PKGDIR}/part_{a:05d}.mkv'],stdin=subprocess.PIPE)
        for f in range(a-20,a): frame(f%T)
        for f in range(a,b):
            p1.stdin.write(frame(f).tobytes())
            if f%100==0: print(f,file=sys.stderr,flush=True)
        p1.stdin.close(); p1.wait()
