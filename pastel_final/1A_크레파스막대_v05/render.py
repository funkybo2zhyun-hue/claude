import numpy as np, cv2, sys, subprocess
from PIL import Image
import os
PKGDIR=os.path.dirname(os.path.abspath(__file__))
W,H=2640,960; T=2240; BEAT=70; BOIL=7  # 51.4 BPM ballad pulse, 32 beats/loop, chorus=16
A=np.asarray(Image.open(f'{PKGDIR}/plate.png').convert('RGB')).astype(np.float32)
BG=np.asarray(Image.open(f'{PKGDIR}/bg2.png').convert('RGB')).astype(np.float32)
LM=dict(np.load(f'{PKGDIR}/layers.npz'))
def unit(p,q):
    v=np.array(q,float)-np.array(p,float); return v/np.linalg.norm(v)
# per crayon: axis toward tip, pivot (for rotation), tip point (crumb source), tip colour
CR={
 'blue':dict(u=unit((60,20),(720,840)),piv=(120,120),tip=(735,850),col=[(70,120,170),(60,100,150),(235,205,160)]),
 'yel': dict(u=unit((2640,700),(1840,110)),piv=(2560,640),tip=(1840,115),col=[(240,185,40),(250,200,60),(235,205,160)]),
 'blk': dict(u=unit((1890,610),(1800,880)),piv=(1845,750),tip=(1800,880),col=[(35,30,30),(50,40,40),(235,210,170)]),
 'pen': dict(u=unit((765,20),(865,360)),piv=(805,190),tip=(865,360),col=[(245,200,40),(240,185,30),(235,205,160)]),
}
def ease_out(t,p=3): return 1-(1-t)**p
# tap events (big crayons): quick push along axis then settle with one small overshoot
TAPS={'blue':[4,20,36,52],'yel':[12,28,44,60]}
# hops (small crayons): list of (beat, height)
HOPS={'pen':[(0,62),(1,26),(10,34),(16,62),(17,26),(26,34),(32,62),(33,26),(42,34),(48,62),(49,26),(58,34)],
      'blk':[(6,34),(12,58),(13,24),(22,34),(28,58),(29,24),(38,34),(44,58),(45,24),(54,34),(60,58),(61,24)]}
HOPDIR={'pen':(1,0.8),'blk':(-1,1.1)}  # rotation sign, scale
def tap_disp(f,beats):
    d=0.0
    for b in beats:
        for off in (0,-T,T):
            t=f-(b*BEAT+off)
            if 0<=t<8: d+=30*ease_out(t/8,2)
            elif 8<=t<8+70:
                s=(t-8)/70
                d+=30*(1-ease_out(s,2))*np.cos(np.pi*1.5*s)
    return d
def hop_state(f,k):
    y=0.0; rot=0.0
    sg,sc=HOPDIR[k]
    for b,h in HOPS[k]:
        for off in (0,-T,T):
            t=f-(b*BEAT+off)
            if 0<=t<30:
                s=t/30; y+=h*4*s*(1-s); rot+=sg*sc*4.0*np.sin(np.pi*s)*(h/62)
            elif 30<=t<42:
                s=(t-30)/12; y+=h*0.12*4*s*(1-s)
    return y,rot
def xform(k,f):
    c=CR[k]; u=c['u']
    i=list(CR).index(k)
    dx=dy=0.0; rot=0.0; lift=0.0
    if k in TAPS:
        s=tap_disp(f,TAPS[k])
        s+=13*np.sin(2*np.pi*(2+i)*f/T+i)+5*np.sin(2*np.pi*(5+i)*f/T+1.7*i)
        nrm=np.array([-u[1],u[0]])
        roll=0.0
        s-=42
        dx,dy=u*s+nrm*roll
        rot=0.0
    else:
        y,r=hop_state(f,k); lift=y
        dy=-y; rot=r
        s=6*np.sin(2*np.pi*(3+i)*f/T+i); nrm=np.array([-u[1],u[0]]); q=7*np.sin(2*np.pi*(2+i)*f/T+0.4*i)
        dx+=u[0]*s+nrm[0]*q; dy+=u[1]*s+nrm[1]*q
    M=cv2.getRotationMatrix2D(c['piv'],rot,1.0); M[0,2]+=dx; M[1,2]+=dy
    return M,lift
# strokes: on landing / tap, the crayon tip lays a short fresh pastel stroke that later smudges away
rng=np.random.default_rng(11)
BGL=cv2.cvtColor(BG.astype(np.uint8),cv2.COLOR_RGB2GRAY).astype(np.float32)
TOOTH=BGL-cv2.GaussianBlur(BGL,(0,0),3)
# real streak texture from the plate, per small crayon
_lab=cv2.cvtColor(A.astype(np.uint8),cv2.COLOR_RGB2LAB).astype(np.float32)
_obj=(np.linalg.norm(_lab-np.array([132,182,170],np.float32),axis=2)>30).astype(np.uint8)
_obj=cv2.morphologyEx(_obj,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
_body=np.zeros((H,W),np.uint8)
for _k in LM: _body|=(LM[_k]>0.05).astype(np.uint8)
_body=cv2.dilate(_body,np.ones((7,7),np.uint8))
STREAK_BOX={'pen':(720,60,900,420),'blk':(1840,600,1990,960)}
def streak_patch(k):
    x0,y0,x1,y1=STREAK_BOX[k]
    m=(_obj[y0:y1,x0:x1]&(1-_body[y0:y1,x0:x1])).astype(np.float32)
    m=cv2.GaussianBlur(m,(0,0),0.8)
    ys,xs=np.nonzero(m>0.5); pts=np.stack([xs,ys],1).astype(np.float32)
    mu=pts.mean(0); _,_,vt=np.linalg.svd(pts-mu,full_matrices=False); ax=vt[0]
    if ax[1]<0: ax=-ax
    ang=np.degrees(np.arctan2(ax[1],ax[0]))
    rgba=np.dstack([A[y0:y1,x0:x1],m*255]).astype(np.float32)
    big=max(x1-x0,y1-y0)*2
    M=cv2.getRotationMatrix2D((float(mu[0]),float(mu[1])),ang,1.0); M[0,2]+=big/2-mu[0]; M[1,2]+=big/2-mu[1]
    r=cv2.warpAffine(rgba,M,(big,big),flags=cv2.INTER_LINEAR)
    al=r[...,3]/255; ys,xs=np.nonzero(al>0.3)
    r=r[ys.min():ys.max()+1,xs.min():xs.max()+1]
    a8=(r[...,3]>80).astype(np.uint8); n,lb,st,_=cv2.connectedComponentsWithStats(a8)
    keep=np.zeros_like(a8)
    for i in range(1,n):
        if st[i][4]>400: keep[lb==i]=1
    r[...,3]*=cv2.GaussianBlur(cv2.dilate(keep,np.ones((3,3),np.uint8)).astype(np.float32),(0,0),1)
    return r  # streak runs along +x
SP={k:streak_patch(k) for k in STREAK_BOX}
def make_stroke(r,k,f0):
    c=CR[k]; u=c['u']; tip=np.array(c['tip'],float)
    side=r.choice([-1,1]); ang=np.deg2rad(r.uniform(10,30))*side
    d=np.array([u[0]*np.cos(ang)-u[1]*np.sin(ang),u[0]*np.sin(ang)+u[1]*np.cos(ang)])
    sp=SP[k]; L=int(r.uniform(160,220)); hs={'pen':1.7,'blk':0.85}[k]
    pt=cv2.resize(sp,(L,int(sp.shape[0]*hs)),interpolation=cv2.INTER_LINEAR)
    if r.random()<0.5: pt=pt[::-1].copy()
    h=pt.shape[0]
    xx=np.arange(L)[None].astype(np.float32)/L
    nz=cv2.GaussianBlur(r.standard_normal((h,L)).astype(np.float32),(0,0),3)*0.12
    endf=np.clip(np.minimum(xx/0.10,(1-xx)/0.28)+nz,0,1)
    pt[...,3]*=endf
    o=np.repeat(xx,h,0)+nz*0.5
    # place: patch start at tip, axis along d
    big=int(np.hypot(L,h))+8
    th=np.degrees(np.arctan2(d[1],d[0]))
    M=cv2.getRotationMatrix2D((0.0,h/2),-th,1.0)
    p0=tip+u*6
    x0=int(p0[0]-big); y0=int(p0[1]-big)
    M[0,2]+=p0[0]-x0; M[1,2]+=p0[1]-h/2-y0
    sz=(2*big,2*big)
    rgba=cv2.warpAffine(np.dstack([pt,o[...,None]]),M,sz,flags=cv2.INTER_LINEAR)
    X0,Y0=max(x0,0),max(y0,0); X1,Y1=min(x0+2*big,W),min(y0+2*big,H)
    rgba=rgba[Y0-y0:Y1-y0,X0-x0:X1-x0]
    dis=cv2.GaussianBlur(r.random(rgba.shape[:2]).astype(np.float32),(0,0),2.0); dis=(dis-dis.min())/(np.ptp(dis)+1e-6)
    hold=int(r.integers(2,4))*BEAT
    return dict(f0=f0,box=(X0,Y0,X1,Y1),al=rgba[...,3]/255,img=rgba[...,:3],o=rgba[...,4],dis=dis,hold=hold)
EV=[('pen',1*BEAT),('blk',7*BEAT),('pen',20*BEAT),('blk',25*BEAT)]
STROKES=[x for x in (make_stroke(rng,k,f0) for k,f0 in EV) if x is not None]
DRAW=BEAT; FADE=BEAT
# ---------- HERO: a crayon travels along the bottom drawing a long line; chorus: wide band sweep ----------
def cut_sprite(k,scale,recol=None):
    m=LM[k]; ys,xs=np.nonzero(m>0.02); y0,y1,x0,x1=ys.min()-4,ys.max()+5,xs.min()-4,xs.max()+5
    img=A[y0:y1,x0:x1].copy(); al=m[y0:y1,x0:x1].copy()
    if recol is not None:
        lab=cv2.cvtColor(img.astype(np.uint8),cv2.COLOR_RGB2LAB).astype(np.float32)
        yel=((lab[...,2]>165)&(lab[...,0]>120)).astype(np.float32)
        yel=cv2.GaussianBlur(yel,(0,0),1.2)[...,None]
        L=lab[...,0:1]/255.0
        tgt=np.array(recol,np.float32)*(0.55+0.75*L)
        img=img*(1-yel)+tgt*yel
        cap=((lab[...,0]<120)&(np.abs(lab[...,1]-128)<14)&(np.abs(lab[...,2]-128)<14)).astype(np.uint8)
        cap[int(cap.shape[0]*0.35):]=0
        cap=cv2.morphologyEx(cap,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
        cap=cv2.GaussianBlur(cap.astype(np.float32),(0,0),1.2)[...,None]
        tgt2=np.array(recol,np.float32)*(0.35+0.9*L)
        img=img*(1-cap)+tgt2*cap
    img=cv2.resize(img,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC)
    al=cv2.resize(al,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC)
    # tip in sprite coords: pen tip
    tip=(np.array(CR[k]['tip'],float)-[x0,y0])*scale
    ax=CR[k]['u']
    return img,np.clip(al,0,1),tip,ax
HPsrc=A[700:950,40:330]-cv2.GaussianBlur(A[700:950,40:330],(0,0),6)
def wide_strip(L,hgt,col,seed):
    r=np.random.default_rng(seed)
    g=np.zeros((hgt,L,3),np.float32); P=96; win=np.outer(np.hanning(P),np.hanning(P)).astype(np.float32)**0.7; w=np.zeros((hgt,L),np.float32)+1e-4
    for _ in range(int(L*hgt/(P*P)*8)):
        ty=int(r.integers(0,max(1,hgt-P))); tx=int(r.integers(0,L-P)); sy=int(r.integers(0,HPsrc.shape[0]-P)); sx=int(r.integers(0,HPsrc.shape[1]-P))
        hh=min(P,hgt-ty); g[ty:ty+hh,tx:tx+P]+=HPsrc[sy:sy+hh,sx:sx+P]*win[:hh,:,None]; w[ty:ty+hh,tx:tx+P]+=win[:hh]
    g=g/np.sqrt(w)[...,None]
    # streak noise along x (stroke direction)
    n=cv2.GaussianBlur(r.standard_normal((hgt,L)).astype(np.float32),(0,0),sigmaX=9,sigmaY=2.5)
    n=(n-n.mean())/n.std()
    lo=cv2.GaussianBlur(r.standard_normal((hgt,L)).astype(np.float32),(0,0),sigmaX=60,sigmaY=12); lo=lo/np.abs(lo).max()
    img=np.array(col,np.float32)[None,None]*(0.96+0.03*n[...,None]+0.06*lo[...,None])+g*0.9
    yy=np.arange(hgt,dtype=np.float32)[:,None]/hgt
    e1=cv2.GaussianBlur(r.standard_normal((1,L)).astype(np.float32),(0,0),sigmaX=25)[0]; e1=e1/np.abs(e1).max()
    e2=cv2.GaussianBlur(r.standard_normal((1,L)).astype(np.float32),(0,0),sigmaX=25)[0]; e2=e2/np.abs(e2).max()
    edge=np.minimum(yy-(0.06+0.05*e1[None]),(0.94+0.05*e2[None])-yy)
    en=cv2.GaussianBlur(r.standard_normal((hgt,L)).astype(np.float32),(0,0),sigmaX=6,sigmaY=1.5); en=en/en.std()
    al=np.clip((edge+0.025*en)/0.035,0,1)
    al*=np.clip(0.97-0.04*np.clip(n-1.5,0,None),0,1)
    return np.dstack([np.clip(img,0,255),al*255])
def long_strip(k,L,hgt,seed):
    r=np.random.default_rng(seed); sp=SP[k]
    out=np.zeros((hgt,L,4),np.float32); x=0
    while x<L:
        w=int(r.integers(140,min(260,sp.shape[1]))); c0=int(r.integers(0,sp.shape[1]-w))
        ch=cv2.resize(sp[:,c0:c0+w],(w,hgt),interpolation=cv2.INTER_LINEAR)
        if r.random()<0.5: ch=ch[::-1]
        ov=30 if x>0 else 0
        ramp=np.ones(w,np.float32)
        if ov: ramp[:ov]=np.linspace(0,1,ov)
        x0=x-ov; x1=min(x0+w,L); ww=x1-x0
        seg=out[:,x0:x1]; c=ch[:,:ww]; rr=ramp[:ww][None,:,None]
        out[:,x0:x1]=seg*(1-rr)+c*rr
        x=x1
    # chunk alpha from real strip can have holes; keep it
    return out
def path_y(x,base,amp,ph): return base+amp*np.sin(2*np.pi*x/1900+ph)+0.4*amp*np.sin(2*np.pi*x/700+2*ph)
PASSES=[ # beat start, beats to cross, direction, base y, amp, band height, strip source, crayon colour, hold beats, fade beats
 dict(b0=2, nb=4, dr=1, base=905, amp=22, hgt=44, src='wide', col=(40,92,168), hold=6, fade=2, ph=0.3, sc=1.35, seed=5),
 dict(b0=16,nb=3, dr=-1,base=862, amp=28, hgt=150,src='wide', col=(244,190,48), hold=8, fade=3, ph=1.9, sc=0.62, seed=9),
]
XS=np.arange(-260,W+260)
_g=cv2.cvtColor(BG.astype(np.uint8),cv2.COLOR_RGB2GRAY).astype(np.float32)
_t=_g-cv2.GaussianBlur(_g,(0,0),2.5)
SKIP=np.clip(1-(_t-5)/9,0.0,1).astype(np.float32)
for P in PASSES:
    P['img'],P['al'],P['tip'],_=cut_sprite('pen',P['sc'],P['col'])
    if P['src']=='wide' and P['hgt']>100:  # sideways crayon: grip point = middle of the body
        ys_,xs_=np.nonzero(P['al']>0.5); P['tip']=np.array([xs_.mean(),ys_.mean()])
    st=wide_strip(W,P['hgt'],P['col'],P['seed']) if P['src']=='wide' else long_strip(P['src'],W,P['hgt'],P['seed'])
    if P['src']=='blk':  # tint the real blue strip toward the crayon colour slightly brighter for 40 m read
        st[...,:3]=st[...,:3]*0.75+np.array(P['col'],np.float32)*0.25
    # warp strip onto the curve: for each column x, place strip column centred at path_y
    yc=path_y(np.arange(W),P['base'],P['amp'],P['ph'])
    top=int(yc.min()-P['hgt']); bot=min(H,int(yc.max()+P['hgt']))
    lay=np.zeros((bot-top,W,4),np.float32)
    yy=np.arange(top,bot)[:,None]
    v=(yy-(yc[None,:]-P['hgt']/2))
    mapx=np.repeat(np.arange(W,dtype=np.float32)[None],bot-top,0); mapy=v.astype(np.float32)
    lay=cv2.remap(st,mapx,mapy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
    # ends: ragged start
    P['lay']=lay; P['top']=top
    P['dis']=cv2.GaussianBlur(np.random.default_rng(P['seed']+1).random((bot-top,W)).astype(np.float32),(0,0),2.5)
    P['dis']=(P['dis']-P['dis'].min())/np.ptp(P['dis'])
def pass_tipx(P,f):
    t=(f-P['b0']*BEAT)/(P['nb']*BEAT)
    if t<0 or t>1: return None
    e=t  # constant drawing speed with soft start/end
    e=0.5-0.5*np.cos(np.pi*t)*0.25+ (t-0.5)*0.75
    x=-200+(W+400)*e
    return x if P['dr']>0 else W-x
def paper_hero(out,f):
    for P in PASSES:
        for off in (0,-T,T):
            ff=f-off; t0=P['b0']*BEAT; t1=(P['b0']+P['nb'])*BEAT; t2=t1+P['hold']*BEAT; t3=t2+P['fade']*BEAT
            if not (t0<=ff<t3): continue
            if ff<t1:
                tx=pass_tipx(P,ff)
                cols=np.arange(W)
                rv=np.clip(((tx-cols) if P['dr']>0 else (cols-tx))/10.0,0,1)[None]
            else: rv=1.0
            keep=1.0
            if ff>=t2:
                fd=(ff-t2)/(t3-t2); keep=np.clip((P['dis']-fd*1.15+0.08)/0.12,0,1)
            lay=P['lay']; a_=(lay[...,3]/255)*rv*keep*SKIP[P['top']:P['top']+lay.shape[0]]
            y0=P['top']; y1=y0+lay.shape[0]
            out[y0:y1]=out[y0:y1]*(1-a_[...,None])+lay[...,:3]*a_[...,None]
def top_hero(out,f):
    for P in PASSES:
        for off in (0,-T,T):
            ff=f-off; tx=pass_tipx(P,ff)
            if tx is None: continue
            ty=path_y(np.array([tx]),P['base'],P['amp'],P['ph'])[0]
            # slope of path
            dy=path_y(np.array([tx+5]),P['base'],P['amp'],P['ph'])[0]-ty
            pa=np.degrees(np.arctan2(dy,5.0))
            img,al,tip,_=P['img'],P['al'],P['tip'],None
            # sprite axis (tip direction) of pen is ~ (0.28,0.96); rotate so tip points down-forward ~ 60deg from path
            base_ang=np.degrees(np.arctan2(CR['pen']['u'][1],CR['pen']['u'][0]))
            want=((pa+62) if P['dr']>0 else (pa+180-62)) if P['hgt']<=100 else (pa+90+8*np.sin(2*np.pi*ff/40.0)) if P['hgt']>100 else ((pa+62) if P['dr']>0 else (pa+180-62))
            rot=base_ang-want
            wob=2.0*np.sin(2*np.pi*ff/17.0)+1.2*np.sin(2*np.pi*ff/7.3)
            M=cv2.getRotationMatrix2D((float(tip[0]),float(tip[1])),rot+wob,1.0)
            M[0,2]+=tx-tip[0]; M[1,2]+=ty-tip[1]+1.5*np.sin(2*np.pi*ff/9.0)
            # contact shadow
            Ms=M.copy(); Ms[0,2]+=10; Ms[1,2]+=12
            sh=cv2.GaussianBlur(cv2.warpAffine(al,Ms,(W,H)),(0,0),7)*0.35
            out*=(1-sh[...,None]*np.array([0.55,0.72,0.72],np.float32))
            im=cv2.warpAffine(img,M,(W,H),flags=cv2.INTER_LINEAR)
            aa=cv2.warpAffine(al,M,(W,H),flags=cv2.INTER_LINEAR)[...,None]
            out[:]=out*(1-aa)+im*aa
def boil_maps(seed):
    r=np.random.default_rng(seed)
    def f():
        return cv2.resize(r.standard_normal((H//24+2,W//24+2)).astype(np.float32),(W,H),interpolation=cv2.INTER_CUBIC)*0.9
    yy,xx=np.mgrid[0:H,0:W].astype(np.float32)
    return xx+f(),yy+f()
BM=[boil_maps(s) for s in range(4)]
ORDER=['blk','pen','blue','yel']
SL=dict(np.load(f'{PKGDIR}/streaks.npz'))
SO={};SD={}
yy_,xx_=np.mgrid[0:H,0:W].astype(np.float32)
for k,m in SL.items():
    u=CR[k]['u']; pr=xx_*u[0]+yy_*u[1]
    ys,xs=np.nonzero(m>0.1); pv=pr[ys,xs]; lo,hi=np.percentile(pv,1),np.percentile(pv,99)
    o=np.clip((pr-lo)/(hi-lo),0,1)
    o+=cv2.GaussianBlur(np.random.default_rng(len(k)).standard_normal((H,W)).astype(np.float32),(0,0),4)*0.04
    SO[k]=o
    d=cv2.GaussianBlur(np.random.default_rng(len(k)+7).random((H,W)).astype(np.float32),(0,0),2.5); SD[k]=(d-d.min())/np.ptp(d)
# streak redraw schedule: (beat, crayon, draw beats)
RED=[(5,'yel',2),(10,'blk',2),(13,'pen',2),(23,'blue',3),(28,'yel',2)]
FO=BEAT; GAP=0
def streak_alpha(k,f):
    a_=SL[k]
    for b,kk,nb in RED:
        if kk!=k: continue
        for off in (0,-T,T):
            t=f-(b*BEAT+off)
            if -FO<=t<0:
                fd=(t+FO)/FO; return a_*np.clip((SD[k]-fd*1.15+0.08)/0.12,0,1)
            if 0<=t<GAP: return a_*0
            if GAP<=t<GAP+nb*BEAT:
                p=(t-GAP)/(nb*BEAT); p=1-(1-p)**1.5
                return a_*np.clip((p*1.08-SO[k])/0.04,0,1)
    return a_
CRAY=np.zeros((H,W,3),np.float32); CAL=np.zeros((H,W),np.float32)
for k in ['blk','pen','blue','yel']:
    m=LM[k][...,None]; CRAY=CRAY*(1-m)+A*m; CAL=np.maximum(CAL,LM[k])
def frame(f):
    out=BG.copy()
    for k in SL:
        al=streak_alpha(k,f)[...,None]
        out=out*(1-al)+A*al
    paper_hero(out,f)
    for st in STROKES:
        for off in (0,-T,T):
            t=f-(st['f0']+off)
            if 0<=t<DRAW+st['hold']+FADE:
                p=min(1,t/DRAW); p=1-(1-p)**2
                rv=np.clip((p*1.12-st['o'])/0.06,0,1)
                fd=0 if t<DRAW+st['hold'] else (t-DRAW-st['hold'])/FADE
                keep=np.clip((st['dis']-fd)/0.15,0,1) if fd>0 else 1
                aa=(st['al']*rv*keep)[...,None]
                x0,y0,x1,y1=st['box']
                out[y0:y1,x0:x1]=out[y0:y1,x0:x1]*(1-aa)+st['img']*aa
    out=out*(1-CAL[...,None])+CRAY*CAL[...,None]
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
