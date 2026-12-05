import numpy as np, cv2, sys, os, subprocess
rng=np.random.default_rng(7)
TINT=None
# ---------- thin-film bubble sprite ----------
LAM=np.array([620.,540.,460.])  # nm (R,G,B)
def film_rgb(t):  # t thickness nm -> reflectance rgb (0..1)
    n=1.33
    return np.sin(2*np.pi*n*t[...,None]/LAM)**2
def bubble_sprite(R, phase, seed, wob):
    """Soft anime-style soap bubble (ref: 10CM 뮤직뱅크 LED): wide soft pale rim, faint milky fill
    brighter on one side, crescent window highlight, very subtle pink/blue tint, no rainbow line."""
    S=int(2.12*R+10); c=S/2
    y,x=np.mgrid[0:S,0:S].astype(np.float32)
    sx=1+0.03*np.sin(wob); sy=1-0.03*np.sin(wob)
    ex=(x-c)/(R*sx); ey=(y-c)/(R*sy)
    rho=np.sqrt(ex*ex+ey*ey)
    edge=np.clip((1.0-rho)*R/1.5+0.5,0,1)
    ang=np.arctan2(ey,ex)
    rw=0.16
    rim=np.clip((rho-(1-rw))/rw,0,1)**1.8*edge            # soft band brightening toward the edge
    side=np.clip(0.5+0.5*(0.55*ex+0.75*ey),0,1)          # light passes through: brighter lower-right
    fill=(0.06+0.20*side**2.5)*edge
    # crescent highlight hugging the upper-left inner rim
    cres=np.exp(-((rho-0.80)/0.07)**2)*np.clip(np.cos(ang-(-2.35)),0,1)**6*edge
    dot=np.exp(-(((ex+0.38)/0.13)**2+((ey+0.40)/0.10)**2))*edge
    cres2=np.exp(-((rho-0.84)/0.06)**2)*np.clip(np.cos(ang-0.8),0,1)**8*edge*0.45
    # very faint tint: pink one side, blue the other, slowly turning
    t=np.cos(ang-phase*0.25)
    tint=np.stack([0.97+0.03*t,np.full_like(t,0.97),1.0-0.03*t],-1)
    alpha=np.clip(fill+0.55*rim,0,1)
    col=np.ones((S,S,3),np.float32)*np.array([0.86,0.95,1.0],np.float32)*tint
    hl=np.clip(1.0*cres+0.7*dot+cres2,0,1)
    return col.astype(np.float32), alpha.astype(np.float32), hl.astype(np.float32)

def blend_patch(img, col, alpha, hl, x0, y0, blur):
    p=int(3*blur+0.05*alpha.shape[0]+6)
    col=np.pad(col,((p,p),(p,p),(0,0)),mode='edge'); alpha=np.pad(alpha,p); hl=np.pad(hl,p); x0-=p; y0-=p
    if blur>0.5:
        k=int(blur*6)|1
        col=cv2.GaussianBlur(col*alpha[...,None],(k,k),blur); alpha=cv2.GaussianBlur(alpha,(k,k),blur)
        hl=cv2.GaussianBlur(hl,(k,k),blur)
        col=col/np.maximum(alpha[...,None],1e-4)
    H,W=img.shape[:2]; h,w=alpha.shape
    xa,ya=max(0,x0),max(0,y0); xb,yb=min(W,x0+w),min(H,y0+h)
    if xa>=xb or ya>=yb: return
    sl=(slice(ya-y0,yb-y0),slice(xa-x0,xb-x0))
    a=alpha[sl][...,None]; reg=img[ya:yb,xa:xb]
    # bubble = mostly additive reflection over the background (screen) + slight brighten
    out=1-(1-reg)*(1-col[sl]*a)
    out=1-(1-out)*(1-hl[sl][...,None]*0.8)
    img[ya:yb,xa:xb]=out

def snow_sprite(R):
    S=int(2*R+6); c=S/2; y,x=np.mgrid[0:S,0:S]
    d=np.sqrt((x-c)**2+(y-c)**2)/R
    return np.clip(1.15-d,0,1)**1.6

def render(bg_path, out, W=2640, H=960, L=2240, fps=60, seed=3, tint=None, prism=False):
    BEATS=64; BF=L/BEATS
    global SC; SC=W/1320
    bg=cv2.imread(bg_path)[:,:,::-1].astype(np.float32)/255
    bg=cv2.resize(bg,(W,H),interpolation=cv2.INTER_AREA)
    global ENV; ENV=FILM.make_env(bg)
    g=np.random.default_rng(seed)
    # Real soap-bubble motion: very light, so each one is pushed around by soft air currents:
    # slow drift with its own speed and heading, meandering curves that speed up/slow down,
    # a slight sink (the film is heavier than air), shape wobble; no two bubbles move alike.
    bubs=[]
    layers=[(14,0.10,(0.022,0.04)),(10,0.45,(0.045,0.075)),(4,0.85,(0.085,0.12))]
    for cnt,z,(r0,r1) in layers:
        for i in range(cnt):
            R=H*g.uniform(r0,r1)
            zz=float(np.clip(z+g.uniform(-0.08,0.08),0,1))   # own depth inside the layer
            # parallax: far bubbles cross slowly, near ones faster (integer wraps keep the loop seamless)
            sp=1 if zz<0.3 else (int(g.choice([1,2])) if zz<0.7 else 2)
            sgn=1 if g.random()<0.85 else -1
            kx=sgn*sp
            ky=int(g.choice([0,1,1]))
            if DIR=='up':   kx=int(g.choice([0,0,1,-1])); ky=-(sp+int(g.integers(0,2)))
            if DIR=='down': kx=int(g.choice([0,0,1,-1])); ky=(sp+int(g.integers(0,2)))
            if DIR=='diag': kx=-sp; ky=sp+int(g.integers(0,2))
            # meander: amplitude grows with nearness, small bubbles flutter quicker, big ones sway slower
            fset=np.arange(2,5) if R<0.05*H else (np.arange(1,4) if R<0.09*H else np.arange(1,3))
            amp=0.55+0.9*zz
            terms=[]
            for f in g.choice(fset,2,replace=False):
                terms.append((g.uniform(60,105)/f*amp,int(f),g.uniform(0,6.28),g.uniform(50,90)/f*amp,g.uniform(0,6.28)))
            big=R>0.08*H
            bubs.append(dict(kind='big' if z>0.8 else 'small',z=zz,R=R,
                kx=kx,ky=ky,ux=g.uniform(0,1),uy=g.uniform(0,1),terms=terms,
                ph=g.uniform(0,6.28),seed=int(g.integers(1e6)),
                wm=int(g.integers(3,6)) if big else int(g.integers(6,10)),           # big = slow heavy wobble
                wa=g.uniform(0.025,0.04) if big else g.uniform(0.01,0.022),
                tk=g.uniform(0.7,1.35), hl=g.uniform(0.6,1.1),
                bl=float(np.clip(0.88-0.3*zz+g.uniform(-0.05,0.05),0.5,0.95)),     # far: more scene colour / haze
                sat=float(np.clip(0.42+0.32*zz+g.uniform(-0.06,0.06),0.3,0.85)),
                vis=float(np.clip(0.68+0.27*zz+g.uniform(-0.05,0.05),0.6,1.0)),
                blur=(g.uniform(0.6,0.9) if zz<0.3 else (g.uniform(0.4,0.8) if zz<0.7 else g.uniform(1.2,2.2)))))
    bubs.sort(key=lambda b:b['z'])
    # snow
    NS=160; snow=[]
    for i in range(NS):
        z=g.uniform(0,1)**2
        r=(1.2+9*z)*SC; span=H+4*r+20*SC
        snow.append(dict(z=z,r=r,x0=g.uniform(0,W),y0=g.uniform(0,span),n=int(2+round(4*z)),span=span,
            drift=g.uniform(0.25,0.45)*W*(0.6+0.8*z),sw=g.uniform(6,20)*(0.5+z)*SC,swm=int(g.integers(3,9)),ph=g.uniform(0,6.28),
            a=g.uniform(0.55,0.95),m=1))
    spr_s={}
    p=subprocess.Popen([os.environ.get('FFMPEG','ffmpeg'),'-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r',str(fps),'-i','-',
        '-c:v','libx264rgb','-qp','0','-preset','veryfast',out],stdin=subprocess.PIPE)
    if prism:
        yy,xx=np.mgrid[0:H,0:W].astype(np.float32)
        cx,cy=W*0.5,-H*0.15
        ang=np.arctan2(yy-cy,xx-cx); dist=np.sqrt((xx-cx)**2+(yy-cy)**2)
        NR=8; rays=[(np.pi*(0.15+0.7*(i+g.uniform(-.2,.2))/(NR-1)),g.uniform(0.06,0.11),g.uniform(0,1)) for i in range(NR)]
        fall=np.clip(1-dist/(W*0.9),0,1)**1.2*np.clip((dist-30)/120,0,1)*np.clip((0.68*H-yy)/50,0,1)
        import colorsys
    bursts=[0,16,32,48]
    for b in bubs:
        if b['kind']=='small' and b['z']>0.3: b['pop']=bursts[int(g.integers(0,4))]+g.uniform(0,0.5) if g.random()<0.6 else None
    # after a pop the bubble stays gone until its path next leaves the frame, then re-enters from the edge
    # (never re-materialises in mid-air)
    for b in bubs:
        if b.get('pop') is None: continue
        hid=np.zeros(L,bool); f=int((b['pop']+0.45)*BF)+1
        for k in range(L):
            ff=(f+k)%L; x,y,R=bpos3(b,ff/L,W)
            if x<-R or x>W+R or y<-R or y>H+R: break
            hid[ff]=True
        b['hid']=hid
    F0=int(os.environ.get('F0',0)); F1=int(os.environ.get('F1',L))
    for f in range(F0,F1):
        T=f/L
        img=BGFUNC(f,T) if BGFUNC else bg.copy()
        beat=f/BF
        env=0.0
        for bb in bursts:
            d=(beat-bb)%BEATS
            env=max(env, (d/0.5 if d<0.5 else np.exp(-(d-0.5)/3.0)))
        if prism:
            sway=0.05*np.sin(2*np.pi*T*2)
            P=np.zeros((H,W,3),np.float32)
            for a0,wd,ph in rays:
                a=a0+sway
                u=(ang-a)/wd   # -1..1 across the ray
                m=np.exp(-u*u*2.2)
                hue=(np.clip(u,-1,1)*0.5+0.5)*0.8+0.0
                # spectral gradient across the ray: cheap 3-band
                r=np.clip(1.5-np.abs(hue-0.0)*4,0,1)+np.clip(1.5-np.abs(hue-0.85)*4,0,1)
                gch=np.clip(1.5-np.abs(hue-0.35)*4,0,1)
                bch=np.clip(1.5-np.abs(hue-0.65)*4,0,1)
                spec=np.stack([r,gch,bch],-1)*0.6+0.4
                P+=spec*(m*fall)[...,None]
            lvl=0.10+0.55*env
            img=1-(1-img)*(1-np.clip(P*lvl,0,1))
        def snowpass(zlo,zhi):
            for s in snow:
                if not(zlo<=s['z']<zhi): continue
                y=(s['y0']+s['n']*s['span']*T)%s['span']-2*s['r']-10*SC
                x=(s['x0']+s['m']*(W+40*SC)*T+s['sw']*np.sin(2*np.pi*s['swm']*T+s['ph']))%(W+40*SC)-20*SC
                key=round(s['r']*2)/2
                if key not in spr_s: spr_s[key]=snow_sprite(key)
                sp=spr_s[key]; h=sp.shape[0]; x0=int(x-h/2); y0=int(y-h/2)
                blur=max(0,(s['z']-0.6)*8)*SC
                spb=cv2.GaussianBlur(sp,(0,0),blur) if blur>0.6*SC else sp
                xa,ya=max(0,x0),max(0,y0); xb,yb=min(W,x0+h),min(H,y0+h)
                if xa>=xb or ya>=yb: continue
                a=spb[ya-y0:yb-y0,xa-x0:xb-x0][...,None]*s['a']
                img[ya:yb,xa:xb]=img[ya:yb,xa:xb]*(1-a)+np.array([1,0.97,0.99])*a
        snowpass(0,0.35)
        for far in (True,False):
          if (not far) and FGPASTE: FGPASTE(img,f,T)
          for b in bubs:
            if b['kind']=='big': continue
            if (b['z']<0.3)!=far: continue
            vis=1.0
            if b.get('pop') is not None:
                d=(beat-b['pop'])%BEATS
                if b['hid'][f]: vis=0.0
                elif 0.35<=d<0.45: vis=(0.45-d)/0.1
                if 0.35<=d<1.6: draw_pop(img,b,T,W,H,(d-0.35)/1.25)
            if vis>0: draw_b(img,b,T,W,H,vis)
        snowpass(0.35,0.8)
        for b in bubs:
            if b['kind']!='big': continue
            draw_b(img,b,T,W,H)
        snowpass(0.8,1.01)
        p.stdin.write((np.clip(img,0,1)*255+0.5).astype(np.uint8).tobytes())
        if f%100==0: print(f,flush=True)
    p.stdin.close(); p.wait()

import film2 as FILM
ENV=None
SC=1.0
BGFUNC=None
FGPASTE=None
import os
DIR=os.environ.get('DIR','lr')
BL=float(os.environ.get('BL','0.75'))
SAT=float(os.environ.get('SAT','0.55'))
NEG=float(os.environ.get('NEG','0.3'))
VIS=float(os.environ.get('VIS','0.85'))
def draw_b(img,b,T,W,H,vis=1.0):
    global ENV
    x,y,R=bpos3(b,T,W)
    S=int(2.12*R+10); x0=int(x-S/2); y0=int(y-S/2)
    Hh,Ww=img.shape[:2]
    xa,ya=max(0,x0),max(0,y0); xb,yb=min(Ww,x0+S),min(Hh,y0+S)
    if xa>=xb or ya>=yb: return
    patch=cv2.copyMakeBorder(img[ya:yb,xa:xb],ya-y0,y0+S-yb,xa-x0,x0+S-xb,cv2.BORDER_REPLICATE)
    out,edge=FILM.render_bubble(R,ENV,patch,(T+b['ph']/6.2832)%1,b['seed'],2*np.pi*b['wm']*T+b['ph'],wob_amp=b['wa'],tk=b['tk'],hl=b['hl'])
    d=(out-patch)*vis
    # light blend into the scene: tint brightening toward local scene colour, soften peaks
    c=cv2.GaussianBlur(patch,(0,0),max(3,S/3)); lc=c.mean(2,keepdims=True)+1e-3
    tintc=np.clip(c/lc,0.6,1.5)
    pos=np.clip(d,0,None); neg=d-pos
    pos=pos/(1+pos*0.9)
    BLb=b['bl']; pos=pos*(1-BLb+BLb*tintc)
    d=(pos+neg*NEG)*(1-0.12*BLb)
    # pull iridescence toward the painting's palette: less saturated, scene-coloured
    dl=d.mean(2,keepdims=True); d=dl+(d-dl)*b['sat']
    d=d*b['vis']
    blur=b['blur']*SC
    if blur>0.5:
        p=int(3*blur+2); d=cv2.copyMakeBorder(d,p,p,p,p,cv2.BORDER_CONSTANT,0); d=cv2.GaussianBlur(d,(0,0),blur)[p:-p,p:-p]
    img[ya:yb,xa:xb]=np.clip(patch+d,0,1.2)[ya-y0:yb-y0,xa-x0:xb-x0]

def bpos3(b,T,W):
    tp=2*np.pi
    H=W*480/1320
    m=b['R']*1.3+60*SC
    wx=W+2*m; wy=H+2*m
    dx=sum(ax*np.sin(tp*f*T+px) for ax,f,px,ay,py in b['terms'])
    dy=sum(ay*np.sin(tp*f*T+py) for ax,f,px,ay,py in b['terms'])
    x=((b['ux']+b['kx']*T)*wx+dx*SC)%wx-m
    y=((b['uy']+b['ky']*T)*wy+dy*SC)%wy-m
    return x,y,b['R']

def bpos(b,T):
    tp=2*np.pi
    u=b['n']*T+b['pa']*np.sin(tp*b['pk']*T+b['ph'])/(tp*b['pk'])
    y=b['span']-((b['y0']+b['span']*u)%b['span'])-b['R']-20
    x=b['x0']+sum(a*np.sin(tp*k*T+p) for a,k,p in b['xs'])
    return x,y
def draw_pop(img,b,T,W,H,p):
    """Real pop: no ring. The film is gone in ~3 frames; what's left is a faint mist of tiny
    droplets flung off the rim that slow in the air, sink and fade (each droplet its own values)."""
    x,y,R=bpos3(b,T,W); H_,W_=img.shape[:2]
    g=np.random.default_rng(b['seed'])
    n=int(10+R/(6*SC))
    t=p*0.73                                   # seconds since pop (p 0..1 over ~1.25 beats)
    for k in range(n):
        a=g.uniform(0,2*np.pi); r0=R*g.uniform(0.85,1.0)
        v=g.uniform(0.15,0.6)*R                # px/s outward, decays (air drag)
        tau=g.uniform(0.12,0.3)
        dist=v*tau*(1-np.exp(-t/tau))
        sink=g.uniform(20,45)*SC*t*t
        px=x+(r0+dist)*np.cos(a); py=y+(r0+dist)*np.sin(a)+sink
        rad=g.uniform(0.7,1.6)*SC
        al=g.uniform(0.18,0.4)*(1-p)**1.5*(min(1,p/0.05))
        if not(2<px<W_-2 and 2<py<H_-2): continue
        s=int(3*rad+3); xi,yi=int(px),int(py)
        xa,ya=max(0,xi-s),max(0,yi-s); xb,yb=min(W_,xi+s+1),min(H_,yi+s+1)
        yy,xx=np.mgrid[ya:yb,xa:xb]
        m=np.exp(-((xx-px)**2+(yy-py)**2)/(2*rad*rad))*al
        img[ya:yb,xa:xb]=1-(1-img[ya:yb,xa:xb])*(1-m[...,None]*np.array([0.95,0.97,1.0]))

if __name__=='__main__':
    if len(sys.argv)>5 and 'icy' in sys.argv[5]: TINT=np.array([0.85,0.92,1.12],np.float32)
    render(sys.argv[1],sys.argv[2],L=int(sys.argv[3]), seed=int(sys.argv[4]), prism=len(sys.argv)>5 and 'prism' in sys.argv[5])
