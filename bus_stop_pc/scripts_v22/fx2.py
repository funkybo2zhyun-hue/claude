import cv2,numpy as np
T=1904/30
BEAT=T/64.0          # 121 BPM felt half-time: 64 beats per loop exactly (0.992 s)
def lights(P,region,thr=0.42,amin=6,amax=700,seed=1,mix=(0.45,0.35,0.20)):
    """each lit building element (window / floor strip / lit facade patch) cut out separately; own mode + values"""
    g=P.max(2)
    m=((g>thr)&(region>0)).astype(np.uint8)
    n,lab,st,cen=cv2.connectedComponentsWithStats(m,4)
    rng=np.random.default_rng(seed)
    E=[]
    dark=cv2.GaussianBlur(P,(0,0),1.2)*0.22
    for k in range(1,n):
        a=st[k,4]
        if a<amin or a>amax: continue
        x,y,w,h=st[k,:4]
        x0,y0,x1,y1=max(x-3,0),max(y-3,0),min(x+w+3,P.shape[1]),min(y+h+3,P.shape[0])
        mk=(lab[y0:y1,x0:x1]==k).astype(np.float32)
        mk=cv2.GaussianBlur(cv2.dilate(mk,np.ones((3,3),np.uint8)),(0,0),0.8)[...,None]
        r=rng.random()
        if r<0.8:      # ballad: slow breathing over 8/16/32 beats (4-16 s)
            mode=0; per=int(rng.choice([8,16,16,32])); depth=rng.uniform(0.35,0.75)
        else:          # light switched off for a while, slow 2 s fades
            mode=2; per=int(rng.choice([32,64])); depth=1.0
        off=int(rng.integers(0,64))
        tau=rng.uniform(0.18,0.4)
        E.append((x0,y0,x1,y1,mk,mode,per,depth,off,tau))
    return dict(E=E,dark=dark)
def lightfx(o,L,t):
    b=t/BEAT
    for x0,y0,x1,y1,mk,mode,per,depth,off,tau in L['E']:
        if mode==0:
            ph=((b+off)%per)/per; v=depth*(0.5+0.5*np.cos(2*np.pi*ph))        # 0..depth dim amount
        elif mode==1:
            u=((b+off)%per)*BEAT                     # seconds since this element's beat
            v=depth*(1-np.exp(-u/tau))               # flashes to full on the beat, sinks back
        else:
            u=(b+off)%per                            # beats into its cycle; off for 4-6 beats
            on_len=per-12
            v=float(np.clip(min(u-on_len,per-u)/4.0,0,1)) if u>on_len else 0.0     # off ~12 beats with 4-beat (2 s) fades
        if v<=0.003: continue
        a=mk*v
        o[y0:y1,x0:x1]=o[y0:y1,x0:x1]*(1-a)+L['dark'][y0:y1,x0:x1]*a
    return o
# ---------------- bokeh overlay (output resolution)
def bokeh_setup(P_out,n=26,seed=3,cols=None):
    rng=np.random.default_rng(seed); H,W=P_out.shape[:2]
    if cols is None:
        cols=[np.array(c,np.float32)/255. for c in [(60,150,255),(120,200,255),(210,230,255),(200,180,90),(90,170,240)]]  # BGR: orange, amber, warm white, teal, soft orange
    B=[]
    for i in range(n):
        near=rng.random()
        R=int(28+near*120)                       # near = big
        blur=0.10+near*0.22                      # near = softer edge (fraction of R)
        op=(0.55-0.25*near)*rng.uniform(0.8,1.2) # near = more transparent
        life_k=int(rng.choice([2,3,4]))          # lives per loop -> each life T/k long
        col=cols[int(rng.integers(len(cols)))]*rng.uniform(0.85,1.1)
        # sprite: soft disk with faint bright rim + slight inner unevenness
        S=2*R+8; yy,xx=np.mgrid[0:S,0:S]-S/2+0.5; rr=np.sqrt(xx*xx+yy*yy)/R
        edge=np.clip((1-rr)/max(blur,0.02),0,1); edge=edge*edge*(3-2*edge)
        rim=np.exp(-((rr-0.92)/0.06)**2)*0.55
        tex=1+0.06*cv2.GaussianBlur(rng.standard_normal((S,S)).astype(np.float32),(0,0),R/6)*R/6
        spr=np.clip(edge*(0.55+rim)*tex,0,1.3).astype(np.float32)
        lives=[]
        for j in range(life_k):
            lives.append((rng.uniform(-R,W+R),rng.uniform(-R*0.5,H+R*0.5),rng.uniform(-14,14),rng.uniform(-40,-8)*(0.6+near)))
        B.append(dict(R=R,spr=spr,op=op,col=col,k=life_k,lives=lives,ph=rng.uniform(0,1)))
    return B
def bokeh_apply(o,B,t):
    H,W=o.shape[:2]; add=np.zeros_like(o)
    for b in B:
        L=T/b['k']; u=(t/L+b['ph'])
        j=int(np.floor(u))%b['k']; f=u-np.floor(u)               # which life, how far into it
        x0,y0,vx,vy=b['lives'][j]
        env=np.sin(np.pi*f)**2                                     # fade in, hold, fade out
        x=x0+vx*f*L/10; y=y0+vy*f*L/10
        S=b['spr'].shape[0]; xf=x-S/2; yf=y-S/2; xi=int(np.floor(xf)); yi=int(np.floor(yf))
        M=np.float32([[1,0,xf-xi],[0,1,yf-yi]]); spr=cv2.warpAffine(b['spr'],M,(S,S),flags=cv2.INTER_LINEAR)
        xa,ya=max(xi,0),max(yi,0); xb,yb=min(xi+S,W),min(yi+S,H)
        if xa>=xb or ya>=yb: continue
        s=spr[ya-yi:yb-yi,xa-xi:xb-xi,None]
        add[ya:yb,xa:xb]+=s*b['col']*b['op']*env
    return 1-(1-np.clip(o,0,1))*(1-np.clip(add,0,1))          # screen blend

# ---------------- v19 lens bokeh: aperture blades, onion rings, dust, CA, cat-eye, scene texture
def _lens_sprite(R,rng,blades,rot):
    S=int(2*R*1.12)+8; c=S/2-0.5
    yy,xx=np.mgrid[0:S,0:S].astype(np.float32); dx=xx-c; dy=yy-c
    th=np.arctan2(dy,dx); rr=np.sqrt(dx*dx+dy*dy)
    seg=2*np.pi/blades; a=((th-rot)%seg)-seg/2
    poly=np.cos(seg/2)/np.cos(a)                       # 1 on blade edge mid, >1 at corners
    shape=R*poly**0.25                                 # rounded polygon (blades slightly curved)
    out=np.zeros((S,S,3),np.float32)
    soft=max(1.2,R*rng.uniform(0.035,0.07))
    tilt_a=rng.uniform(0,2*np.pi); tilt=1+rng.uniform(0.08,0.2)*(dx*np.cos(tilt_a)+dy*np.sin(tilt_a))/R
    rings=1+rng.uniform(0.015,0.035)*np.sin(rr/R*2*np.pi*rng.uniform(6,11)+rng.uniform(0,6))*np.clip(rr/R,0,1)
    # dust & scratches inside the glass
    dust=np.zeros((S,S),np.float32)
    for _ in range(int(rng.integers(4,12))):
        px,py=rng.uniform(-0.8,0.8,2)*R; s=rng.uniform(0.6,2.2)*max(1,R/60)
        dust+=rng.choice([-1,1],p=[0.7,0.3])*rng.uniform(0.15,0.4)*np.exp(-((dx-px)**2+(dy-py)**2)/(2*s*s))
    for _ in range(int(rng.integers(0,3))):
        p0=rng.uniform(-0.7,0.7,2)*R; ang=rng.uniform(0,np.pi); L=rng.uniform(0.2,0.6)*R
        d=np.abs((dx-p0[0])*np.sin(ang)-(dy-p0[1])*np.cos(ang)); along=np.abs((dx-p0[0])*np.cos(ang)+(dy-p0[1])*np.sin(ang))
        dust+=0.06*np.exp(-(d/0.8)**2)*(along<L)
    mottle=1+0.08*cv2.GaussianBlur(rng.standard_normal((S,S)).astype(np.float32),(0,0),max(1.5,R/10))*max(1.5,R/10)
    rimw=rng.uniform(0.05,0.09); rimk=rng.uniform(0.6,1.1)
    for ch,k in zip(range(3),(0.99,1.0,1.012)):        # BGR: blue slightly smaller, red slightly larger -> fringe
        e=np.clip((shape*k-rr)/soft,0,1); e=e*e*(3-2*e)
        rim=1+rimk*np.exp(-((rr-shape*k*(1-rimw))/(shape*rimw))**2)
        out[...,ch]=e*rim
    grain=1+0.07*rng.standard_normal((S,S)).astype(np.float32)   # film grain baked into the bokeh, travels with it
    body=tilt*rings*mottle*(1+dust)*grain
    return np.clip(out*body[...,None]*0.5,0,1.6).astype(np.float32)
def lens_bokeh_setup(OH,OW,n=26,seed=3,cols=None):
    rng=np.random.default_rng(seed)
    cols=[(40,135,255),(60,160,255),(95,190,255),(140,210,255),(40,135,255),(70,150,240),(190,175,90)]   # warm amber/gold/orange from the street lights, one teal
    cols=[np.array(c,np.float32)/(255. if max(c)>1.5 else 1.) for c in cols]
    blades=int(rng.choice([7,8,9])); 
    B=[]
    for i in range(n):
        near=rng.random(); R=int(26+near*120)
        spr=_lens_sprite(R,rng,blades,rng.uniform(0,2*np.pi)*0+0.3)   # same lens -> same blade rotation for all
        op=(0.5-0.22*near)*rng.uniform(0.8,1.15)
        if near>0.6: spr=cv2.GaussianBlur(spr,(0,0),R*0.03)
        k=int(rng.choice([2,3]))
        lives=[(rng.uniform(-R,OW+R),rng.uniform(-R*0.5,OH+R*0.5),rng.uniform(-7,7),rng.uniform(-18,-4)*(0.6+near)) for _ in range(k)]
        B.append(dict(R=R,spr=spr,op=op,col=cols[int(rng.integers(len(cols)))]*rng.uniform(0.85,1.1),k=k,lives=lives,ph=rng.uniform(0,1),fl=rng.uniform(0,2*np.pi),flk=int(rng.integers(5,14))))
    return B
def lens_bokeh_apply(o,B,t,fno=0):
    H,W=o.shape[:2]; add=np.zeros_like(o)
    lum=cv2.cvtColor((np.clip(o,0,1)*255).astype(np.uint8),cv2.COLOR_BGR2GRAY).astype(np.float32)/255.
    tex=1+1.4*(lum-cv2.GaussianBlur(lum,(0,0),3))      # painting's own brush texture shows through the bokeh
    sceneC=cv2.GaussianBlur(o,(0,0),25)
    cx,cy=W/2,H/2
    for b in B:
        L=T/b['k']; u=t/L+b['ph']; j=int(np.floor(u))%b['k']; f=u-np.floor(u)
        x0,y0,vx,vy=b['lives'][j]; env=np.sin(np.pi*f)**2*(0.92+0.08*np.sin(b['flk']*2*np.pi*t/T+b['fl']))
        x=x0+vx*f*L/10; y=y0+vy*f*L/10
        S=b['spr'].shape[0]; xf=x-S/2; yf=y-S/2; xi=int(np.floor(xf)); yi=int(np.floor(yf))
        M=np.float32([[1,0,xf-xi],[0,1,yf-yi]]); spr=cv2.warpAffine(b['spr'],M,(S,S),flags=cv2.INTER_LINEAR)
        # cat-eye: vignetting by a second circle offset toward the frame centre
        ex,ey=(x-cx)/cx,(y-cy)/cy; d=np.hypot(ex,ey)
        if d>0.35:
            g=np.mgrid[0:S,0:S].astype(np.float32); R2=b['R']*1.15; off=b['R']*0.55*(d-0.35)
            ox,oy=-ex/d*off,-ey/d*off
            m=np.clip((R2-np.hypot(g[1]-S/2-ox,g[0]-S/2-oy))/2.0,0,1); spr=spr*m[...,None]
        xa,ya=max(xi,0),max(yi,0); xb,yb=min(xi+S,W),min(yi+S,H)
        if xa>=xb or ya>=yb: continue
        s=spr[ya-yi:yb-yi,xa-xi:xb-xi]
        sc=sceneC[int(np.clip(y,0,H-1)),int(np.clip(x,0,W-1))]
        col=b['col']
        add[ya:yb,xa:xb]+=s*col*b['op']*env
    add*=tex[...,None]
    add=np.clip(add,0,1)
    return 1-(1-np.clip(o,0,1))*(1-add)
