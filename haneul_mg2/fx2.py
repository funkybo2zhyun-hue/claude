import numpy as np, colorsys, math
W,H=2640,960; NF=360
SX,SY=1320.0,72.0
rng=np.random.default_rng(7)
yy,xx=np.mgrid[0:H,0:W].astype(np.float32)
dx=xx-SX; dy=yy-SY; R=np.sqrt(dx*dx+dy*dy)+1e-3
ANG=np.arctan2(dx,dy)  # 0 = straight down
def sky():
    t=np.clip(yy/H,0,1)
    top=np.array([0.09,0.33,0.84]); mid=np.array([0.16,0.50,0.96]); bot=np.array([0.42,0.76,1.0])
    c=np.where((t<0.6)[...,None], top+(mid-top)*(t/0.6)[...,None], mid+(bot-mid)*((t-0.6)/0.4)[...,None])
    # brighter around star
    g=np.exp(-(R/700)**2)[...,None]*np.array([0.10,0.18,0.30])
    return (c+g).astype(np.float32)
SKY=sky()
HALF=math.radians(45)
def spectrum(u):
    # u in [0,1] left->right : red..violet
    h=(1-u)*0.0+u*0.78
    out=np.zeros(u.shape+(3,),np.float32)
    hh=h.ravel()
    rgb=np.array([colorsys.hsv_to_rgb(v,0.95,1.0) for v in np.linspace(0,0.78,512)],np.float32)
    bands=np.array([[1.0,0.12,0.10],[1.0,0.55,0.05],[1.0,0.92,0.10],[0.20,0.95,0.25],[0.10,0.90,1.0],[0.15,0.35,1.0],[0.62,0.20,1.0]],np.float32)
    p=np.clip(u,0,0.9999)*7; i=p.astype(int); f=p-i
    j=np.clip(i+1,0,6); w=np.clip((f-0.80)/0.20,0,1)[...,None]
    return bands[i]*(1-w)+bands[j]*w
def beam(t):
    a=ANG/HALF  # -1..1 within wedge
    inside=np.clip(1-np.abs(a),0,1)
    edge=np.clip(inside/0.035,0,1)
    u=(1-(a+1)/2)  # left red: ANG positive is right(dx>0) -> want violet right
    u=np.clip((a+1)/2,0,1)
    col=spectrum(u)
    # flow waves down the beam (2 cycles per loop) + fine shimmer bands
    flow=0.90+0.10*np.sin(2*np.pi*(R/320-2*t))
    sh=1.0
    fall=np.clip(1.15-0.55*(R/900),0.35,1.1)
    near=np.clip(R/60,0,1)
    I=edge*flow*sh*fall*near*(yy>SY-5)
    core=np.exp(-(R/90)**2)*edge
    return col, np.clip(I,0,1), core
# streaks
NS=140
S_th=rng.uniform(-np.pi,np.pi,NS)
S_k=rng.choice([1,1,2,2,3],NS)
S_ph=rng.uniform(0,1,NS)
S_w=rng.uniform(0.6,1.8,NS)
S_b=rng.uniform(0.35,1.0,NS)
RMIN,RMAX=90.0,2200.0
def streaks(t):
    buf=np.zeros((H,W),np.float32)
    for i in range(NS):
        p=(S_ph[i]+S_k[i]*t)%1.0
        r=RMIN*(RMAX/RMIN)**p
        L=r*0.28
        r0=max(r-L,RMIN*0.8)
        ux,uy=math.sin(S_th[i]),math.cos(S_th[i])
        x0,y0=SX+ux*r0,SY+uy*r0; x1,y1=SX+ux*r,SY+uy*r
        w=S_w[i]*(0.6+r/500)
        b=S_b[i]*min(1,p/0.30)*min(1,(1-p)/0.25)
        if b<=0.01: continue
        xa,xb=int(max(0,min(x0,x1)-3*w-2)),int(min(W,max(x0,x1)+3*w+2))
        ya,yb=int(max(0,min(y0,y1)-3*w-2)),int(min(H,max(y0,y1)+3*w+2))
        if xa>=xb or ya>=yb: continue
        X=xx[ya:yb,xa:xb]; Y=yy[ya:yb,xa:xb]
        vx,vy=x1-x0,y1-y0; ll=vx*vx+vy*vy+1e-6
        s=np.clip(((X-x0)*vx+(Y-y0)*vy)/ll,0,1)
        d=np.hypot(X-(x0+s*vx),Y-(y0+s*vy))
        prof=np.exp(-(d/w)**2)*(s**1.6)  # bright head, fading tail
        buf[ya:yb,xa:xb]+=prof*b
    return buf
# glitter
NG=1100
_gx=[];_gy=[]
while len(_gx)<NG:
    x=rng.uniform(0,W); y=rng.uniform(0,560)
    a=abs(math.atan2(x-SX,max(y-SY,1)))/math.radians(45)
    w=0.35+0.65*math.exp(-max(0,a-0.7)**2/0.15) if y>SY else 0.35
    if rng.uniform()<w: _gx.append(x); _gy.append(y)
G_x=np.array(_gx); G_y=np.array(_gy)
G_k=rng.choice([1,2,3,4],NG); G_ph=rng.uniform(0,1,NG); G_s=rng.choice([0.8,1.0,1.3,1.7,2.4,3.4],NG,p=[0.3,0.25,0.2,0.13,0.08,0.04])
def glitter(t):
    buf=np.zeros((H,W),np.float32)
    for i in range(NG):
        v=max(0,math.sin(2*math.pi*(G_ph[i]+G_k[i]*t)))**6
        if v<0.02: continue
        s=G_s[i]; xa,xb=int(max(0,G_x[i]-6*s)),int(min(W,G_x[i]+6*s+1)); ya,yb=int(max(0,G_y[i]-6*s)),int(min(H,G_y[i]+6*s+1))
        X=xx[ya:yb,xa:xb]-G_x[i]; Y=yy[ya:yb,xa:xb]-G_y[i]
        star=np.exp(-(X*X+Y*Y)/(s*s))+0.5*np.exp(-(Y*Y)/(0.3*s*s)-np.abs(X)/(2.5*s))+0.5*np.exp(-(X*X)/(0.3*s*s)-np.abs(Y)/(2.5*s))
        buf[ya:yb,xa:xb]+=star*v*(0.55+0.15*s)
    return buf
def star(t):
    br=1+0.08*math.sin(2*math.pi*2*t)
    c=np.exp(-(R/26)**2)*1.6+np.exp(-(R/95)**2)*0.8+np.exp(-(R/320)**2)*0.35
    return (c*br)[...,None]*np.array([0.95,0.97,1.0],np.float32)
def frame(t):
    img=SKY.copy()
    calm=np.clip(1-np.clip((yy-560)/400,0,1)*0.55,0,1)[...,None]
    col,I,core=beam(t)
    a=(I[...,None]*calm*0.88)
    img=img*(1-a)+col*a + col*a*0.25 + core[...,None]*0.5
    st=streaks(t)
    img=img+st[...,None]*np.array([0.85,0.92,1.0])
    img=img+glitter(t)[...,None]*np.array([0.9,0.95,1.0])
    img=img+star(t)
    # soft shoulder tonemap
    img=np.where(img>0.8,0.8+0.2*np.tanh((img-0.8)/0.2),img)
    return np.clip(img,0,1)
if __name__=='__main__':
    import sys
    from PIL import Image
    t=float(sys.argv[1]); o=sys.argv[2]
    Image.fromarray((frame(t)**(1/1.0)*255).astype(np.uint8)).save(o)
