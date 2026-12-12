# OHN 11C v17 bokeh 5 s composite - numpy only (runs inside Blender's python: blender -b --python-exit-code 1 --python pcomp.py -- ROOT FFMPEG)
# base 11C (30 fps, 150 fr) + bokeh EXR passes rest/bR/bG/bB (1320x480) -> 2640x960 H.264
import sys, os, math, subprocess, numpy as np, bpy
a=sys.argv[sys.argv.index('--')+1:]; ROOT=a[0]; FF=a[1] if len(a)>1 else 'ffmpeg'; ONLY=int(a[2]) if len(a)>2 else 0
SCN=os.environ.get('SCENE','s14c'); GAIN=float(os.environ.get('GAIN','0.7')); FSP=float(os.environ.get('FSP','1.7')); BASE=os.environ.get('BASE','base14c_30.mkv')
W,H,N=2640,960,150
def ld(p):
    img=bpy.data.images.load(p); w,h=img.size; x=np.array(img.pixels[:],np.float32).reshape(h,w,4)[::-1,:,:3].copy(); bpy.data.images.remove(img); return x
def _cubw(n_in,n_out,A=-0.75):
    x=(np.arange(n_out)+0.5)*n_in/n_out-0.5; i0=np.floor(x).astype(int); t=x-i0
    def k(d):
        d=np.abs(d); return np.where(d<=1,((A+2)*d-(A+3))*d*d+1,np.where(d<2,((A*d-5*A)*d+8*A)*d-4*A,0))
    idx=np.stack([np.clip(i0+j,0,n_in-1) for j in (-1,0,1,2)],1); w=np.stack([k(t-j) for j in (-1,0,1,2)],1); return idx,w
def up(img):
    h,w,_=img.shape; iy,wy=_cubw(h,H); ix,wx=_cubw(w,W)
    t=(img[iy]*wy[:,:,None,None]).sum(1); t=(t[:,ix]*wx[None,:,:,None]).sum(2); return np.clip(t,0,None).astype(np.float32)
def g1(x,s,ax):
    r=int(4*s+0.5); k=np.exp(-0.5*(np.arange(-r,r+1)/s)**2); k/=k.sum()
    x=np.moveaxis(x,ax,0); n=x.shape[0]; xp=np.concatenate([x[r-1::-1],x,x[:-r-1:-1]],0) if r>0 else x
    L=xp.shape[0]+2*r+1; F=np.fft.rfft(xp,L,axis=0)*np.fft.rfft(k,L).reshape((-1,)+(1,)*(x.ndim-1))
    y=np.fft.irfft(F,L,axis=0)[2*r:2*r+n]; return np.moveaxis(y,0,ax).astype(np.float32)
def gauss(x,s): 
    for ax in (0,1): x=g1(x,s,ax)
    return x
def cb(a,s=14):
    g=gauss(a,s); L=a.mean(-1,keepdims=True); return g*L/(g.mean(-1,keepdims=True)+1e-6)
def fconv(img,k):
    H0,W0=img.shape; kh,kw=k.shape; sh=(H0+kh-1,W0+kw-1)
    y=np.fft.irfft2(np.fft.rfft2(img,sh)*np.fft.rfft2(k,sh),sh); oy,ox=(kh-1)//2,(kw-1)//2; return y[oy:oy+H0,ox:ox+W0]
def psf(arm=70, ang0=np.deg2rad(15), n=6, wid=0.7, fall=20.0):
    R=arm+4; y,x=np.mgrid[-R:R+1,-R:R+1].astype(np.float32); r=np.hypot(x,y)+1e-6; k=np.zeros_like(r)
    for i in range(n//2):
        an=ang0+i*np.pi/(n//2); d=np.abs(-np.sin(an)*x+np.cos(an)*y); k+=np.exp(-(d/wid)**2)*np.exp(-r/fall)*(r<arm)
    k[R,R]=0; return k/k.sum()
CORES=[(184,494,1.0),(448,606,0.9),(644,684,0.8),(2070,510,0.35)]
def star2(img,gain=1.0,arm=60,rot=0.0,sig=3.0):
    Hh,Ww,_=img.shape; yy,xx=np.mgrid[:Hh,:Ww]; s=np.zeros((Hh,Ww,3),np.float32)
    for (x,y,w) in CORES:
        col=img[y-3:y+4,x-3:x+4].reshape(-1,3).mean(0); col=col/col.max()
        g=np.exp(-((xx-x)**2+(yy-y)**2)/(2*sig*sig)).astype(np.float32); s+=g[...,None]*col*w
    k=psf(arm,np.deg2rad(15)+rot,wid=0.8,fall=arm/3.2)
    return np.stack([fconv(s[...,c],k) for c in range(3)],-1)*gain*400
dx,dy=math.cos(math.radians(35)),-math.sin(math.radians(35))
def layer(i):
    P=lambda d: os.path.join(ROOT,d,f'f_{i:04d}.exr')
    rest=cb(up(ld(P('rest')))); Nn=up(ld(P('bG')))
    D=np.stack([up(ld(P('b'+c)))[...,k] for k,c in enumerate('RGB')],-1)
    F=D-Nn; Nn=cb(Nn)
    L=gauss(Nn.max(-1)[...,None],6)[...,0]; gy,gx=np.gradient(L)
    m=-(gx*dx+gy*dy)/(np.hypot(gx,gy)+1e-6); G=np.hypot(gx,gy)
    m=np.clip(m,0,1)**1.5*np.clip(G/(0.35*np.percentile(G,99.5)),0,1); m=gauss(m[...,None],4)[...,0]
    return rest, Nn+F*m[...,None]*FSP
r45,_=layer(45); Lr=r45.max(-1); LVL=float(np.percentile(Lr[Lr>Lr.max()*0.03],70))*1.12
def frame(p,i,N=N):
    rest,nn=layer(i+1); b=rest+nn
    mu=b.mean(-1,keepdims=True); b=np.clip(mu+(b-mu)*1.5,0,None)
    bb=1-np.exp(-b/LVL*GAIN); bb=bb+gauss(bb,30)*0.12
    o=1-(1-p)*(1-np.clip(bb,0,1)); t=i/N; TAU=2*math.pi
    if SCN=='s11c':
        s=star2(p,gain=0.1*(0.9+0.1*math.sin(TAU*2*t)),arm=64,rot=math.radians(1.5)*math.sin(TAU*t)); o=1-(1-o)*(1-np.clip(s,0,1))
    return (np.clip(o,0,1)*255+.5).astype(np.uint8)
if ONLY:   # verification: single frame ONLY using a png plate
    i=ONLY-1; p=np.frombuffer(subprocess.run([FF,'-v','error','-i',os.path.join(ROOT,BASE),'-vf',f"select='eq(n,{i})'",'-vsync','0','-frames:v','1','-f','rawvideo','-pix_fmt','rgb24','-'],capture_output=True).stdout,np.uint8).reshape(H,W,3).astype(np.float32)/255
    np.save(os.path.join(ROOT,f'check_{ONLY}.npy'),frame(p,i)); sys.exit(0)
rd=subprocess.Popen([FF,'-loglevel','error','-i',os.path.join(ROOT,BASE),'-f','rawvideo','-pix_fmt','rgb24','-'],stdout=subprocess.PIPE)
out=os.path.join(ROOT,f'OHN_{SCN[1:].upper()}_L5_5s.mp4')
enc=subprocess.Popen([FF,'-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r','30','-i','-','-c:v','libx264','-crf','16','-preset','slow','-pix_fmt','yuv420p',out],stdin=subprocess.PIPE)
for i in range(N):
    p=np.frombuffer(rd.stdout.read(W*H*3),np.uint8).reshape(H,W,3).astype(np.float32)/255
    enc.stdin.write(frame(p,i).tobytes()); print('frame',i+1,flush=True)
enc.stdin.close(); enc.wait(); print('DONE',out)
