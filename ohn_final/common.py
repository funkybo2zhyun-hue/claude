from kit import *
import sys,subprocess
def orbit_pos(rng,n,c,rx,ry,tilt=0.0,laps=1,wob=0.05):
    RX=rng.uniform(*rx,n); RY=RX*rng.uniform(*ry,n); A0=rng.random(n)*TAU; L=np.full(n,laps)
    dr=rng.integers(1,4,n); dp=rng.random(n)*TAU; ct,st=math.cos(tilt),math.sin(tilt)
    def f(t):
        a=A0+TAU*L*t/T; rr=1+wob*np.sin(TAU*dr*t/T+dp); x=RX*rr*np.cos(a); y=RY*rr*np.sin(a)
        return c[0]+x*ct-y*st, c[1]+x*st+y*ct, a
    return f
def fall_pos(rng,n,box,laps=(1,1),sway=(10,40),z=None):
    x0,y0,x1,y1=box; H=y1-y0; X=rng.uniform(x0,x1,n); Y=rng.uniform(y0,y1,n); L=rng.integers(laps[0],laps[1]+1,n)
    sw=rng.integers(1,4,n); sa=rng.uniform(*sway,n); sp=rng.random(n)*TAU; sw2=rng.integers(4,9,n); sp2=rng.random(n)*TAU
    def f(t):
        yy=y0+((Y-y0)+L*H*t/T)%H; xx=X+sa*np.sin(TAU*sw*t/T+sp)+0.25*sa*np.sin(TAU*sw2*t/T+sp2)
        vis=np.clip((yy-y0)/(H*0.05),0,1)*np.clip((y1-yy)/(H*0.05),0,1); return xx,yy,vis
    return f
def zones(N):
    st=[(0,20,4),(21,50,5),(51,90,6),(91,140,7),(141,200,8)]
    z=[f'{a},{b},q={q}' for a,b,q in st]+[f'{N-1-b},{N-1-a},q={q}' for a,b,q in reversed(st)]
    return '/'.join(z)
def run(build,name):
    mode=sys.argv[1]; sc=0.5 if mode!='full' else 1.0; fps=30 if mode!='full' else 60
    frame,(W,H)=build(sc)
    if mode=='still':
        for t in [0,8.1,16.3]:
            Image.fromarray((np.clip(frame(t),0,1)*255).astype(np.uint8)).save(f'st{name}_{t}.png')
        return
    N=round(T*fps); out=sys.argv[2]
    p=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r',str(fps),'-i','-','-c:v','libx264','-crf','10','-preset','medium','-x264-params',f'keyint={N}:min-keyint={N}:scenecut=0:ipratio=1:pbratio=1:aq-mode=0:mbtree=0:qcomp=1.0:zones='+zones(N),'-pix_fmt','yuv420p',out],stdin=subprocess.PIPE)
    for i in range(N): p.stdin.write((np.clip(frame(i*T/N),0,1)*255).astype(np.uint8).tobytes())
    p.stdin.close(); p.wait()
def comp(P,colA,alpha,glow,mask=None):
    a=alpha if mask is None else alpha*mask
    out=P*(1-a[...,None])+colA*a[...,None]
    g=glow if mask is None else glow*mask[...,None]
    return screen(out,g)
