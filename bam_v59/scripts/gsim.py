# GPU smoke solver for steam (incompressible, buoyant, spectral projection, MacCormack advection, vorticity confinement).
# All forcing is periodic over the loop. In the last SY frames the flow is nudged onto its own recorded start, so the
# plume really arrives back at the state it began with: no cross-dissolve anywhere.
# python gsim.py name [frames-for-test]
import torch,numpy as np,math,sys,json,time
import torch.nn.functional as F
dev='cuda'; n=sys.argv[1]; C=json.load(open(f'tmp/g_{n}.json')); test=int(sys.argv[2]) if len(sys.argv)>2 else 0
LN=1904; SP=C.get('spin',360); SY=C.get('sync',420); TAU=2*math.pi
nx,ny,nz=C['dim']; rs=np.random.RandomState(C['seed']); tg=torch.Generator(device=dev); tg.manual_seed(C['seed'])
kz,ky,kx=torch.meshgrid(torch.fft.fftfreq(nz,device=dev)*TAU,torch.fft.fftfreq(ny,device=dev)*TAU,torch.fft.rfftfreq(nx,device=dev)*TAU,indexing='ij')
k2=kx*kx+ky*ky+kz*kz; k2[0,0,0]=1; lp=torch.exp(-k2*C.get('visc',.02))
def project(v):
    a=torch.fft.rfftn(v,dim=(1,2,3)); d=(a[0]*kx+a[1]*ky+a[2]*kz)/k2; d[0,0,0]=0
    a=torch.stack([a[0]-kx*d,a[1]-ky*d,a[2]-kz*d])*lp; return torch.fft.irfftn(a,s=(nz,ny,nx),dim=(1,2,3))
Z,Y,X=torch.meshgrid(torch.arange(nz,device=dev)+0.,torch.arange(ny,device=dev)+0.,torch.arange(nx,device=dev)+0.,indexing='ij')
def samp(f,x,y,z): return F.grid_sample(f[None],torch.stack([(x+.5)/nx*2-1,(y+.5)/ny*2-1,(z+.5)/nz*2-1],-1)[None],mode='bilinear',padding_mode='border',align_corners=False)[0]
def adv(f,v):
    x1,y1,z1=X-v[0],Y-v[1],Z-v[2]; a=samp(f,x1,y1,z1); b=samp(a,X+v[0],Y+v[1],Z+v[2]); r=a+.5*(f-b)
    mx=F.max_pool3d(f[None],3,1,1)[0]; mn=-F.max_pool3d(-f[None],3,1,1)[0]   # limiter from the back-traced neighbourhood
    return torch.maximum(torch.minimum(r,samp(mx,x1,y1,z1)),samp(mn,x1,y1,z1))
dd=lambda f,a: (torch.roll(f,-1,a)-torch.roll(f,1,a))*.5
def curl(v): return torch.stack([dd(v[2],1)-dd(v[1],0),dd(v[0],0)-dd(v[2],2),dd(v[1],2)-dd(v[0],1)])
def per(t,terms): return sum(a*math.sin(TAU*c*t/LN+p) for a,c,p in terms)
gust=[(.5,4,C['seed']*.7),(.35,9,1.3*C['seed']),(.22,14,2.1)]
# ambient stirring: a few drifting eddies, built from periodic-in-time modes
ED=[]
for i in range(C.get('neddy',10)):
    K=np.array([rs.randint(1,4)*rs.choice([-1,1]),rs.randint(0,2),rs.randint(1,6)]); a=rs.randn(3); ED.append((torch.sin(0*X),K,a,rs.randint(5,16)*rs.choice([-1,1]),rs.rand()*TAU))
PH=[TAU*(K[0]*X/nx+K[1]*Y/ny+K[2]*Z/nz) for _,K,_,_,_ in ED]
AX=[np.cross(np.array([K[0]/nx,K[1]/ny,K[2]/nz]),a) for _,K,a,_,_ in ED]; AX=[a/np.linalg.norm(a) for a in AX]
wallf=torch.clamp(torch.minimum(torch.minimum(X,nx-1-X)/10,torch.minimum(Y,ny-1-Y)/8),0,1); topf=torch.clamp((nz-1-Z)/24,0,1); botf=torch.clamp(Z/4,0,1); keepd=wallf*topf
H=nz
SR=[]
_l=sum(torch.exp(-(((X-s['x']-.28*Z)/(s['r']*1.6+.28*Z))**2+((Y-ny/2)/(ny*.36))**2)) for s in C['src']).clamp(0,1)
CO=0
for s in C['src']:
    d=torch.sqrt(((X-s['x'])/s['r'])**2+((Y-ny/2)/(s['r']*s.get('sy',.8)))**2); SR.append((torch.clamp((1-d)*s['r']/2.5,0,1)*torch.exp(-((Z-5)/2.2)**2),s,[(rs.rand(5)*TAU,rs.randint(16,46,5),rs.uniform(-1,1,(5,2))/s['r']*2.6) for _ in range(2)],rs.rand(4)*TAU))
v=torch.zeros((3,nz,ny,nx),device=dev); q=torch.zeros((2,nz,ny,nx),device=dev) # density, heat
g=dict(b=.012,up=.0,conf=.10,cool=.985,fade=.990,erode=.0012,U=.25,stir=.006,drag=.004); g.update(W0=.9,hold=.05,Uc=.02,U0=.25,co=.5); g.update(C.get('g',{}))
CO=g['co']*_l*topf.clamp(min=.3)   # warm air column the steam climbs in
Kt=C['K']; kd=C['kd']; T_=SP+LN+SY if not test else test
refv=[];refq=[];out=None
if not test: out=np.zeros((LN,4,nz,nx),np.float16)
thumbs=[];t0=time.time()
for f in range(T_):
    t=f-SP   # loop time; output covers [SY .. LN+SY)
    w=per(t,gust)
    U=g['U']*(1+.6*w)*(g['U0']+torch.clamp((Z-6)/H,0,1)**.7)
    v=adv(v,v); q=adv(q,v)
    # sources: a boiling surface, several uneven puffs
    for m,s,nn,ph in SR:
        b=0
        for P,c,kk in nn: 
            e=1
            for i in range(5): e=e+.42*torch.sin(kk[i,0]*X+kk[i,1]*Y+TAU*float(c[i])*t/LN+P[i])
            b=b+.5*e
        amp=s['d']*(1+s.get('puff',1.)*(.26*math.sin(TAU*s.get('c',11)*t/LN+ph[0])+.22*math.sin(TAU*7*t/LN+ph[1])+.18*math.sin(TAU*23*t/LN+ph[2])))
        amp=max(amp,.08)
        e=torch.clamp(m*(b-s.get('thr',.35)),0,2)*amp; q[0]+=e*.16; q[1]+=e*.16*s.get('t',1.); v[2]+=m*(s.get('v',.5)-v[2]).clamp(min=0)*.25
    q[0]=torch.clamp(q[0]*g['fade']-g['erode'],0,3)*keepd; q[1]=torch.clamp(q[1]*g['cool'],0,3)*keepd
    fz=g['b']*q[1]+g['up']*torch.clamp(q[0],0,1)
    o=curl(v); om=torch.sqrt((o*o).sum(0)+1e-9); gr=torch.stack([dd(om,2),dd(om,1),dd(om,0)]); gr=gr/torch.sqrt((gr*gr).sum(0)+1e-7)
    v=v+g['conf']*torch.stack([gr[1]*o[2]-gr[2]*o[1],gr[2]*o[0]-gr[0]*o[2],gr[0]*o[1]-gr[1]*o[0]])
    v[2]+=fz
    for P,a,(_,K,_,c,p) in zip(PH,AX,ED):
        sn=torch.sin(P+TAU*c*t/LN+p)*g['stir']
        for i in range(3): v[i]+=float(a[i])*sn
    rel=g['drag']+.15*(1-keepd)+.02*torch.exp(-q[0]*8)
    v[0]+=(U-v[0])*rel; v[1]-=v[1]*rel; v[2]+=(CO-v[2])*rel
    if 'xw' in C:      # side breeze from the alley: keeps the plume off the LED fold, ragged edge instead of a cut
        z_=torch.clamp((C['xw']+.0*Z-X)/14,0,1); v[0]+=C.get('xp',.03)*z_*torch.clamp(q[0]*6,0,1); q*=1-C.get('xe',.05)*z_**1.5
    sm=torch.clamp(q[0]*3,0,1); v[2]+=(g['W0']*(1+.12*per(t,[(1,6,.4),(.6,13,2.)]))-v[2])*g['hold']*sm      # drag balance: warm steam settles at a steady climb
    v[0]+=(U-v[0])*g['Uc']*sm; v[1]-=v[1]*g['Uc']*sm
    v=project(v)
    if not test:
        if 0<=t<SY: refv.append(F.avg_pool3d(v[None],2)[0].half().cpu()); refq.append(q.half().cpu() if t>=SY-60 else None)
        if t>=LN:
            k=t-LN; r=F.interpolate(refv[k][None].to(dev).float(),size=(nz,ny,nx),mode='trilinear')[0]; a=min(1,k/(SY*.55)); a=a*a*(3-2*a)*.35
            lo=F.interpolate(F.avg_pool3d(v[None],2),size=(nz,ny,nx),mode='trilinear')[0]; v=v+(r-lo)*a
            if refq[k] is not None:
                rq=refq[k].to(dev).float(); j=k-(SY-60); e=(rq-q)[0].abs().sum()/rq[0].sum()
                if j%15==0: print('sync err before lock %.4f'%e.item(),flush=True)
                q=q+(rq-q)*min(1,.02+j/59.)**1.5
    if test or t>=SY:
        r_=q[0].flip(0); s=r_*Kt; tau=s.sum(1); front=torch.exp(-(torch.cumsum(s,1)-s))
        cl=torch.exp(-kd*(torch.cumsum(r_,2)-r_)); cr=torch.exp(-kd*(torch.cumsum(r_.flip(2),2).flip(2)-r_)); cb=torch.exp(-kd*.5*(torch.cumsum(r_.flip(0),0).flip(0)-r_))
        o4=torch.stack([tau]+[(s*front*c).sum(1) for c in (cl,cr,cb)])
        if not test: out[t%LN]=o4.half().cpu().numpy()
        elif f%max(1,test//8)==test//8-1: thumbs.append(o4.cpu().numpy())
    if f%200==0: print(f,'%.0fs'%(time.time()-t0),'w %.2f rho %.2f'%(v[2].max().item(),q[0].max().item()),flush=True)
if test:
    import cv2
    cv2.imwrite(f'tmp/g_{n}.png',np.vstack([np.hstack([cv2.resize(((1-np.exp(-a[0]*C.get('vg',1.)))*255).astype(np.uint8),None,fx=2,fy=2) for a in thumbs[:8]]),np.hstack([cv2.resize((np.clip((1-np.exp(-a[0]*C.get('vg',1.)))*(a[1]*.6+a[3]*.6)/(a[0]+1e-3),0,1)*255).astype(np.uint8),None,fx=2,fy=2) for a in thumbs[:8]])]))
else:
    d=np.abs(np.diff(out[:,0].astype(np.float32),axis=0)).mean((1,2)); dw=np.abs(out[0,0].astype(np.float32)-out[-1,0]).mean(); print('steam seam ratio %.3f'%(dw/np.median(d)),'max step ratio %.3f'%(d.max()/np.median(d)),'step@sync end',d[SY-3:SY+3]/np.median(d))
    np.save(f'tmp/{n}_p.npy',out)
print('done %.0fs'%(time.time()-t0))
