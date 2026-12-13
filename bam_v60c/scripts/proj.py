# volume march of the Mantaflow density: optical depth + light from left / right / below / front
import numpy as np, torch, sys
n=sys.argv[1]; K=float(sys.argv[2]); kd=float(sys.argv[3])
import os
LN=int(os.environ.get('LN',1904)); W0=int(os.environ.get('W0',300)); XF=120
r=np.load(f'tmp/{n}/rho.npy',mmap_mode='r'); print(r.shape)
T,nz,ny,nx=r.shape; out=np.zeros((LN,4,nz,nx),np.float16)
for a in range(0,LN,32):
    idx=np.arange(a,min(a+32,LN))
    v=torch.tensor(r[W0+idx].astype(np.float32),device='cuda')/255
    if a<XF:
        w=torch.tensor(np.clip(idx/XF,0,1),dtype=torch.float32,device='cuda'); w=w*w*(3-2*w); v2=torch.tensor(r[W0+LN+np.minimum(idx,XF)].astype(np.float32),device='cuda')/255
        v=v*w[:,None,None,None]+v2*(1-w)[:,None,None,None]
    v=v.flip(1) # row 0 = top
    s=v*K
    front=torch.exp(-(torch.cumsum(s,2)-s))           # y=0 is the viewer side
    tau=s.sum(2)
    cl=torch.exp(-kd*(torch.cumsum(v,3)-v)); cr=torch.exp(-kd*(torch.cumsum(v.flip(3),3).flip(3)-v)); cb=torch.exp(-kd*.6*(torch.cumsum(v.flip(1),1).flip(1)-v))
    o=torch.stack([tau]+[(s*front*c).sum(2) for c in (cl,cr,cb)],1)
    out[idx]=o.half().cpu().numpy()
np.save(f'tmp/{n}_p.npy',out); print(n,out[...].max(),[float(out[:,i].mean()) for i in range(4)])
