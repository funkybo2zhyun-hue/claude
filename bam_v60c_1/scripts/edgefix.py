# edgefix.py : the painted plate has its first ~10 rows stretched upward. Repaint that band from the picture below it (LaMa, native size)
import cv2,numpy as np,torch,os,sys
K=int(sys.argv[1]) if len(sys.argv)>1 else 11; lama=torch.jit.load(os.path.expanduser('~/video-tools/lama/big-lama.pt'),map_location='cuda').eval()
src=cv2.imread('tmp/plate.png'); H,W=src.shape[:2]; I=src[...,::-1].astype(np.float32)/255; acc=np.zeros_like(I); ws=np.zeros((H,W,1),np.float32); D=256
for x in range(0,W-511,152):
    c=I[:D,x:x+512]; c=np.concatenate([c[K:2*K][::-1]*0+c[K:K+1],c[K:]],0); m=np.zeros((D,512),np.float32); m[:K]=1
    with torch.no_grad(): o=lama(torch.tensor(c.copy()).permute(2,0,1)[None].cuda(),torch.tensor(m)[None,None].cuda())[0].permute(1,2,0).float().cpu().numpy()
    w=np.clip(np.minimum(np.arange(512)+ (1e3 if x==0 else 1),(512-np.arange(512)) + (1e3 if x+512>=W else 0))/180-.25,1e-3,1).astype(np.float32)[None,:,None]**3
    acc[:D,x:x+512]+=o*w; ws[:D,x:x+512]+=w
o=acc/np.maximum(ws,1e-6); a=np.zeros((H,1,1),np.float32); a[:K]=1; a[K]=.5; v=((I*(1-a)+o*a)*255+.5).clip(0,255).astype(np.uint8)[...,::-1]
v[:,-1:]=np.where(ws[:K].min()>0,v[:,-1:],v[:,-1:]); assert ws[:K].min()>0
cv2.imwrite('tmp/zz_edge.png',np.vstack([cv2.resize(q[:36,x:x+660],None,fx=3,fy=3,interpolation=0) for x in (0,660,1320,1980) for q in (src,v)]))
cv2.imwrite('tmp/plate_fix.png',v); os.replace('tmp/plate.png','tmp/plate_old.png'); os.replace('tmp/plate_fix.png','tmp/plate.png')
