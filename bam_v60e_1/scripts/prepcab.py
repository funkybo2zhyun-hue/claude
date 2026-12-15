# cut the painted loop of cable on the right pole, fill the pole behind it (LaMa), keep both
import cv2,numpy as np,torch,os,pickle
D=pickle.load(open('tmp/layers60.pkl','rb')); b=D['base'].copy(); H,W=b.shape[:2]; lin=None
L=[(2505,322),(2494,346),(2482,372),(2470,400),(2459,430),(2449,460),(2441,490),(2434,520),(2430,548),(2428,576)]; R=[(2507,322),(2504,352),(2496,380),(2486,410),(2474,442),(2464,470),(2455,500),(2447,530),(2443,552),(2442,576)]
S=8; m=np.zeros((H,W),np.uint8); cv2.fillPoly(m,[np.round(np.float32([(x-1.5,y) for x,y in L]+[(x+1.5,y) for x,y in R[::-1]])*16).astype(np.int32)],255,cv2.LINE_AA,4); a=m.astype(np.float32)/255
lama=torch.jit.load(os.path.expanduser('~/video-tools/lama/big-lama.pt'),map_location='cuda').eval(); y0,x0=200,2384; n=256
cr=lambda z,y:z[y:y+n*2,x0:x0+n]
c=b[190:190+512,2384:2384+256]; mk=cv2.dilate(a,np.ones((7,7)))[190:702,2384:2640]; mk=(mk>.02).astype(np.float32)
with torch.no_grad(): o=lama(torch.tensor(c[...,::-1].copy()).permute(2,0,1)[None].float().cuda(),torch.tensor(mk)[None,None].cuda())[0].permute(1,2,0).float().cpu().numpy()[...,::-1]
w=cv2.GaussianBlur(mk,(0,0),1.)[...,None]; w=np.maximum(w,mk[...,None]); col=b.copy(); b[190:702,2384:2640]=c*(1-w)+o*w
# the ends stay painted where they are
f=np.clip((np.mgrid[0:H,0:W][0]-318)/6,0,1)*np.clip((578-np.mgrid[0:H,0:W][0])/4,0,1); f=f.astype(np.float32)[...,None]; bb=D['base']*(1-f)+b*f
D['base']=bb.astype(np.float32); pickle.dump(dict(a=(a*f[...,0]).astype(np.float32),c=col.astype(np.float32)),open('tmp/pcab.pkl','wb'),4); pickle.dump(D,open('tmp/layers60.pkl','wb'),4)
g=lambda z:np.clip(cv2.resize(z[300:600,2390:2560],None,fx=3,fy=3)**.7*255,0,255).astype(np.uint8); cv2.imwrite('tmp/pc.png',np.hstack([g(col),g(bb),g(np.repeat(a[...,None],3,2))]))
