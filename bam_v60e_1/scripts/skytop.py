# sky matte up to the very top row (the old stretched band had cut it off); run after edgefix.py on a fresh sky.npz
import numpy as np,cv2
z=dict(np.load('tmp/sky.npz')); S=z['S'].copy(); p=cv2.imread('tmp/plate.png').astype(np.float32)/255; l=p@np.array([.114,.587,.299],np.float32)
a=np.clip((cv2.GaussianBlur(l,(0,0),.5)-.24)/.12,0,1); a=a*a*(3-2*a); x0,x1=1374,1550
r=np.arange(S.shape[0])[:12,None]; w=np.clip((10-r)/2.,0,1); S[:12,x0:x1]=np.maximum(S[:12,x0:x1],a[:12,x0:x1]*w); z['S']=S.astype(z['S'].dtype); np.savez('tmp/sky.npz',**z)
