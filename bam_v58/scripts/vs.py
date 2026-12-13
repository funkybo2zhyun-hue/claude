import numpy as np,cv2,sys
a=np.load(sys.argv[1],mmap_mode='r'); n=len(a); ids=np.linspace(n*0.3,n-1,8).astype(int)
r=[]
for i in ids:
    s=a[i].astype(np.float32).sum(1)/255*float(sys.argv[3]); s=1-np.exp(-s); r.append(cv2.resize((s[::-1]*255).astype(np.uint8),None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC))
cv2.imwrite(sys.argv[2],np.hstack(r))
