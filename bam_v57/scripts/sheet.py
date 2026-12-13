import sys; sys.path.insert(0,'scripts'); from geo import *; import pickle
b=cv2.imread('tmp/base.png'); al=pickle.load(open('tmp/layers.pkl','rb'))['WA']; A=cv2.cvtColor((al*220).astype(np.uint8),8)
f=lambda i,b_,s:cv2.resize(i[b_[1]:b_[3],b_[0]:b_[2]],None,fx=s,fy=s,interpolation=2)
z=[np.hstack([f(i,(1320,400,1460,620),4) for i in (b,A)]),np.hstack([np.clip(f(i,(980,340,1230,530),3)*1.3,0,255).astype(np.uint8) for i in (b,A)])]; m=max(x.shape[1] for x in z); cv2.imwrite('tmp/z1.png',np.vstack([cv2.copyMakeBorder(x,0,6,0,m-x.shape[1],0) for x in z]))
def st(ns,o):
    r=[cv2.imread(f'tmp/x_{n}.png') for n in ns]; m=max(x.shape[1] for x in r); cv2.imwrite(o,np.vstack([cv2.copyMakeBorder(x,0,6,0,m-x.shape[1],0) for x in r]))
st(['w7','w9'],'tmp/y3.png'); st(['w6','w11','w10'],'tmp/y6.png')
