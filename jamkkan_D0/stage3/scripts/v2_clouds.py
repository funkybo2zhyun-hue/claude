# cloud plate -> horizontally periodic, graded multiplicative sky-detail maps (2 scales)
import numpy as np,cv2
def lin(x): return np.where(x<=0.04045,x/12.92,((x+0.055)/1.055)**2.4).astype(np.float32)
Yw=np.array([0.2126,0.7152,0.0722],np.float32)
src=cv2.cvtColor(cv2.imread('stage3/src/jamkkan_D0_clouds_0d537aba.png'),cv2.COLOR_BGR2RGB)
FE=45
HS=640                      # sky rows used (plate y 0..639)
def periodic(img,P,ov):
    """columns [0,P) periodic; joint at P via min-error vertical seam over an overlap of ov px"""
    A=img[:,P:P+ov].astype(np.float32); B=img[:,0:ov].astype(np.float32)   # B continues after A
    e=np.abs(A-B).sum(-1) if A.ndim==3 else np.abs(A-B)
    e=e.copy(); e[:,:FE+1]=1e9; e[:,-FE-1:]=1e9          # seam stays inside so the feather completes
    h,w=e.shape; cost=e.copy(); bk=np.zeros((h,w),np.int32)
    for y in range(1,h):
        l=np.r_[np.inf,cost[y-1,:-1]]; r=np.r_[cost[y-1,1:],np.inf]; c=cost[y-1]
        st=np.stack([l,c,r]); j=st.argmin(0); bk[y]=j-1; cost[y]+=st.min(0)
    seam=np.zeros(h,np.int32); seam[-1]=int(cost[-1].argmin())
    for y in range(h-1,0,-1): seam[y-1]=seam[y]+bk[y,seam[y]]
    out=img[:,:P].copy().astype(np.float32)
    # left of the seam: take B's continuation (A region replaced by B at the start columns)
    for y in range(h):
        s=seam[y]; w_=np.clip((np.arange(ov)-s+FE)/(2.0*FE),0,1)    # feather across the seam
        if A.ndim==3: w_=w_[:,None]
        out[y,:ov]=B[y]*w_+A[y]*(1-w_)
    return out,seam
def build(scale_w,P,ov):
    sc=scale_w/src.shape[1]; im=cv2.resize(src,(scale_w,int(round(src.shape[0]*sc))),interpolation=cv2.INTER_AREA)
    hz=int(round(im.shape[0]*0.897))            # cloud horizon row (bottom haze line) -> plate skyline ~ y 600
    y0=hz-600; band=im[y0:y0+HS]
    L=lin(band/255.0)@Yw
    per,_=periodic(L[...,None],P,ov); per=per[...,0]
    # ratio to the per-row mean: keeps the cloud forms, drops the cloud plate's own gradient and blue cast
    rm=per.mean(1,keepdims=True); R=per/np.maximum(rm,1e-4)
    return R.astype(np.float32),y0
R1,_=build(3400,2900,480)          # main layer: period 2900 px (> 2640), 1 period / loop
R2,_=build(2000,1450,400)          # small far layer: period 1450 px, scrolled 1 period / loop = half speed (parallax)
np.savez_compressed('stage3/clouds.npz',R1=R1,R2=R2,P1=2900,P2=1450)
print('R1',R1.shape,R1.min(),R1.max(),R1.mean(),' R2',R2.shape,R2.min(),R2.max())
