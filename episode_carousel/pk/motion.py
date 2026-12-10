import numpy as np,cv2
BPM=118.0; BEAT=60/BPM
def loopN(fps,beats=32): return int(round(beats*BEAT*fps))
def spring(drive,fps,f0,zeta,reps=4):
    """periodic steady-state response of 2nd-order system to periodic drive array"""
    n=len(drive); w=2*np.pi*f0; dt=1/fps
    x=drive[0]; v=0.0; out=np.zeros(n)
    sub=8; h=dt/sub
    for r in range(reps):
        for i in range(n):
            d=drive[i]
            for _ in range(sub):
                a=w*w*(d-x)-2*zeta*w*v
                v+=a*h; x+=v*h
            out[i]=x
    return out
def rot_about(px,py,deg):
    return cv2.getRotationMatrix2D((float(px),float(py)),float(deg),1.0)
def warp_piece(rgb,a,M,shape):
    H,W=shape
    r=cv2.warpAffine(rgb,M,(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    aa=cv2.warpAffine(a,M,(W,H),flags=cv2.INTER_LINEAR,borderValue=0)
    return r,aa
def over(dst,rgb,a):
    a3=a[...,None]
    return dst*(1-a3)+rgb.astype(np.float32)*a3
