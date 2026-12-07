import sys; sys.path.insert(0,'.')
import numpy as np,cv2
from kit import load, circle_mask
from flow import floor_bg
from strand import Swirl, itp, RA, RR
def clean14(P,sc):
    H,W=P.shape[:2]
    yy,xx=np.mgrid[0:H,0:W].astype(np.float32); a=np.arctan2(yy-480*sc,xx-1330*sc); r=np.hypot(xx-1330*sc,yy-480*sc)
    rho=r/(itp(a,RA,RR)*sc)
    M=np.clip((rho-0.62)/0.08,0,1)*np.clip((1.46-rho)/0.08,0,1)
    M*=1-np.clip(1-circle_mask(H,W,(1335,742),704,sc,14),0,1); M*=1-circle_mask(H,W,(1325,735),90,sc,40)
    warm=np.clip(((P[...,0]-P[...,2])-0.02)/0.10,0,1)                 # gold only, keep blue glass sheen
    warm=cv2.GaussianBlur(warm,(0,0),1.2*sc+0.3)
    D=np.clip(P-floor_bg(P,sc,71),0,None)
    return (P-D*(M*warm)[...,None]).astype(np.float32), M
if __name__=='__main__':
    sc=0.5; P=load('14c',sc); H,W=P.shape[:2]
    P0,M=clean14(P,sc)
    S=Swirl(sc,n=int(sys.argv[1]) if len(sys.argv)>1 else 40000)
    out=[]
    for t in (0,4,8):
        core,haze=S.render(H,W,t,amp=float(sys.argv[2]) if len(sys.argv)>2 else 3.0)
        img=1-(1-P0)*(1-np.clip(haze*0.5,0,1)); img=1-(1-img)*(1-np.clip(core,0,1))
        out.append(img)
    cv2.imwrite('qc/sw.jpg',(np.clip(np.vstack(out[:2]),0,1)[...,::-1]*255).astype(np.uint8))
    cv2.imwrite('qc/swc.jpg',(np.clip(np.hstack([P[0:300,700:1150],out[0][0:300,700:1150]]),0,1)[...,::-1]*255).astype(np.uint8))
