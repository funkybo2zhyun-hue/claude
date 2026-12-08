import cv2,numpy as np
def light_mask(P,lo=0.50,hi=0.80,extra=None):
    """emissive parts of the plate (lamps, lit windows, signs, lightboxes, bulbs) + a short halo"""
    lum=cv2.GaussianBlur(P,(0,0),0.8).max(2)
    m=np.clip((lum-lo)/(hi-lo),0,1)
    th=lum-cv2.morphologyEx(lum,cv2.MORPH_OPEN,np.ones((7,7),np.uint8))     # small point lights (far windows, bulbs) also stay alive
    m=np.maximum(m,np.clip((th-0.08)/0.12,0,1)*np.clip((lum-0.25)/0.15,0,1))
    if extra is not None: m=np.maximum(m,extra)
    k=np.clip(m+0.8*cv2.GaussianBlur(m,(0,0),4)+0.35*cv2.GaussianBlur(m,(0,0),18),0,1)
    return k
def kill(P,keep=None,gain=0.62,gamma=1.35,desat=0.30,shadow=(0.13,0.07,0.035),vig=0.25,lo=0.50,hi=0.80,extra=None):
    """static base grade: crush everything that does not emit light, unify shadows to one deep navy, leave lights alive"""
    H,W=P.shape[:2]; K=light_mask(P,lo,hi,extra) if keep is None else keep
    g=P.mean(2,keepdims=True)
    b=P*(1-desat)+g*desat                          # less colour noise in the dark areas
    b=np.power(np.clip(b,0,1),gamma)*gain            # push down + deepen shadows
    sh=np.array(shadow,np.float32)
    b=b+sh*(1-np.clip(g*2.2,0,1))*0.6               # shadows lean to one deep navy (BGR)
    yy,xx=np.mgrid[0:H,0:W].astype(np.float32); r=np.sqrt(((xx-W/2)/(W/2))**2+((yy-H/2)/(H/2))**2)
    v=1-vig*np.clip((r-0.55)/0.75,0,1)**1.6         # edge vignette (static)
    b=b*v[...,None]
    K3=K[...,None]
    return np.clip(P*K3*np.maximum(v[...,None],0.85)+b*(1-K3),0,1).astype(np.float32),K
