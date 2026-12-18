# per-tree sway: each tree its own bend (slow) + per-tier branch-tip flutter and bounce (its own phases), smooth per-tree mask
import numpy as np, cv2, math
from kit import T, TAU, pnoise
class Tree:
    def __init__(s,rng,poly,trunk_x,y_top,y_base,hw,bend,flut,sc,tiers=7):
        s.poly=poly; s.tx=trunk_x; s.yt=y_top; s.yb=y_base; s.hw=hw; s.bend=bend; s.flut=flut
        s.bn=pnoise(rng,0,3,2,5); s.bn2=pnoise(rng,0,3,6,12)           # slow gust + secondary
        s.tiers=[(y_top+(y_base-y_top)*(k+0.5)/tiers,(y_base-y_top)/tiers, pnoise(rng,0,3,10,24), pnoise(rng,0,3,10,24)) for k in range(tiers)]
class Forest:
    def __init__(s,P,sc,trees,feather=18):
        H,W=P.shape[:2]; s.P=P; s.sc=sc; s.trees=trees
        yy,xx=np.mgrid[0:H,0:W].astype(np.float32); s.xx,s.yy=xx,yy
        s.data=[]
        allm=np.zeros((H,W),np.float32)
        for tr in trees:
            m=np.zeros((H,W),np.uint8); cv2.fillPoly(m,[np.round(np.array(tr.poly)*sc).astype(np.int32)],255)
            m=cv2.GaussianBlur(m.astype(np.float32)/255,(0,0),feather*sc)
            ys,xs=np.where(m>0.002); box=(ys.min(),ys.max()+1,xs.min(),xs.max()+1)
            y0,y1,x0,x1=box; X=xx[y0:y1,x0:x1]/sc; Y=yy[y0:y1,x0:x1]/sc
            u=np.clip((tr.yb-Y)/(tr.yb-tr.yt),0,1)                     # 0 base .. 1 top
            r=np.clip(np.abs(X-tr.tx)/tr.hw,0,1.3)                     # 0 trunk .. 1 branch tip
            tw=[np.exp(-((Y-yc)/(0.6*h))**2) for yc,h,_,_ in tr.tiers]
            s.data.append((box,m[y0:y1,x0:x1],u,r,tw)); allm=np.maximum(allm,m)
        s.box=tuple(int(v) for v in (min(d[0][0] for d in s.data),max(d[0][1] for d in s.data),min(d[0][2] for d in s.data),max(d[0][3] for d in s.data)))
    def frame(s,t,src=None):
        src=s.P if src is None else src; sc=s.sc
        dx=np.zeros(src.shape[:2],np.float32); dy=np.zeros(src.shape[:2],np.float32)
        for tr,(box,m,u,r,tw) in zip(s.trees,s.data):
            y0,y1,x0,x1=box
            b=tr.bend*(0.75*tr.bn(t)+0.25*tr.bn2(t))
            ddx=b*u**1.8
            ddy=np.zeros_like(u)
            for (yc,h,fa,fb),w in zip(tr.tiers,tw):
                ddx+=w*tr.flut*fa(t)*r**1.5*(0.5+0.5*u)
                ddy+=w*tr.flut*0.6*fb(t)*r**2            # snow-laden tips bounce
            dx[y0:y1,x0:x1]+=m*ddx*sc; dy[y0:y1,x0:x1]+=m*ddy*sc
        y0,y1,x0,x1=s.box
        mx=(s.xx[y0:y1,x0:x1]-dx[y0:y1,x0:x1]).astype(np.float32); my=(s.yy[y0:y1,x0:x1]-dy[y0:y1,x0:x1]).astype(np.float32)
        out=src.copy(); out[y0:y1,x0:x1]=cv2.remap(src,mx,my,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT)
        return out
