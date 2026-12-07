# rigid sprite cut-out + clean plate + rotate about a pivot
import numpy as np, cv2, math
def poly_alpha(H,W,polys,sc,feather=1.2,lines=()):
    m=np.zeros((H,W),np.uint8)
    for p in polys: cv2.fillPoly(m,[np.round(np.array(p,np.float32)*sc*8).astype(np.int32)],255,lineType=cv2.LINE_AA,shift=3)
    for (a,b,w) in lines: cv2.line(m,tuple(int(v*sc*8) for v in a),tuple(int(v*sc*8) for v in b),255,max(1,int(w*sc)),cv2.LINE_AA,3)
    m=m.astype(np.float32)/255
    return cv2.GaussianBlur(m,(0,0),feather*sc) if feather else m
def clean_plate(P,alpha,sc,grow=4,radius=6):
    k=max(1,int(grow*sc)); hole=(cv2.dilate((alpha>0.02).astype(np.uint8),np.ones((2*k+1,2*k+1),np.uint8))*255)
    u8=(np.clip(P,0,1)*255).astype(np.uint8)
    out=cv2.inpaint(u8,hole,radius*sc+1,cv2.INPAINT_TELEA).astype(np.float32)/255
    return out
class Rigid:
    """sprite = P*alpha; drawn rotated by angle(t) (deg) about pivot, plus optional offset(t)"""
    def __init__(s,P,alpha,pivot,sc):
        ys,xs=np.where(alpha>0.003); pad=int(40*sc)+4
        s.y0,s.y1=max(0,ys.min()-pad),min(P.shape[0],ys.max()+pad); s.x0,s.x1=max(0,xs.min()-pad),min(P.shape[1],xs.max()+pad)
        s.rgb=P[s.y0:s.y1,s.x0:s.x1].copy(); s.a=alpha[s.y0:s.y1,s.x0:s.x1].copy(); s.pv=(pivot[0]*sc-s.x0,pivot[1]*sc-s.y0); s.sc=sc
    def draw(s,img,ang,off=(0,0)):
        M=cv2.getRotationMatrix2D(s.pv,-ang,1.0); M[0,2]+=off[0]*s.sc; M[1,2]+=off[1]*s.sc
        h,w=s.a.shape
        rgb=cv2.warpAffine(s.rgb,M,(w,h),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT)
        a=cv2.warpAffine(s.a,M,(w,h),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)[...,None]
        sl=img[s.y0:s.y1,s.x0:s.x1]; img[s.y0:s.y1,s.x0:s.x1]=sl*(1-a)+np.clip(rgb,0,None)*a
        return img
    def where(s,pt,ang,off=(0,0)):
        # current screen position of a point (real coords) attached to the sprite
        th=math.radians(ang); px,py=(s.pv[0]+s.x0)/s.sc,(s.pv[1]+s.y0)/s.sc; dx,dy=pt[0]-px,pt[1]-py
        return px+dx*math.cos(th)-dy*math.sin(th)+off[0], py+dx*math.sin(th)+dy*math.cos(th)+off[1]

class FlameWarp:
    """bend/stretch one candle flame: tip leans more than the base, own slow lean + fast flicker"""
    def __init__(s,x,yb,yt,hw,sc):
        s.x,s.yb,s.yt,s.hw,s.sc=x*sc,yb*sc,yt*sc,hw*sc,sc; h=s.yb-s.yt; s.h=h
        s.X0,s.X1=int(s.x-4*s.hw-6),int(s.x+4*s.hw+6); s.Y0,s.Y1=int(s.yt-0.9*h-6),int(s.yb+4)
        yy,xx=np.mgrid[s.Y0:s.Y1,s.X0:s.X1].astype(np.float32); s.xx,s.yy=xx,yy
        s.u=np.clip((s.yb-yy)/h,0,1.6)                        # 0 at wick, 1 at tip
        s.fx=np.exp(-((xx-s.x)/(1.5*s.hw))**2)*np.clip((s.Y1-yy)/6,0,1)*np.clip((yy-s.Y0)/(0.5*h),0,1)
    def apply(s,img,lean,stretch):
        # lean in px at the tip (full res), stretch fraction of height
        dx=lean*s.sc*s.u**1.6*s.fx; mx=s.xx-dx
        my=s.yb-(s.yb-s.yy)/(1+stretch*s.fx*np.clip(s.u,0,1)) 
        sub=img[s.Y0:s.Y1,s.X0:s.X1]
        img[s.Y0:s.Y1,s.X0:s.X1]=cv2.remap(img,mx.astype(np.float32),my.astype(np.float32),cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT)
        return img
def star_alpha(P,sc,box,thr,seed_pt,lines=()):
    x0,y0,x1,y1=[int(v*sc) for v in box]; L=P[y0:y1,x0:x1].mean(2)
    m=(L>thr).astype(np.uint8); k=max(3,int(9*sc)|1); m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((k,k),np.uint8))
    n,lab=cv2.connectedComponents(m); sid=lab[int(seed_pt[1]*sc)-y0,int(seed_pt[0]*sc)-x0]; m=(lab==sid).astype(np.uint8)
    ff=m.copy(); h,w=m.shape; mk=np.zeros((h+2,w+2),np.uint8); cv2.floodFill(ff,mk,(0,0),1); m=m|(1-ff)
    A=np.zeros(P.shape[:2],np.float32); A[y0:y1,x0:x1]=m
    for (a,b,wd) in lines:
        t=np.zeros(P.shape[:2],np.uint8); cv2.line(t,tuple(int(v*sc*8) for v in a),tuple(int(v*sc*8) for v in b),255,max(1,int(wd*sc)),cv2.LINE_AA,3); A=np.maximum(A,t/255.)
    return cv2.GaussianBlur(A,(0,0),1.0*sc+0.3).astype(np.float32)
class Pendant(Rigid):
    def draw(s,img,ang,sx=1.0,axis_x=None):
        ax=(axis_x*s.sc-s.x0) if axis_x is not None else s.pv[0]
        S=np.array([[sx,0,ax*(1-sx)],[0,1,0],[0,0,1]],np.float64)
        R=np.vstack([cv2.getRotationMatrix2D(s.pv,-ang,1.0),[0,0,1]]); M=(R@S)[:2]
        h,w=s.a.shape
        rgb=cv2.warpAffine(s.rgb,M,(w,h),flags=cv2.INTER_CUBIC); a=cv2.warpAffine(s.a,M,(w,h),flags=cv2.INTER_LINEAR)[...,None]
        sl=img[s.y0:s.y1,s.x0:s.x1]; img[s.y0:s.y1,s.x0:s.x1]=sl*(1-a)+np.clip(rgb,0,None)*a
        return img
