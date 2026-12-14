# far sunset field: painted with overlapping flat dabs in the colours of the plate, wraps at P
import numpy as np, cv2
def wn(P,HT,seed,sx,sy):
    n=np.tile(np.random.RandomState(seed).randn(HT+80,P).astype(np.float32),(1,3)); n=cv2.GaussianBlur(n,(0,0),sigmaX=sx,sigmaY=sy)[40:40+HT,P:2*P]; return n/n.std()
def field(P,HT,y0=150,seed=3):
    Y,X=np.mgrid[0:HT,0:P].astype(np.float32); n=wn(P,HT,seed,46,12)+.5*wn(P,HT,seed+1,18,7)+.2*wn(P,HT,seed+2,8,4)
    n/=n.std(); dn=np.roll(n,-9,0); dn[-9:]=n[-9:]; under=np.clip((n-dn)*1.1,-1.5,1.5)                      # cloud above, gap below = lit underside
    q=np.clip((Y-200)/210,0,1); t=n*.42+under*.62+(q-.42)*2.5
    S=np.array([(-2.2,58,72,104),(-1.3,74,78,112),(-.7,92,84,120),(-.2,118,92,124),(.25,150,104,128),(.7,188,114,126),(1.2,216,124,124),(1.8,232,138,130),(2.6,238,152,138)],np.float32)
    pal=lambda v:np.stack([np.interp(v,S[:,0],S[:,c]) for c in (3,2,1)],-1).astype(np.float32)/255
    k=2; C=cv2.resize(pal(cv2.GaussianBlur(np.tile(t,(1,3)),(0,0),12)[:,P:2*P]),(P*k,HT*k),interpolation=1); r=np.random.RandomState(seed+9); st=np.linspace(-2.2,2.6,13)
    for R,cnt,al in ((20,700,.55),(12,2600,.62),(7.5,5200,.60),(4.5,5200,.5)):
        pos=np.c_[r.rand(cnt)*P,y0-30+r.rand(cnt)*(HT-y0+40)]; b=cv2.GaussianBlur(np.tile(t,(1,3)),(0,0),max(R*.35,.1))[:,P:2*P]; gx=cv2.Sobel(b,5,1,0)
        for x,y in pos:
            yi,xi=min(int(y),HT-1),int(x)%P; v=b[max(yi,0),xi]+r.randn()*.10; v=st[np.abs(st-v).argmin()]*.7+v*.3; c=pal(np.array([v]))[0]*(1+r.randn()*.018); w_,h_=R*r.uniform(1.0,1.75),R*r.uniform(.5,.85); an=r.uniform(-14,14)
            m=int(max(w_,h_)*k)+4; X0,Y0=int(x*k)-m,int(y*k)-m; M=np.zeros((2*m,2*m),np.uint8); cv2.ellipse(M,((m*16+int(x*k%1*16)),(m*16+int(y*k%1*16))),(int(w_*k*16),int(h_*k*16)),an,0,360,255,-1,cv2.LINE_AA,4)
            a=(M.astype(np.float32)/255*al*r.uniform(.6,1.2)).clip(0,1); ys=np.arange(Y0,Y0+2*m); ok=(ys>=0)&(ys<HT*k); xs=np.arange(X0,X0+2*m)%(P*k); ii=np.ix_(ys[ok],xs); aa=a[ok][...,None]; C[ii]=C[ii]*(1-aa)+c*aa
    C=cv2.GaussianBlur(np.concatenate([C[:,-16:],C,C[:,:16]],1),(0,0),.7)[:,16:-16]; return cv2.resize(C,(P,HT),interpolation=cv2.INTER_AREA),t
if __name__=='__main__':
    import sys
    s0=cv2.imread('tmp/base.png')[:480,874:1262]; o=[s0]
    for s in (3,11,29,47): o.append((field(520,480,seed=s)[0]*255).clip(0,255).astype(np.uint8))
    cv2.imwrite('tmp/fl.png',np.hstack(o)[140:])
