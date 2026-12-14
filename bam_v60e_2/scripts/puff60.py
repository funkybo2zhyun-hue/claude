# more cloud heaps for the near and middle strips: loose overlapping dabs, colours picked from the heaps of the plate
import sys; import numpy as np,cv2
z=dict(np.load('tmp/sky.npz')); HT=480; G=z['G']
bgr=lambda *c:np.array(c[::-1],np.float32)/255
HI,LT,MD,DK,WM=bgr(104,132,180),bgr(79,101,148),bgr(60,69,112),bgr(48,52,90),bgr(126,78,94)
def heap(P,items,seed):
    r=np.random.RandomState(seed); pm=np.zeros((HT,P,4),np.float32)
    def dab(x,y,rx,ry,an,col,al):
        R=int(max(rx,ry))+4; m=np.zeros((2*R,2*R),np.float32); cv2.ellipse(m,(int((R+x%1)*8),int((R+y%1)*8)),(int(rx*8),int(ry*8)),an,0,360,1.,-1,cv2.LINE_AA,3); m=cv2.GaussianBlur(m,(0,0),.8)*al
        ix=(np.arange(2*R)+int(x)-R)%P; iy=np.arange(2*R)+int(y)-R; ok=(iy>=0)&(iy<HT); m=m[ok][...,None]; q=pm[np.ix_(iy[ok],ix)]; pm[np.ix_(iy[ok],ix)]=q*(1-m)+np.concatenate([col*m,m],-1)
    for x0,y0,x1,y1,h in items:     # a drifting chain of puffs along a line; every puff is its own small pile
        L=np.hypot(x1-x0,y1-y0); n=max(3,int(L/(h*.42))); pf=[]
        for i in range(n):
            u=(i+.5)/n+r.uniform(-.25,.25)/n; e=np.sin(np.pi*np.clip(u,.04,.96))**.55*r.uniform(.62,1.1); pf.append((x0+(x1-x0)*u,y0+(y1-y0)*u+r.uniform(-.16,.16)*h,h*.42*e))
        for x,y,R in sorted(pf,key=lambda q:q[1]):
            for ly in range(3):
                for _ in range(int(16+R*1.1)):
                    a=r.uniform(0,2*np.pi); d=np.sqrt(r.rand())*(1.12,1.,.86)[ly]; dx,dy=np.cos(a)*d*1.18,np.sin(a)*d*.86
                    if dy>.35 and r.rand()<.4: continue
                    li=np.clip(-dy*.75-dx*.30+.45+r.normal(0,.16),0,1); c=MD+(LT-MD)*np.clip(li*2,0,1)+(HI-LT)*np.clip(li*2-1.1,0,1)
                    if dy>.1: w=np.clip(dy*1.3+r.normal(0,.2),0,1); c=c*(1-w)+(WM if r.rand()<.6 else DK)*w
                    s=R*(.34,.27,.17)[ly]*r.uniform(.7,1.3); dab(x+dx*R,y+dy*R,max(2.2,s*1.3),max(1.8,s*.85),r.uniform(-30,30),c,(.42,.62,.75)[ly])
            for _ in range(5): a=r.uniform(0,2*np.pi); dab(x+np.cos(a)*R*1.45,y+np.sin(a)*R*.95,r.uniform(2,4.5),r.uniform(1.5,3),r.uniform(-30,30),MD*.6+LT*.4,.40)
    return pm
def under(top,bot): return bot*(1-top[...,3:])+top
z['N']=under(z['N'],heap(900,[(395,58,560,118,74),(640,40,800,92,60),(800,150,880,166,34)],41)).astype(np.float32)
z['M']=under(z['M'],heap(620,[(490,178,596,206,38),(292,168,372,196,32)],70)).astype(np.float32)
np.savez('tmp/sky.npz',**z); v=[np.repeat(G[:,None],z[k].shape[1],1)*(1-z[k][...,3:])+z[k][...,:3] for k in 'NMF']; cv2.imwrite('tmp/strips.png',(np.concatenate(v,1)*255).clip(0,255).astype(np.uint8)[:260])
