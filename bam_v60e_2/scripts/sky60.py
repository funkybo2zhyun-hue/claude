# painted clouds of the plate -> three wrapping strips (near puffs, middle bank, far pink field). the missing part of each strip is closed by LaMa across its own wrap, so there is no seam.
import sys; sys.path.insert(0,'scripts'); from geo2 import *
import torch,os,pickle
D=pickle.load(open('tmp/layers.pkl','rb')); S0=D['sky0']; SK=D['SK']; HT=480
lu=lambda a:a@np.array([.0722,.7152,.2126],np.float32)
src=open('tmp/prep1b_cpu.py',encoding='utf8').read(); exec(src[src.index('lama='):src.index("def dil")])
kn=cv2.erode((SK>.98).astype(np.uint8),np.ones((9,9),np.uint8))[:HT]
kn[:,1112:1152]=0; kn[:125,1086:1262]=0                                      # poles and insulators: whatever was behind them is filled
G=np.stack([np.polyval(np.polyfit(np.arange(0,135)/300.,np.median(S0[0:135,960:1048,c],1),1),np.minimum(np.arange(HT),230)/300.) for c in range(3)],-1).astype(np.float32)
kn2=cv2.erode((SK>.98).astype(np.uint8),np.ones((7,7),np.uint8))[:HT]; kn2[:,1128:1152]=0; kn2[:30,1040:1262]=0; L0=lu(S0)[:HT]; Yi=np.arange(HT)[:,None]; kn=kn*((Yi<205)|(cv2.erode(cv2.morphologyEx(((L0>.27)).astype(np.uint8),cv2.MORPH_OPEN,np.ones((9,9),np.uint8)),np.ones((7,7),np.uint8))>0)); kn[300:,1148:]=0
def strip(P,x0,x1):
    C=np.repeat(G[:,None],P,1).copy(); w=x1-x0; C[:,:w]=np.where(kn2[:,x0:x1,None]>0,S0[:HT,x0:x1],C[:,:w]); return C
ss=lambda x:np.clip(x,0,1)**2*(3-2*np.clip(x,0,1)); Y=np.arange(HT,dtype=np.float32)[:,None]
def matte(C,lo,hi):
    d=np.abs(cv2.GaussianBlur(C,(0,0),.6)-G[:,None]).max(-1); a=ss((d-lo)/(hi-lo)); col=np.clip((C-(1-a[...,None])*G[:,None])/np.maximum(a[...,None],.06),0,1); return a,col
def discs(L,x0,w): 
    X=np.arange(w,dtype=np.float32)[None]+x0; m=np.zeros((HT,w),np.float32)
    for cx,cy,r in L: m=np.maximum(m,np.clip((r-np.hypot(X-cx,Y-cy))/3.+.5,0,1))
    return m
kn0=lambda C,x:1.
UN=strip(700,640,1262); UM=strip(760,640,1262)
x=np.arange(700,dtype=np.float32)[None]+640; ln=np.where(x<745,86,np.minimum(86+(x-745)*.186,122)); a,col=matte(UN,.05,.16); N_=np.dstack([col,a*ss((ln-Y)/7+.5)*(x>708)*(x<952)])
x=np.arange(760,dtype=np.float32)[None]+640; ln=np.where(x<745,86,np.minimum(86+(x-745)*.186,122)); a,col=matte(UM,.045,.16)
left=np.maximum(discs([(778,117,27),(797,141,34),(781,161,25),(800,186,32),(775,199,17)],640,760),np.clip((x-806)/4,0,1)); right=1-np.clip((x-1000)/36,0,1); wh=discs([(1071,177,13),(1087,171,14),(1104,172,14),(1060,181,8)],640,760)
M_=np.dstack([col,a*(1-ss((ln-Y)/7+.5))*np.maximum(left*right,wh)*(1-ss((Y-176-20*ss((x-840)/90))/28))])
from field2 import field
FP=380; F=field(FP,HT,seed=3)[0].astype(np.float32); x=np.arange(FP,dtype=np.float32)[None]; wob=17*np.sin(x/FP*2*np.pi)+11*np.sin(x/FP*2*np.pi*3+1.4)+6*np.sin(x/FP*2*np.pi*7+1); nz=cv2.GaussianBlur(np.abs(F-G[:,None]).max(-1),(0,0),1.5); full=ss((Y-178-wob)/62); fa=np.clip(full*1.9-.9+ss((nz-.10)/.14)*.9,0,1)*ss((Y-165-wob)/25)*(full>0); fa=np.maximum(fa,ss((Y-222-wob)/25)); F_=np.dstack([F,fa])
# the bank's left end: a slope that thins into loose dabs instead of a straight cut
_r=np.random.RandomState(8); _n=np.zeros((HT,760),np.float32); _xs=np.arange(760,dtype=np.float32)[None]
for _ in range(900): _cx,_cy,_l,_h=_r.uniform(95,230),_r.uniform(85,215),_r.uniform(5,13),_r.uniform(2.5,5); cv2.ellipse(_n,(int(_cx),int(_cy)),(int(_l),int(_h)),_r.uniform(-25,25),0,360,float(_r.uniform(-1,1)),-1,cv2.LINE_AA)
_n=cv2.GaussianBlur(_n,(0,0),.8); _e=126+np.clip(150-Y,0,None)*.95+np.clip(Y-170,0,None)*1.1; _t=(_xs-_e)/46; _m=np.where(_t>=1,1,ss((_t+.42*_n*(1-np.clip(_t,0,1)))*1.15)); M_[...,3]*=np.where(_xs<330,_m*ss((_xs-112)/14),1)
N_=np.concatenate([N_,np.zeros((HT,200,4),N_.dtype)],1); M_=M_[:,:620].copy(); M_[:,-60:,3]*=np.linspace(1,0,60)[None]      # v60: three clearly different speeds, 900 / 620 / 380 px a loop
for q in (N_,M_,F_):
    q[...,:3]*=q[...,3:]
np.savez('tmp/sky.npz',G=G,N=N_.astype(np.float32),M=M_.astype(np.float32),F=F_.astype(np.float32),S=SK)
v=[np.repeat(G[:,None],q.shape[1],1)*(1-q[...,3:])+q[...,:3] for q in (N_,M_,F_)]; cv2.imwrite('tmp/strips.png',(np.concatenate(v,1)*255).clip(0,255).astype(np.uint8)); cv2.imwrite('tmp/strips2.png',(np.concatenate([np.concatenate([q,q],1) for q in (UM,F)],1)*255).clip(0,255).astype(np.uint8))
