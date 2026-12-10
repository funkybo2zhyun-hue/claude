# solve the static base so that the rest-pose composite equals the plate exactly:
# composite = (((base + strings) over body_1) over body_2 ...) + lights ; invert the chain
import numpy as np,cv2,pickle,json
PR=pickle.load(open('stage2/prep.pkl','rb')); H,W=PR['H'],PR['W']
J=json.load(open('elements.json',encoding='utf8')); BL=J['bulbs']
def lin(x): return np.where(x<=0.04045,x/12.92,((x+0.055)/1.055)**2.4).astype(np.float32)
P=lin(cv2.cvtColor(cv2.imread('plate_2640x960.png'),cv2.COLOR_BGR2RGB)/255.0)
C=lin(cv2.cvtColor(cv2.imread('clean_bg_2640x960.png'),cv2.COLOR_BGR2RGB)/255.0)
Ss=np.zeros_like(P)
for k,L in PR['strings'].items():
    y0=L['y0']; h=L['pm'].shape[0]; Ss[y0:y0+h]+=L['pm']
SL=Ss
x=P-PR['Lsum']; opaque=np.zeros((H,W),bool)
order=sorted(range(len(BL)),key=lambda i:BL[i]['y'])
HB={}; acc=np.zeros((H,W),bool)
for i in order:                      # hard bodies drawn before i
    HB[i]=acc.copy(); sp=PR['sprites'][i]; pm=sp['sp']; h,w=pm.shape[:2]
    acc[sp['y0']:sp['y0']+h,sp['x0']:sp['x0']+w]|=pm[...,3]>0.85
nfix=0
for i in reversed(order):
    sp=PR['sprites'][i]; pm=sp['sp']; h,w=pm.shape[:2]; X0,Y0=sp['x0'],sp['y0']
    A=pm[...,3]; d=x[Y0:Y0+h,X0:X0+w]; sl=SL[Y0:Y0+h,X0:X0+w]
    sol=(d-pm[...,:3])/np.maximum(1-A,1e-3)[...,None]
    hard=A>0.85; hb=HB[i][Y0:Y0+h,X0:X0+w]
    # dark detail (hook, socket edge) darker than what is behind: the body carries it
    negm=((sol-sl)<0)&(~hard[...,None])&(~hb[...,None])&(A>0)[...,None]   # only on the object itself, never in empty patch area
    tgt=PR['BG'][Y0:Y0+h,X0:X0+w]+sl
    pm[...,:3]=np.where(negm,d-(1-A)[...,None]*tgt,pm[...,:3]); sol=np.where(negm,tgt,sol); nfix+=int(negm.any(-1).sum())
    # soft edge over a lower bulb body: the plate already holds everything there
    m2=(hb&~hard)[...,None]
    pm[...,:3]=np.where(m2,A[...,None]*d,pm[...,:3]); sol=np.where(m2,d,sol)
    d[:]=np.where(hard[...,None],C[Y0:Y0+h,X0:X0+w]+sl,sol)
    opaque[Y0:Y0+h,X0:X0+w]|=hard
print('dark detail px moved into bodies',nfix)
x-=SL
F=PR['FIX']&(~opaque); x[F]=PR['FIXV'][F]
# wire gaps next to bulbs: keep the exact solution unless it went below the true background (then the wire bridge would leave a hole)
Yw=np.array([0.2126,0.7152,0.0722],np.float32)
FB=PR['FIXB']&(~opaque)&(((x@Yw)<0.7*(PR['BG']@Yw))|(x.min(-1)<0)); x[FB]=PR['BG'][FB]; print('gap px set to background',int(FB.sum()))
print('base raw min',float(x.min()),'pixels<0',int((x.min(-1)<-1e-3).sum()))
x=np.maximum(x,0)
PR['C']=x.astype(np.float32)
pickle.dump(PR,open('stage2/prep.pkl','wb'),protocol=4)
