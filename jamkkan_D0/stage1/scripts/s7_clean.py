import numpy as np,cv2,torch,os,sys
torch.set_num_threads(max(1,os.cpu_count()-2))
p8=cv2.imread('plate_2640x960.png'); H,W=p8.shape[:2]
P=cv2.cvtColor(p8,cv2.COLOR_BGR2RGB).astype(np.float32)/255
B=cv2.imread('masks/bulbs_all.png',0)>0; Sm=cv2.imread('masks/strings_all.png',0)>0
sky=cv2.imread('masks/sky.png',0)>0; halo=cv2.imread('masks/halos_soft.png',0).astype(np.float32)/255
thin=cv2.imread('masks/static_thin_objects.png',0)>0
E=lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1))
dil=lambda m,r: cv2.dilate(m.astype(np.uint8),E(r))>0
Y=P@np.array([0.2126,0.7152,0.0722],np.float32)
obj=B|Sm
yy=np.arange(H)[:,None]*np.ones((1,W),bool)
solid=cv2.morphologyEx((~sky).astype(np.uint8),cv2.MORPH_OPEN,E(15))>0
k7=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7))
bh7=cv2.morphologyEx(Y,cv2.MORPH_BLACKHAT,k7); th7=cv2.morphologyEx(Y,cv2.MORPH_TOPHAT,k7)
dish=np.zeros((H,W),bool); dish[500:612,1585:1700]=True; dish[512:618,2272:2398]=True; dish[:,55:92]=True; dish[:,2576:2614]=True
R=((bh7>0.012)|(th7>0.025)).astype(np.uint8)
def lineopen(R,angs,L=25):
    lo=np.zeros((H,W),bool)
    for ang in angs:
        k=np.zeros((L,L),np.uint8); c=L//2; dx=np.cos(np.deg2rad(ang)); dy=np.sin(np.deg2rad(ang))
        cv2.line(k,(int(round(c-dx*c)),int(round(c-dy*c))),(int(round(c+dx*c)),int(round(c+dy*c))),1,1)
        lo|=cv2.morphologyEx(R,cv2.MORPH_OPEN,k)>0
    return lo
VERT=[80,85,90,95,100]; HOR=[-6,-3,0,3,6]; ANY=list(range(0,180,15))
Rh=((bh7>0.008)|(th7>0.012)).astype(np.uint8)
LO={'v':lineopen(R,VERT,31),'h':lineopen(Rh,HOR,41),'a':lineopen(R,ANY,21)}
items=np.load('masks/_static_items.npz')
RODS=[[(690,335.5),(820,336.0),(880,333.5),(980,330.0)],[(847,342.3),(915,340.3)]]
kind={'pole_left':'keep','pole_right':'keep','dish_1':'dish','dish_2':'dish','mast_733':'v','mast_875':'v','mast_1750':'v',
      'pole_1905':'v','mast_2290':'v','antenna1_rod':'h','antenna2':'a','antenna3':'a'}
thin_core=np.zeros((H,W),bool)
for k in items.files:
    m=items[k]; t=kind[k]
    if t=='keep': c=m
    elif t=='dish':
        c=m.copy()
    elif k=='antenna1_rod':
        c=np.zeros((H,W),bool)
        c=np.zeros((H,W),bool)
    else:
        c=m&LO[t]
        if t=='v': c&=~dil(B,9)
    thin_core|=c
n,l,st,_=cv2.connectedComponentsWithStats(thin_core.astype(np.uint8),8); kp=np.zeros(n,bool); kp[1:]=st[1:,4]>=10; thin_core=kp[l]
thin_core=dil(thin_core,1)
ns=(~sky)&~dil(obj,6)
dens=cv2.boxFilter(ns.astype(np.float32),-1,(1,41),anchor=(0,0),normalize=True)
sk=np.full(W,H,np.float32)
for x in range(W):
    r=np.nonzero(dens[:,x]>0.9)[0]
    if len(r): sk[x]=r[0]
import scipy.ndimage as ndi
sk2=ndi.median_filter(sk,size=61,mode='nearest')
a,b=1575,1845  # dish_1 + antenna2 + mast 1750 stand on the roof: skyline there is the roof line, search from y=585
for x in range(a,b):
    r=np.nonzero(dens[585:,x]>0.9)[0]
    sk2[x]=585+r[0] if len(r) else sk2[x]
sk2[a:b]=ndi.median_filter(sk2[a:b],size=15,mode='nearest')
below=yy>=sk2[None,:]-15
np.save('masks/_skyline_y.npy',sk2)
nearL=dil(obj,12)|(halo>0)
redl=((P[...,0]-P[...,2])>0.08)&(yy>540)&~dil(obj,14)&~(halo>0.05)   # far red aviation/window lights
static=thin_core|((~sky)&below&~dil(B,8))|((~sky)&~nearL)|dil(redl,1)
static&=~B
cv2.imwrite('masks/static_all.png',(static*255).astype(np.uint8))
near=dil(obj,25)
med=cv2.medianBlur((Y*255).astype(np.uint8),21).astype(np.float32)/255
anom=(np.abs(Y-med)>0.035)&near&~static
objm=(dil(B,4)|dil(Sm,3)|dil(anom,2))
objm&=~(static&~dil(obj,2))
lama=torch.jit.load('C:/Users/JAEHYUN/video-tools/lama/big-lama.pt',map_location='cpu').eval()
def inpaint(img,mask,y0=0,y1=648):
    with torch.no_grad():
        o=lama(torch.from_numpy(img[y0:y1].copy()).permute(2,0,1)[None],torch.from_numpy(mask[y0:y1].astype(np.float32))[None,None])
    o=np.clip(o[0].permute(1,2,0).numpy(),0,1); out=img.copy(); mm=mask[y0:y1]
    out[y0:y1][mm]=o[mm]; return out
I1=inpaint(P,objm)
# ---- halos: sky only
zone=(~below|sky|objm)&~static
known=zone&sky&~dil(obj,10)&~dil(halo>0,6)&~dil(anom,3)&~thin
known[:4]=False
def nconv(img,w,s):
    a=cv2.GaussianBlur(img*w[...,None],(0,0),s); b=cv2.GaussianBlur(w.astype(np.float32),(0,0),s)
    return a/np.maximum(b,1e-6)[...,None], b
# multi-scale normalized convolution, finest scale that has support wins
model=np.zeros_like(I1); have=np.zeros((H,W),np.float32)
for s in (12,24,48,96,192):
    m,b=nconv(I1,known.astype(np.float32),s)
    wgt=np.clip(b/0.15,0,1)*(1-have)
    model+=m*wgt[...,None]; have+=wgt
model/=np.maximum(have,1e-6)[...,None]
model=cv2.GaussianBlur(model,(0,0),6)
fine=I1-cv2.GaussianBlur(I1,(0,0),2.5)
ref=known&(yy<300); sig=fine[ref].std(0)
outl=dil((np.abs(fine)>3*sig).any(-1)&zone,1)
rng=np.random.default_rng(7); ys,xs=np.nonzero(outl); ry,rx=np.nonzero(ref)
k=rng.integers(0,len(ry),len(ys)); fine2=fine.copy(); fine2[ys,xs]=fine[ry[k],rx[k]]
cz=model+fine2
w=zone.astype(np.float32)
clean=np.clip(I1*(1-w[...,None])+cz*w[...,None],0,1)
# atmospheric glow also lies over static things behind the lights: estimate it from the sky and subtract it there
Dg=np.clip(cv2.GaussianBlur(I1,(0,0),2)-model,0,None); wg=(zone&sky&(halo>0)).astype(np.float32)
G=np.zeros_like(I1); hv=np.zeros((H,W),np.float32)
for s_ in (6,14,30):
    a_=cv2.GaussianBlur(Dg*wg[...,None],(0,0),s_); b_=cv2.GaussianBlur(wg,(0,0),s_)
    ww=np.clip(b_/0.2,0,1)*(1-hv); G+=a_/np.maximum(b_,1e-6)[...,None]*ww[...,None]; hv+=ww
G*=np.clip(cv2.GaussianBlur((halo>0).astype(np.float32),(0,0),6)*1.5,0,1)[...,None]
gm=static&(halo>0)&~B
clean[gm]=np.clip(I1[gm]-G[gm],0,1)
# masts that lost pixels inside bulb glow: redraw them along their own line
for k in ['mast_733','mast_875','mast_1750','pole_1905','mast_2290']:
    m=items[k]; core=m&thin_core
    ys_,xs_=np.nonzero(core)
    if len(ys_)<30: continue
    A=np.polyfit(ys_,xs_,1)
    rows=np.unique(ys_); wid=max(2.0,np.median([ (core[r]).sum() for r in rows ])-2)
    top=np.nonzero(m.any(1))[0].min(); bot=ys_.max()
    for r in range(top,bot+1):
        if core[r].any(): continue
        nr=sorted(rows,key=lambda r2:abs(r2-r))[:40]
        py=[r2 for r2 in nr for _ in range(1)]; px=[np.median(np.nonzero(core[r2])[0]) for r2 in nr]
        A2=np.polyfit(py,px,1) if len(set(py))>3 else A
        xc=A2[0]*r+A2[1]
        okr=[r2 for r2 in rows if abs(r2-r)<=60 and r2<sk2[int(round(A[0]*r2+A[1]))]-3]
        if not okr: continue
        nb=sorted(okr,key=lambda r2:abs(r2-r))[:15]
        col=np.median(np.concatenate([clean[r2][core[r2]] for r2 in nb]),0)
        for xx in range(int(np.floor(xc-wid/2-1)),int(np.ceil(xc+wid/2+1))+1):
            a_=np.clip(min(xx-(xc-wid/2), (xc+wid/2)-xx)+0.5,0,1)
            if 0<=xx<W and a_>0: clean[r,xx]=clean[r,xx]*(1-a_)+col*a_
    print('mast',k,A,wid,top,bot)
# antenna rod continues behind bulb B03: redraw it through the gap with its own colour
hz=cv2.imread('masks/halos_soft.png',0)>20
for poly in RODS:
    px_=[q[0] for q in poly]; py_=[q[1] for q in poly]
    xs_=np.arange(px_[0],px_[-1]+1); yf_=np.interp(xs_,px_,py_)
    samp=[P[int(round(y)),x] for x,y in zip(xs_,yf_) if not hz[int(round(y)),x] and not dil(B,5)[int(round(y)),x]]
    col=np.median(samp,0) if samp else np.array([0.3,0.2,0.18])
    for x,yf in zip(xs_,yf_):
        yi=int(np.floor(yf)); fr=yf-yi
        for yy_,a_ in ((yi,1-fr),(yi+1,fr)):
            a_*=0.9; clean[yy_,x]=clean[yy_,x]*(1-a_)+col*a_
    print('rod col',col)
cv2.imwrite('clean_bg_2640x960.png',cv2.cvtColor((clean*255+0.5).astype(np.uint8),cv2.COLOR_RGB2BGR))
hl=np.clip(P-clean,0,1)*(~B)[...,None]
np.save('masks/_halo_light_f32.npy',hl.astype(np.float16))
cv2.imwrite('masks/halo_light_x4.png',cv2.cvtColor((np.clip(hl*4,0,1)*255+0.5).astype(np.uint8),cv2.COLOR_RGB2BGR))
cv2.imwrite('masks/inpaint_mask_objects.png',(objm*255).astype(np.uint8))
cv2.imwrite('masks/halo_zone.png',(zone*255).astype(np.uint8))
print('ok',sig,outl.sum())
if os.environ.get('DBG'):
    for (x,y) in [(878,440),(872,440),(690,530),(700,540),(1058,590)]:
        print((x,y),'static',static[y,x],'zone',zone[y,x],'known',known[y,x],'objm',objm[y,x],'thin',thin[y,x],'w',round(float(w[y,x]),2),
          'P',P[y,x].round(3),'I1',I1[y,x].round(3),'model',model[y,x].round(3),'clean',clean[y,x].round(3))
