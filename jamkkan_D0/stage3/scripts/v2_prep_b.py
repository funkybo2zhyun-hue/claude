# v02 prep B: plants (premult layers, underlay, weight/phase maps, gust-driven angle series),
# tank highlights, far red lights, extra windows, B02 donor light, cloud mask, light-pool field
import numpy as np,cv2,pickle,json,math,torch,sys
sys.path.insert(0,'scripts')
exec(open('scripts/v2_dyn.py',encoding='utf8').read().split('N=3*T*SUB')[0])   # T,FPS,BAR,gust_f,F_at
PR=pickle.load(open('stage2/prep.pkl','rb')); C0=PR['C']; H,W=PR['H'],PR['W']
J=json.load(open('elements.json',encoding='utf8')); BL=J['bulbs']
P8=cv2.cvtColor(cv2.imread('plate_2640x960.png'),cv2.COLOR_BGR2RGB); Ps=P8.astype(np.float32)/255
def lin(x): return np.where(x<=0.04045,x/12.92,((x+0.055)/1.055)**2.4).astype(np.float32)
yy,xx=np.mgrid[:H,:W]
SAM=dict(np.load('stage3/sam_props.npz'))
skyA=np.load('stage3/skyA.npy'); sky=cv2.imread('masks/sky.png',0)>127
thin=cv2.imread('masks/static_thin_objects.png',0)>127
bul=cv2.imread('masks/bulbs_id_u8.png',0)>0
strs=np.zeros((H,W),bool)
for k in ('S1','S2','S3'): strs|=cv2.imread('masks/strings/%s.png'%k,0)>127
def dil(m,r): return cv2.dilate(m.astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1)))>0
pole=cv2.GaussianBlur(thin.astype(np.float32),(0,0),0.5)
excl=dil(bul,3)|dil(strs,2)
# ---------- plants: (name, period s, tip amp deg, flutter deg, flutter cycles/loop)
PL=[('palm_right',1.7,2.2,0.55,31),('tree_left',2.1,1.5,0.45,27),('plant_r2',1.25,1.3,0.5,37),
    ('plant_l1',1.0,1.4,0.4,41),('plant_l3',1.15,1.2,0.35,39),
    ('plant_l4',1.05,1.3,0.4,43),('tree_mid',1.35,1.5,0.4,35),('palm_pot',0.9,1.7,0.5,45),
    ('bush_mid',1.0,0.9,0.3,40),('plant_r1',1.1,1.1,0.35,38)]
own=np.zeros((H,W),np.int16)
for j,(nm,*_) in enumerate(PL):     # later plants (lower, in front) win the overlap
    m=SAM[nm]&~excl; own[m]=j+1
def sim_angle(x,Pp,amp,seed):
    n=T*4; dt=1.0/(FPS*4); w=2*math.pi/Pp; z=0.12; th=0.0; om=0.0; out=np.zeros(T)
    tt=2*math.pi*np.arange(T)/T; rs=np.random.default_rng(seed); k1,k2=int(rs.integers(5,9)),int(rs.integers(11,17))
    calm=0.22*amp*(np.sin(k1*tt+rs.uniform(0,6.3))*0.7+0.3*np.sin(k2*tt+rs.uniform(0,6.3)))
    for it in range(3):
        for f in range(n):
            Fx=F_at(x,f*dt); a=w*w*(amp*0.95*Fx-th)-2*z*w*om; om+=a*dt; th+=om*dt
            if it==2 and f%4==0: out[f//4]=th
    return (out+calm).astype(np.float32)
towers=cv2.imread('masks/far_towers.png',0)>127
ZS=dil(sky,60)&(yy<np.where(xx<1000,560,500))&~towers&~dil(thin,1)     # region where 'not sky' means foliage
REF=np.load('stage3/skyloc.npy')/255.0
mask_all=np.zeros((H,W),bool); plants=[]
for j,(nm,Pp,amp,fa,fk) in enumerate(PL):
    m=own==j+1
    ext=dil(m,30)&ZS&(skyA<0.5)&(own==0)&~excl
    m=m|ext
    if nm=='tree_left':     # only the leafy crown seen against the sky moves; the dark lower mass stays
        m=(m|dil(SAM[nm],16))&ZS&(own<=j+1); m[:,148:176]=False
    mo=cv2.morphologyEx(m.astype(np.uint8),cv2.MORPH_OPEN,np.ones((2,2),np.uint8))>0
    a_out=cv2.GaussianBlur(mo.astype(np.float32),(0,0),0.6)
    a_in=m*(1-skyA)                                         # in the sky zone the matte itself is the alpha (keeps 1 px tips)
    zf=cv2.GaussianBlur(ZS.astype(np.float32),(0,0),2)
    a0=(a_in*zf+a_out*(1-zf)*(1-skyA))*(1-pole)
    a0[a0<0.02]=0
    ys,xs=np.nonzero(a0>0.3); yb=int(np.percentile(ys,99.5)); yt=int(ys.min()); xc=float(np.median(xs[ys>yb-30])) if (ys>yb-30).any() else float(xs.mean())
    M=int(6+amp*0.0175*(yb-yt)*1.2)+4
    x0,x1=max(0,xs.min()-M),min(W,xs.max()+M+1); y0,y1=max(0,yt-M),min(H,yb+3)
    plants.append(dict(nm=nm,bb=(x0,y0,x1,y1),a0=a0[y0:y1,x0:x1].copy(),piv=(xc,float(yb)),h=float(yb-yt),Pp=Pp,amp=amp,fa=fa,fk=fk,j=j))
    mask_all|=dil(a0>0.02,M)
    print(nm,'bb',(x0,y0,x1,y1),'piv',(round(xc),yb),'h',yb-yt,'margin',M)
# ---------- underlay (LaMa on the plate), then into the base's linear space
lama=torch.jit.load('C:/Users/JAEHYUN/video-tools/lama/big-lama.pt',map_location='cpu').eval()
lm=mask_all&~dil(thin,1)
with torch.no_grad():
    o=lama(torch.from_numpy(Ps.copy()).permute(2,0,1)[None],torch.from_numpy(lm.astype(np.float32))[None,None])
U=np.clip(o[0].permute(1,2,0).numpy(),0,1)
zf=cv2.GaussianBlur(ZS.astype(np.float32),(0,0),3)[...,None]
U=U*(1-zf)+REF*zf
U=np.where(lm[...,None],U,Ps)
Ul=np.maximum(lin(U)-PR['Lsum'],0)
cv2.imwrite('stage3/_underlay.jpg',cv2.cvtColor((U*255).astype(np.uint8),cv2.COLOR_RGB2BGR))
B=C0.copy()
for p in plants:
    x0,y0,x1,y1=p['bb']; a=p['a0'][...,None]; c=C0[y0:y1,x0:x1]; u=Ul[y0:y1,x0:x1]
    bg=np.where(a>0,u,B[y0:y1,x0:x1])
    p['pm']=(c-(1-a)*bg).astype(np.float32)            # exact: bg*(1-a)+pm == C0 at rest
    p['pm']=np.where(a>0,p['pm'],0).astype(np.float32)
    B[y0:y1,x0:x1]=np.where(a>0,bg,B[y0:y1,x0:x1])
    rgba=np.dstack([p['pm'],p['a0']]).astype(np.float32); k=np.ones((3,3),np.uint8)
    p['rgba']=rgba; p['lo']=cv2.erode(rgba,k); p['hi']=cv2.dilate(rgba,k)
    # weight (bend grows toward the tips) and angular phase around the pivot
    gy,gx=np.mgrid[y0:y1,x0:x1].astype(np.float32); px,py=p['piv']
    if p['nm']=='palm_right':
        cx,cy=2552.0,540.0; r=np.hypot(gx-cx,gy-cy); w=np.clip((r-15)/230,0,1)**1.4
        w=0.85*w+0.15*np.clip((py-gy)/p['h'],0,1)**1.5; phi=np.arctan2(gx-cx,cy-gy)
        p['pivc']=(cx,cy)
    elif p['nm']=='tree_left':
        cx,cy=70.0,650.0; w=np.clip((515-gy)/105,0,1)**1.5; phi=np.arctan2(gx-cx,cy-gy); p['pivc']=(cx,cy)
    else:
        w=np.clip((py-gy)/p['h'],0,1)**1.5; phi=np.arctan2(gx-px,py-gy+0.25*p['h']); p['pivc']=(px,py)
    p['w']=w.astype(np.float32); p['phi']=phi.astype(np.float32)
    p['ang']=sim_angle((x0+x1)/2,p['Pp'],p['amp'],p['j']+11)
    p['fph']=float(np.random.default_rng(p['j']+70).uniform(0,6.3))
    p['F']=np.array([F_at((x0+x1)/2,(f+0.0)/FPS) for f in range(T)],np.float32)
    print(p['nm'],'angle range',p['ang'].min().round(2),p['ang'].max().round(2))
# ---------- tank highlights
tk=np.zeros((H,W),bool)
for nm in ('tank_r1','tank_r2'): tk|=SAM[nm]
tk|=(xx>=2335)&(xx<2445)&(yy>=610)&(yy<860)
tk&=~(own>0)&~dil(thin,1)&~dil(bul,4)
Yc=C0@np.float32([0.2126,0.7152,0.0722]); bl=cv2.GaussianBlur(C0,(0,0),5)
HL=np.clip(C0-bl,0,None)*((Yc>0.06)[...,None])*tk[...,None]
HL=cv2.GaussianBlur(HL,(0,0),0.5).astype(np.float32)
tb=(2100,580,2460,880)
TANK=dict(bb=tb,HL=HL[tb[1]:tb[3],tb[0]:tb[2]].copy())
print('tank HL sum',float(HL.sum()),'max',float(HL.max()))
# ---------- far red lights (on = plate, off = cleaned)
REDS=[(2066,521,(2060,514,13,16)),(2165,509,(2159,494,19,34)),(2250,511,(2247,506,8,12)),(2431,478,(2420,460,26,38)),(2406,497,(2403,495,10,7))]
red=[]
for i,(cx,cy,(bx,by,bw,bh)) in enumerate(REDS):
    x0,y0,x1,y1=bx-7,by-7,bx+bw+7,by+bh+7
    pc=P8[y0:y1,x0:x1].astype(np.float32); r=pc[...,0]-np.maximum(pc[...,1],pc[...,2])
    m=(r>3).astype(np.uint8); m=cv2.dilate(m,np.ones((5,5),np.uint8))
    E=14; X0,Y0,X1,Y1=x0-E,y0-E,x1+E,y1+E
    big=Ps[Y0:Y1,X0:X1]; mm=np.zeros(big.shape[:2],np.float32); mm[E:-E,E:-E]=m
    kn=(1-mm)*(1-((own[Y0:Y1,X0:X1]>0)|thin[Y0:Y1,X0:X1]))
    acc=np.zeros_like(big); have=np.zeros(big.shape[:2],np.float32)
    for sg in (3,6,12):
        a_=cv2.GaussianBlur(big*kn[...,None],(0,0),sg); b_=cv2.GaussianBlur(kn,(0,0),sg)
        wgt=np.clip(b_/0.25,0,1)*(1-have); acc+=a_/np.maximum(b_,1e-6)[...,None]*wgt[...,None]; have+=wgt
    fill=(acc/np.maximum(have,1e-6)[...,None])[E:-E,E:-E]
    offl=np.maximum(lin(fill)-PR['Lsum'][y0:y1,x0:x1],0)
    soft=cv2.GaussianBlur(m.astype(np.float32),(0,0),1.0)
    red.append(dict(bb=(x0,y0,x1,y1),off=offl.astype(np.float32),m=soft[...,None].astype(np.float32),cyc=(18,18,17,15,18)[i],ph=(0.0,0.31,0.62,0.17,0.83)[i]))
# ---------- extra windows (v01 used 8): 26 more, spread out, each off once per loop
v1=set()
cand=sorted(J['windows'],key=lambda w:-w['area_px']); pick=[]
for w in cand:
    if all(abs(w['x']-q['x'])+abs(w['y']-q['y'])>45 for q in pick): pick.append(w)
    if len(pick)==8: break
v1={w['id'] for w in pick}
rest=[w for w in J['windows'] if w['id'] not in v1 and w['area_px']>=14]
rest=sorted(rest,key=lambda w:w['x']); step=max(1,len(rest)//26); ex=rest[::step][:26]
rs=np.random.default_rng(5); WX=[]
for j,w in enumerate(ex):
    WX.append(dict(idn=int(w['id'][1:])+1,start=int(T*((0.03+0.0383*j*7)%1.0)),dur=int(FPS*rs.uniform(4,12)),fade=int(FPS*rs.uniform(0.4,0.8))))
print('extra windows',len(WX))
# ---------- B02 shy light from donor B07 (same rebuilt light method)
iD=7; iB=2; LG=PR['LGT'][iD]
dx=BL[iB]['x']-BL[iD]['x']; dy=BL[iB]['y']-BL[iD]['y']
B02=dict(l=LG['l'].copy(),x0=LG['x0']+dx,y0=LG['y0']+dy)
# ---------- cloud mask (sky + sky seen through moving foliage)
zone=dil(sky,60)&(yy<np.where(xx<1000,560,500))
CM=np.maximum(skyA,0)
for p in plants:
    x0,y0,x1,y1=p['bb']; CM[y0:y1,x0:x1]=np.maximum(CM[y0:y1,x0:x1],(p['a0']>0)*zone[y0:y1,x0:x1]*1.0)
CM=cv2.GaussianBlur(CM.astype(np.float32),(0,0),0.6)
# ---------- light-pool field (luma of the lit scene, very smooth) at 1/4 res
Lw=cv2.GaussianBlur(Yc*(~sky),(0,0),30); Lw4=cv2.resize(Lw,(W//4,H//4),interpolation=cv2.INTER_AREA)
pickle.dump(dict(B=B,plants=plants,TANK=TANK,red=red,WX=WX,B02=B02,CM=CM,Lw4=Lw4,pole=pole),open('stage3/prep2.pkl','wb'),protocol=4)
print('ok')
