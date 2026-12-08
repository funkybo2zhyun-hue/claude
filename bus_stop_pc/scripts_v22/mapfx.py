import sys,importlib,cv2,numpy as np
mod=importlib.import_module(sys.argv[1]); P=getattr(mod,'PF',mod.P); H,W=P.shape[:2]
rng=np.random.default_rng(3)
ov=(P*255).astype(np.float32)*0.28
BB=None
def paint(m,c,a=0.85):
    global ov; y0,y1,x0,x1=BB; m=np.clip(m,0,1)[...,None]; S=ov[y0:y1,x0:x1]; ov[y0:y1,x0:x1]=S*(1-a*m)+np.array(c,np.float32)*a*m
cnt={'bulbs':0,'lights':0}
BL=list(getattr(mod,'BS',{}).values())+([mod.SKY] if hasattr(mod,'SKY') else [])
LL=list(getattr(mod,'LS',{}).values())+[getattr(mod,k) for k in ('LT','LC') if hasattr(mod,k)]
for B in BL:
    idx=B['idx']; n=int(idx.max()); cnt['bulbs']+=n
    lut=rng.integers(60,255,(n+1,3)); lut[:,2]=255; lut[0]=0
    m=idx>0; ov[m]=lut[idx[m]]*0.4+np.array([0,60,255])*0.6
for L in LL:
    for x0,y0,x1,y1,mk,*_ in L['E']:
        cnt['lights']+=1; c=rng.integers(80,255,3).astype(np.float32); c[2]=min(c[2],120)
        sub=ov[y0:y1,x0:x1]; a=mk[...,0:1]*0.9; ov[y0:y1,x0:x1]=sub*(1-a)+c*a
if hasattr(mod,'BAND'):
    cc=rng.integers(60,255,(mod.NBAND,3)).astype(np.float32); cc[:,0]=np.minimum(cc[:,0],150)
    w=np.clip(mod.ms*3,0,1)[...,None]; ov=ov*(1-w)+cc[mod.BAND]*w; cnt['streaks']=int(mod.NBAND)
if hasattr(mod,'COLD'):
    cc=rng.integers(60,255,(int(mod.COLD.max())+1,3)).astype(np.float32); cc[0]=0
    mm=mod.COLD>0; ov[mm]=cc[mod.COLD[mm]]; cnt['water_columns']=int(mod.COLD.max())
cols={'shimmer':(255,255,0),'lamp':(80,255,255),'box':(255,120,255),'pool':(255,200,80),'window':(80,255,80),'sweep':(255,255,255)}
for d in getattr(mod,'FX3',[]):
    k=d['kind']; cnt[k]=cnt.get(k,0)+1; BB=d['bb']
    if k=='lamp': paint(d['core'][...,0],cols[k]); paint(np.clip(d['bloom'].max(2)*0.6,0,1),cols[k],0.5); paint(np.clip(d['cone'].max(2)*1.5,0,1),cols[k],0.35)
    elif k=='sweep': 
        m=d['m'][...,0]; e=cv2.morphologyEx((m>0.5).astype(np.uint8),cv2.MORPH_GRADIENT,np.ones((5,5),np.uint8)); paint(e.astype(np.float32),cols[k],1)
    elif k=='window': c=rng.integers(40,255,3).astype(float); c[1]=255; paint(d['m'][...,0]*0.8,tuple(c),0.7)
    else: paint(d['m'][...,0]*0.6,cols[k],0.6)
for k in getattr(mod,'STATIC_SHOW',[]): pass
cv2.imwrite(f'el/map_{sys.argv[1]}.png',np.clip(ov,0,255).astype(np.uint8)); print(cnt)
