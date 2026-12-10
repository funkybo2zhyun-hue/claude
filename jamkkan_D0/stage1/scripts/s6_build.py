import sys,os,numpy as np,cv2,json
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from bulbs_list import B
p8=cv2.imread('plate_2640x960.png'); p=p8.astype(np.float32)/255
Y=0.2126*p[:,:,2]+0.7152*p[:,:,1]+0.0722*p[:,:,0]
H,W=Y.shape
bh=np.load('masks/bh.npy'); th=np.load('masks/th.npy'); T=json.load(open('masks/_tracks.json'))
ridge=np.maximum(bh,th*0.35)
def raster(pts,img,val=1,th_=1):
    for a,b in zip(pts[:-1],pts[1:]):
        if abs(a[0]-b[0])<=30: cv2.line(img,tuple(map(int,a)),tuple(map(int,b)),val,th_)
# ---------- strings
STR={
 'S1':dict(tracks=[17,39,61],manual=[],desc='top black cable, left pole to right pole, big pendant bulbs'),
 'S2':dict(tracks=[18,19,20,21,22,24,25,31,32,35,36,37,38,48,58],
          manual=[[(250,235),(326,265),(424,303),(511,329),(598,359),(650,375),(720,397)],
                  [(316,266),(400,317),(459,334),(509,362),(598,385),(632,392),(720,395)],
                  [(1293,488),(1356,485),(1429,486)],[(2377,224),(2407,205),(2435,190)]],
          desc='front swag, two twisted conductors, left pole to right pole'),
 'S3':dict(tracks=[29,30,34,40,41,44],manual=[[(880,438),(942,453)]],
          desc='far lower string, hangs below S2 from x~555 to x~1910, small far bulbs'),
}
smask={}; scl={}
for k,v in STR.items():
    cl=np.zeros((H,W),np.uint8)
    for t in v['tracks']: raster([tuple(q) for q in T[t]],cl)
    for poly in v['manual']: raster(poly,cl)
    if k=='S1':  # S1 is a function of x: fill gaps
        ys,xs=np.nonzero(cl); d={}
        for x,y in zip(xs,ys): d.setdefault(x,[]).append(y)
        X=np.array(sorted(d)); Yv=np.array([np.median(d[x]) for x in X])
        xx=np.arange(X.min(),X.max()+1); yy=np.interp(xx,X,Yv)
        yy=np.convolve(np.pad(yy,4,mode='edge'),np.ones(9)/9,'valid')
        cl=np.zeros((H,W),np.uint8); raster(list(zip(xx,yy.round())),cl)
    scl[k]=cl.astype(bool)
    corr=cv2.dilate(cl,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(11,11)))>0
    rid=(ridge>0.010)&corr
    m=rid|(cv2.dilate(cl,np.ones((3,3),np.uint8))>0)
    if k=='S1': m=((ridge>0.03)&(cv2.dilate(cl,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9)))>0))|(cv2.dilate(cl,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))>0)
    n,l,st,_=cv2.connectedComponentsWithStats(m.astype(np.uint8),8)
    keep=np.zeros(n,bool); keep[1:]=st[1:,4]>=25; m=keep[l]
    m=cv2.dilate(m.astype(np.uint8),np.ones((3,3),np.uint8))>0
    smask[k]=m
# strings only exist in sky-ish area (exclude poles: left x<80 vertical? keep) - keep as is
# ---------- bulbs
BM=np.load('masks/_bulbmasks_v1.npy').astype(bool)
fx=np.load('masks/_sam_fix.npz')
for k in ['18','19','42']: BM[int(k)]=fx[k]
# overlap: smaller bulbs win
areas=BM.reshape(len(B),-1).sum(1); order=np.argsort(areas)
taken=np.zeros((H,W),bool)
for i in order:
    BM[i]&=~taken; taken|=BM[i]
allS=smask['S1']|smask['S2']|smask['S3']
coreS=np.zeros((H,W),bool)
for k in scl: coreS|=cv2.dilate(scl[k].astype(np.uint8),np.ones((3,3),np.uint8))>0
# drops: trace upward from bulb top to a string
info=[]
for i,(cx,cy,sz,st) in enumerate(B):
    ys,xs=np.nonzero(BM[i])
    top=ys.min(); tx=int(np.median(xs[ys<=top+2]))
    path=[]; x=tx; y=top-1; hit=None
    for step in range(140):
        if y<2: break
        hitk=[k for k in smask if smask[k][y,x]]
        if hitk and step>=1:
            hit=(hitk[0],x,y); break
        cand=[(ridge[y,xx],xx) for xx in (x-1,x,x+1)]
        r,xn=max(cand)
        if r<0.006 and step>3: break
        path.append((xn,y)); x=xn; y-=1
    drop=np.zeros((H,W),np.uint8)
    if hit:
        for q in path: drop[q[1],q[0]]=1
        drop=cv2.dilate(drop,np.ones((3,3),np.uint8))>0
        BM[i]|=drop&~coreS
        strand,ax,ay=hit
    else:
        # nearest string above
        best=None
        for k in smask:
            col=np.nonzero(smask[k][:top,max(0,cx-6):cx+7].any(1))[0]
            if len(col):
                yk=col.max()
                if best is None or yk>best[2]: best=(k,cx,int(yk))
        strand,ax,ay=best if best else (None,cx,top)
    ys,xs=np.nonzero(BM[i])
    # radius = equivalent radius of glass (lower 60% of mask)
    gl=BM[i][int(ys.min()+0.4*(ys.max()-ys.min())):ys.max()+1]
    r=float(np.sqrt(gl.sum()/np.pi)) if gl.sum() else 2.0
    pk=float(Y[BM[i]].max()); mean=float(Y[BM[i]].mean())
    info.append(dict(id='B%02d'%i,x=cx,y=cy,radius_px=round(r,1),size_class={'L':'near','M':'mid','T':'far'}[sz],
        state=st,string=strand,attach=[int(ax),int(ay)],drop_len_px=int(top-ay) if hit else None,
        bbox=[int(xs.min()),int(ys.min()),int(xs.max()),int(ys.max())],area_px=int(BM[i].sum()),
        peak_luma=round(pk,3),mean_luma=round(mean,3)))
# strings minus bulbs (bulb glass in front of wire) except wire core crossing in front? keep wire over bulb only where SAM excluded it
for k in smask: smask[k]&=~np.any(BM,0)|coreS
# ---------- halos (light, not objects)
allB=np.any(BM,0)
halo=np.zeros((H,W),np.float32); hinfo={}
for i,(cx,cy,sz,st) in enumerate(B):
    if st in('dark','empty_socket'): continue
    R=int(min(160,max(30,info[i]['radius_px']*12)))
    y0,y1,x0,x1=max(0,cy-R),min(H,cy+R+1),max(0,cx-R),min(W,cx+R+1)
    yy,xx=np.mgrid[y0:y1,x0:x1]; d=np.hypot(yy-cy,xx-cx)
    loc=Y[y0:y1,x0:x1]; ok=~(allB|allS)[y0:y1,x0:x1]
    ring=lambda a,b: np.median(loc[(d>=a)&(d<b)&ok]) if ((d>=a)&(d<b)&ok).sum()>10 else np.nan
    far=ring(0.8*R,R)
    rr=info[i]['radius_px']*1.2
    hr=rr
    for a in np.arange(rr,0.8*R,2):
        v=ring(a,a+2)
        if np.isnan(v) or v-far<0.006: hr=a; break
        hr=a
    hinfo[i]=round(float(hr),1)
    g=np.clip(1-(d/(hr+6)),0,1)**0.7
    halo[y0:y1,x0:x1]=np.maximum(halo[y0:y1,x0:x1],g)
    info[i]['halo_radius_px']=hinfo[i]
# ---------- sky, towers, windows, fg
sky=np.load('masks/_sam_sky_raw.npy')[1]
tw=np.load('masks/_sam_towers_raw.npy').any(0)
tw&=~allB&~allS
# windows: small bright blobs in towers
loc=Y-cv2.GaussianBlur(Y,(0,0),6)
win=(loc>0.035)&tw
n,l,st,c=cv2.connectedComponentsWithStats(win.astype(np.uint8),8)
wins=[]
wm=np.zeros((H,W),np.uint16)
for j in range(1,n):
    if 2<=st[j,4]<=80:
        wins.append(dict(id='W%03d'%len(wins),x=round(float(c[j,0]),1),y=round(float(c[j,1]),1),area_px=int(st[j,4]),
                         bbox=[int(st[j,0]),int(st[j,1]),int(st[j,2]),int(st[j,3])]))
        wm[l==j]=len(wins)
fg=~sky&~tw&~allB&~allS
skyfill=sky.copy()
# save
os.makedirs('masks/bulbs',exist_ok=True); os.makedirs('masks/strings',exist_ok=True)
for i in range(len(B)): cv2.imwrite('masks/bulbs/B%02d.png'%i,(BM[i]*255).astype(np.uint8))
for k in smask: cv2.imwrite('masks/strings/%s.png'%k,(smask[k]*255).astype(np.uint8))
lab=np.zeros((H,W),np.uint8)
for i in range(len(B)): lab[BM[i]]=i+1
cv2.imwrite('masks/bulbs_id_u8.png',lab)
cv2.imwrite('masks/bulbs_all.png',(allB*255).astype(np.uint8))
cv2.imwrite('masks/strings_all.png',(np.any([smask[k] for k in smask],0)*255).astype(np.uint8))
cv2.imwrite('masks/halos_soft.png',(halo*255).astype(np.uint8))
cv2.imwrite('masks/sky.png',(sky*255).astype(np.uint8))
cv2.imwrite('masks/far_towers.png',(tw*255).astype(np.uint8))
cv2.imwrite('masks/tower_windows_id_u16.png',wm)
cv2.imwrite('masks/static_fg.png',(fg*255).astype(np.uint8))
J=dict(source='src/jamkkan_D0_up_9e4b42b6.png (3616x1312)',plate='plate_2640x960.png (Lanczos)',
  bulbs=info,strings=[dict(id=k,desc=v['desc'],mask='masks/strings/%s.png'%k,
     bulbs=[b['id'] for b in info if b['string']==k]) for k,v in STR.items()],
  windows=wins)
json.dump(J,open('elements.json','w'),ensure_ascii=False,indent=1)
print('bulbs',len(info),'strings',{k:int(smask[k].sum()) for k in smask},'windows',len(wins))
for b in info: print(b['id'],b['x'],b['y'],b['state'],b['string'],b['attach'],b['drop_len_px'],b['radius_px'],b.get('halo_radius_px'),b['peak_luma'])
