import cv2,numpy as np,sys,json
S=sys.argv[1]
bh=np.load(S+'/bh.npy'); th=np.load(S+'/th.npy')
r=np.maximum(bh*1.0,th*0.35)
r=cv2.GaussianBlur(r,(0,0),0.8)
H,W=r.shape
thr=0.018
tracks=[]  # each: list of (x,y)
active=[]
for x in range(30,2610):
    col=r[50:560,x]
    pk=[i+50 for i in range(1,len(col)-1) if col[i]>thr and col[i]>=col[i-1] and col[i]>=col[i+1]]
    used=set()
    for t in active:
        lx,ly=t['pts'][-1]
        if len(t['pts'])>=6:
            ox,oy=t['pts'][-6]; s=(ly-oy)/max(lx-ox,1)
        else: s=0
        pred=ly+s*(x-lx)
        tol=2.5+0.15*(x-lx-1)
        best=None
        for q in pk:
            if q in used: continue
            d=abs(q-pred)
            if d<=tol and (best is None or d<abs(best-pred)): best=q
        if best is not None:
            t['pts'].append((x,best)); used.add(best); t['miss']=0
        else: t['miss']+=1
    for q in pk:
        if q not in used: active.append({'pts':[(x,q)],'miss':0})
    keep=[]
    for t in active:
        if t['miss']>25: tracks.append(t['pts'])
        else: keep.append(t)
    active=keep
tracks+= [t['pts'] for t in active]
tracks=[t for t in tracks if t[-1][0]-t[0][0]>120]
tracks.sort(key=lambda t:t[0][0])
print(len(tracks))
for i,t in enumerate(tracks):
    xs=[p[0] for p in t]
    print(i,t[0],t[len(t)//2],t[-1],len(t))
json.dump(tracks,open(S+'/tracks.json','w'))
v=cv2.imread('plate_2640x960.png'); v=(v*0.6).astype(np.uint8)
rng=np.random.RandomState(1)
for i,t in enumerate(tracks):
    c=tuple(int(a) for a in rng.randint(80,255,3))
    for (x,y) in t: v[y,x]=c
    cv2.putText(v,str(i),(t[0][0],t[0][1]-3),cv2.FONT_HERSHEY_SIMPLEX,0.4,c,1)
for i in range(4): cv2.imwrite(S+'/k%d.png'%i,v[40:600,i*660:(i+1)*660])
