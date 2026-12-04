# track.py SEG  : keyframe-anchored pyramidal LK tracking with forward-backward check
# points file work/SEG/points.json: {"name": {"role":"..","anchors":[[frame,x,y],...]}, ...}
import cv2, json, os, sys, numpy as np
base=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def imw(p,img,q=80):
    ok,b=cv2.imencode('.jpg',img,[cv2.IMWRITE_JPEG_QUALITY,q]); b.tofile(p)
seg=sys.argv[1]; S=json.load(open(os.path.join(base,'tools','segments.json')))[seg]
W=os.path.join(base,'work',seg)
F=np.load(os.path.join(W,'frames.npy')); N=len(F); f0=S['f0']
G=[cv2.cvtColor(f,cv2.COLOR_BGR2GRAY) for f in F]
P=json.load(open(os.path.join(W,'points.json'),encoding='utf8')); P.pop('_cfg',None)
scale=F[0].shape[1]/1280.0
lk=dict(winSize=(int(31*scale)|1,int(31*scale)|1),maxLevel=4,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,40,0.01))
FB_TOL=2.5*scale
def prop(k0,xy,step):
    out={k0:np.array(xy,np.float32)}; k=k0; p=np.array([[xy]],np.float32)
    while 0<=k+step<N:
        n=k+step
        q,st,_=cv2.calcOpticalFlowPyrLK(G[k],G[n],p,None,**lk)
        r,st2,_=cv2.calcOpticalFlowPyrLK(G[n],G[k],q,None,**lk)
        qx,qy=q[0,0]; Hh,Ww=G[0].shape
        if not(st[0,0] and st2[0,0]) or np.linalg.norm(r-p)>FB_TOL or not(4<qx<Ww-4 and 4<qy<Hh-4): break
        out[n]=q[0,0].copy(); p=q; k=n
    return out
res={}
for name,d in P.items():
    anchors=sorted([(a[0]-f0,a[1],a[2]) for a in d['anchors']])
    tracks=[]
    for (k,x,y) in anchors:
        fw=prop(k,(x,y),1); bw=prop(k,(x,y),-1); fw.update(bw); tracks.append((k,fw))
    xs=np.full(N,np.nan); ys=np.full(N,np.nan); src=['lost']*N
    for i in range(N):
        prev=[t for t in tracks if t[0]<=i]; nxt=[t for t in tracks if t[0]>=i]
        a=prev[-1] if prev else None; b=nxt[0] if nxt else None
        ca=a is not None and i in a[1]; cb=b is not None and i in b[1]
        if ca and cb and a[0]!=b[0]:
            w=(i-a[0])/(b[0]-a[0]); v=(1-w)*a[1][i]+w*b[1][i]; s='track_blend'
        elif ca: v=a[1][i]; s='track' if i!=a[0] else 'anchor'
        elif cb: v=b[1][i]; s='track' if i!=b[0] else 'anchor'
        else:
            # try any track that reached this frame
            c=[t for t in tracks if i in t[1]]
            if c: v=min(c,key=lambda t:abs(t[0]-i))[1][i]; s='track'
            else: continue
        xs[i],ys[i],src[i]=v[0],v[1],s
    # fill short gaps by linear interpolation (marked interp)
    ok=~np.isnan(xs)
    if ok.sum()>=2:
        idx=np.arange(N); first,last=idx[ok][0],idx[ok][-1]
        for i in range(first,last+1):
            if not ok[i]:
                xs[i]=np.interp(i,idx[ok],xs[ok]); ys[i]=np.interp(i,idx[ok],ys[ok]); src[i]='interp'
    res[name]=dict(x=xs,y=ys,src=src,role=d.get('role',''))
np.save(os.path.join(W,'tracks.npy'),res,allow_pickle=True)
# overlay sheet (every frame) for verification
cols=[(0,0,255),(0,200,0),(255,0,0),(0,200,255),(255,0,255),(255,255,0),(0,128,255),(128,0,255)]
thumbs=[]
for i in range(N):
    im=F[i].copy()
    for j,(n,r) in enumerate(res.items()):
        if np.isnan(r['x'][i]): continue
        c=cols[j%len(cols)]; p=(int(r['x'][i]),int(r['y'][i]))
        cv2.circle(im,p,int(9*scale),c,int(3*scale)); 
        if r['src'][i] in('interp',): cv2.circle(im,p,int(3*scale),(255,255,255),-1)
        cv2.putText(im,n,(p[0]+int(10*scale),p[1]),0,0.6*scale,c,max(1,int(2*scale)))
    cv2.putText(im,f"f{f0+i}",(10,int(40*scale)),0,1.2*scale,(0,255,255),int(3*scale))
    thumbs.append(cv2.resize(im,(400,int(400*im.shape[0]/im.shape[1]))))
c=8; h,w=thumbs[0].shape[:2]; rows=(N+c-1)//c
sh=np.zeros((rows*h,c*w,3),np.uint8)
for k,t in enumerate(thumbs): sh[(k//c)*h:(k//c+1)*h,(k%c)*w:(k%c+1)*w]=t
imw(os.path.join(W,'overlay_sheet.jpg'),sh,75)
# check sheet: 16 evenly spaced frames, 4 cols, 640 wide, drawn at full res
sel=np.linspace(0,N-1,16).astype(int); ck=[]
for i in sel:
    im=F[i].copy()
    for j,(n,r) in enumerate(res.items()):
        c=cols[j%len(cols)]
        pts=[(int(r['x'][k]),int(r['y'][k])) for k in range(max(0,i-15),i+1) if not np.isnan(r['x'][k])]
        for a,b in zip(pts,pts[1:]): cv2.line(im,a,b,c,max(1,int(2*scale)))
        if np.isnan(r['x'][i]): continue
        p=(int(r['x'][i]),int(r['y'][i])); cv2.circle(im,p,int(7*scale),c,max(1,int(2*scale)))
        cv2.putText(im,n+('*' if r['src'][i]=='interp' else ''),(p[0]+int(9*scale),p[1]-int(4*scale)),0,0.55*scale,c,max(1,int(2*scale)))
    cv2.putText(im,f"f{f0+i}",(10,int(40*scale)),0,1.2*scale,(0,255,255),int(3*scale))
    ck.append(cv2.resize(im,(640,int(640*im.shape[0]/im.shape[1]))))
h,w=ck[0].shape[:2]; sh=np.zeros((4*h,4*w,3),np.uint8)
for k,t in enumerate(ck): sh[(k//4)*h:(k//4+1)*h,(k%4)*w:(k%4+1)*w]=t
imw(os.path.join(W,'check.jpg'),sh,85)
for n,r in res.items():
    from collections import Counter
    print(n,dict(Counter(r['src'])))
