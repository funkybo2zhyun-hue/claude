# LED content motion on locked-camera wide shots: Farneback flow inside an LED box (1920 coords),
# affine fit per frame -> translation (px/frame, 1920 units) and zoom rate (%/s); p90 magnitude for local motion.
import cv2, sys, numpy as np, csv
src,out=sys.argv[1],sys.argv[2]
jobs=[]  # name,a,b,x0,y0,x1,y1
for j in sys.argv[3:]:
    n,a,b,x0,y0,x1,y1=j.split(':'); jobs.append((n,int(a),int(b),int(x0),int(y0),int(x1),int(y1)))
fps=30000/1001; S=0.5
cap=cv2.VideoCapture(src); i=0; prev={}; res={j[0]:[] for j in jobs}; last=max(j[2] for j in jobs)
while i<=last:
    ok,f=cap.read()
    if not ok: break
    for n,a,b,x0,y0,x1,y1 in jobs:
        if a<=i<=b:
            c=cv2.cvtColor(cv2.resize(f[y0:y1,x0:x1],None,fx=S,fy=S,interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)
            if n in prev and i>a:
                fl=cv2.calcOpticalFlowFarneback(prev[n],c,None,0.5,4,21,3,5,1.1,0)
                h,w=c.shape; ys,xs=np.mgrid[0:h:4,0:w:4]; fx=fl[::4,::4,0].ravel(); fy=fl[::4,::4,1].ravel()
                X=np.c_[np.ones(xs.size),(xs.ravel()-w/2),(ys.ravel()-h/2)]
                cx,_,_,_=np.linalg.lstsq(X,fx,rcond=None); cy,_,_,_=np.linalg.lstsq(X,fy,rcond=None)
                mag=np.hypot(fx-X@cx,fy-X@cy)
                res[n].append((i,cx[0]/S,cy[0]/S,(cx[1]+cy[2])/2*fps*100,np.percentile(mag,90)/S,float(c.mean())))
            prev[n]=c
    i+=1
with open(out,'w',newline='') as fh:
    w=csv.writer(fh); w.writerow(['job','frames','tx_med','ty_med','tx_p10','tx_p90','zoom_pct_per_s_med','resid_p90_med','luma'])
    for n,*_ in jobs:
        r=np.array(res[n]); 
        row=[n,len(r),np.median(r[:,1]),np.median(r[:,2]),np.percentile(r[:,1],10),np.percentile(r[:,1],90),np.median(r[:,3]),np.median(r[:,4]),r[:,5].mean()]
        w.writerow([round(x,3) if isinstance(x,float) else x for x in row]); print(*[round(x,3) if isinstance(x,float) else x for x in row])
