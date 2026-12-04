# strip.py video t0 t1 step out  -> grid of frames every `step` s with frame index, plus hard-cut list
import cv2, numpy as np, sys
src,t0,t1,step,out=sys.argv[1],float(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4]),sys.argv[5]
cap=cv2.VideoCapture(src); fps=cap.get(cv2.CAP_PROP_FPS)
f0,f1=int(t0*fps),int(t1*fps); cap.set(cv2.CAP_PROP_POS_FRAMES,f0)
prev=None; thumbs=[]; cuts=[]; st=max(1,int(round(step*fps)))
for i in range(f0,f1):
    ok,f=cap.read()
    if not ok: break
    s=cv2.resize(cv2.cvtColor(f,cv2.COLOR_BGR2GRAY),(64,36)).astype(np.float32)
    if prev is not None:
        d=np.abs(s-prev).mean()
        if d>25: cuts.append((i,round(d,1)))
    prev=s
    if (i-f0)%st==0:
        t=cv2.resize(f,(320,int(320*f.shape[0]/f.shape[1])))
        cv2.putText(t,f"f{i} {i/fps:.2f}s",(4,18),cv2.FONT_HERSHEY_SIMPLEX,0.55,(0,255,255),2); thumbs.append(t)
cols=8; h,w=thumbs[0].shape[:2]; rows=(len(thumbs)+cols-1)//cols
sh=np.zeros((rows*h,cols*w,3),np.uint8)
for k,t in enumerate(thumbs): sh[(k//cols)*h:(k//cols+1)*h,(k%cols)*w:(k%cols+1)*w]=t
cv2.imwrite(out,sh,[cv2.IMWRITE_JPEG_QUALITY,80]); print(out,"fps",fps,"cuts",cuts)
