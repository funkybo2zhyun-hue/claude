# gridf.py SEG frame [frame...] -> work/SEG/g_<frame>.jpg full-res with grid + current tracks
import cv2, json, os, sys, numpy as np
base=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
seg=sys.argv[1]; S=json.load(open(os.path.join(base,'tools','segments.json')))[seg]; W=os.path.join(base,'work',seg)
F=np.load(os.path.join(W,'frames.npy'),mmap_mode='r'); f0=S['f0']
R=np.load(os.path.join(W,'tracks.npy'),allow_pickle=True).item() if os.path.exists(os.path.join(W,'tracks.npy')) else {}
ims=[]
for a in sys.argv[2:]:
    i=int(a)-f0; g=np.array(F[i]); H,Wd=g.shape[:2]; st=50 if Wd<=1280 else 100
    for x in range(0,Wd,st): cv2.line(g,(x,0),(x,H),(0,200,200),1); cv2.putText(g,str(x),(x+2,14),0,0.45,(0,255,255),1)
    for y in range(0,H,st): cv2.line(g,(0,y),(Wd,y),(0,200,200),1); cv2.putText(g,str(y),(2,y-2),0,0.45,(0,255,255),1)
    for n,r in R.items():
        if not np.isnan(r['x'][i]): p=(int(r['x'][i]),int(r['y'][i])); cv2.circle(g,p,8,(0,0,255),2); cv2.putText(g,n,(p[0]+9,p[1]),0,0.6,(0,0,255),2)
    cv2.putText(g,f"f{a}",(20,60),0,1.5,(0,0,255),3)
    ok,b=cv2.imencode('.jpg',g,[cv2.IMWRITE_JPEG_QUALITY,85]); b.tofile(os.path.join(W,f'g_{a}.jpg'))
