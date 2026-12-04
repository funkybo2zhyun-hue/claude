import cv2, json, os, numpy as np, sys
def imw(path,img,params=[]):
    ok,b=cv2.imencode(os.path.splitext(path)[1],img,params); b.tofile(path)
base=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S=json.load(open(os.path.join(base,'tools','segments.json')))
only=sys.argv[1:] 
for name,s in S.items():
    if only and name not in only: continue
    cap=cv2.VideoCapture(os.path.join(base,'src',s['vid']+'.mp4')); fps=cap.get(cv2.CAP_PROP_FPS)
    od=os.path.join(base,'out',name,'frames'); os.makedirs(od,exist_ok=True)
    kd=os.path.join(base,'work',name); os.makedirs(kd,exist_ok=True)
    cap.set(cv2.CAP_PROP_POS_FRAMES,s['f0']); frames=[]
    for i in range(s['f0'],s['f1']+1):
        ok,f=cap.read(); assert ok
        frames.append(f)
        h=int(round(640*f.shape[0]/f.shape[1]))
        imw(os.path.join(od,f'f{i:06d}.jpg'),cv2.resize(f,(640,h),interpolation=cv2.INTER_AREA),[cv2.IMWRITE_JPEG_QUALITY,80])
    np.save(os.path.join(kd,'frames.npy'),np.stack(frames))
    # duplicate-frame check
    d=[np.abs(frames[k].astype(np.int16)-frames[k-1]).mean() for k in range(1,len(frames))]
    dup=sum(1 for x in d if x<0.6)
    # keyframes with grid for point picking
    for tag,f in (('first',frames[0]),('mid',frames[len(frames)//2]),('last',frames[-1])):
        g=f.copy(); H,W=g.shape[:2]; st=50 if W<=1280 else 100
        for x in range(0,W,st): cv2.line(g,(x,0),(x,H),(0,255,255) if x%(st*2)==0 else (0,160,160),1); cv2.putText(g,str(x),(x+2,14),0,0.45,(0,255,255),1)
        for y in range(0,H,st): cv2.line(g,(0,y),(W,y),(0,255,255) if y%(st*2)==0 else (0,160,160),1); cv2.putText(g,str(y),(2,y-2),0,0.45,(0,255,255),1)
        imw(os.path.join(kd,f'grid_{tag}.jpg'),g,[cv2.IMWRITE_JPEG_QUALITY,85])
    print(name,'fps',round(fps,3),'frames',len(frames),'dup<0.6:',dup,'size',frames[0].shape[1],'x',frames[0].shape[0])
