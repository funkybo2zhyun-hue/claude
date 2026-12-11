# v02 QC images from the lossless master
import numpy as np,cv2,json,subprocess,os
os.makedirs('stage3/qc',exist_ok=True)
J=json.load(open('elements.json',encoding='utf8')); BL=J['bulbs']; BB={b['id']:b for b in BL}
W,H=2640,960; T=2185
ANG=np.load('stage3/dyn_bulbs.npy')
def frames(idx):
    sel='+'.join('eq(n\\,%d)'%i for i in idx)
    p=subprocess.run(['ffmpeg','-loglevel','error','-f','concat','-safe','0','-i','stage3/parts.txt','-vf','select='+sel,'-fps_mode','passthrough','-f','rawvideo','-pix_fmt','bgr24','-'],capture_output=True)
    a=np.frombuffer(p.stdout,np.uint8).reshape(-1,H,W,3); assert len(a)==len(idx),len(a); return dict(zip(idx,a))
ST=[0,540,1080,1620]
bpk={bid:int(np.argmax(np.abs(ANG[[b['id'] for b in BL].index(bid)]))) for bid in ['B04','B28','B37']}
B02F=[1120,1237,1400]; PALM=1675; TREE=1478; TANK=1620
STRIP=[1366+15*k for k in range(12)]
need=sorted(set(ST+list(bpk.values())+B02F+[PALM,TREE,TANK,T-1,1]+STRIP))
F=frames(need)
def tile(f,x0,y0,x1,y1,s=2): return cv2.resize(f[y0:y1,x0:x1],None,fx=s,fy=s,interpolation=cv2.INTER_NEAREST)
def lab(im,t): im=im.copy(); cv2.putText(im,t,(6,20),cv2.FONT_HERSHEY_SIMPLEX,0.55,(255,255,255),2); return im
def pad(r,w): return cv2.copyMakeBorder(r,0,8,0,w-r.shape[1],cv2.BORDER_CONSTANT,value=(255,255,255))
rows=[]
for bid,t in bpk.items():
    b=BB[bid]; x,y=b['x'],b['y']; w,h=(110,130) if bid!='B37' else (70,80)
    rows.append(np.hstack([lab(tile(F[0],x-w,max(0,y-h+20),x+w,y+h+20),'%s rest f0'%bid),lab(tile(F[t],x-w,max(0,y-h+20),x+w,y+h+20),'%s gust peak f%d (%.1f deg)'%(bid,t,abs(ANG[[q['id'] for q in BL].index(bid),t])))]))
rows.append(np.hstack([lab(tile(F[0],600,180,740,320,3),'B02 f0')]+[lab(tile(F[t],600,180,740,320,3),'B02 try f%d'%t) for t in B02F]))
rows.append(np.hstack([lab(tile(F[0],2400,340,2640,560),'palm f0'),lab(tile(F[PALM],2400,340,2640,560),'palm peak f%d'%PALM)]))
rows.append(np.hstack([lab(tile(F[0],0,390,230,640),'tree f0'),lab(tile(F[TREE],0,390,230,640),'tree peak f%d'%TREE)]))
rows.append(np.hstack([lab(tile(F[0],2100,600,2460,860,1),'tanks f0'),lab(tile(F[TANK],2100,600,2460,860,1),'tanks f%d'%TANK)]))
mw=max(r.shape[1] for r in rows); cv2.imwrite('stage3/qc/04_crops_100pct.jpg',np.vstack([pad(r,mw) for r in rows]),[cv2.IMWRITE_JPEG_QUALITY,90])
for t in ST: cv2.imwrite('stage3/qc/05_still_%02ds_f%04d.jpg'%(t//60,t),F[t],[cv2.IMWRITE_JPEG_QUALITY,90])
st=[cv2.resize(F[t],(660,240),interpolation=cv2.INTER_AREA) for t in STRIP]
st=[lab(s,'f%d'%t) for s,t in zip(st,STRIP)]
cv2.imwrite('stage3/qc/06_gust_strip_25pct.jpg',np.vstack([np.hstack(st[i:i+3]) for i in range(0,12,3)]),[cv2.IMWRITE_JPEG_QUALITY,88])
d=np.clip(np.abs(F[T-1].astype(int)-F[0].astype(int))*8,0,255).astype(np.uint8)
cv2.imwrite('stage3/qc/01_loop_seam_last_first_diffx8.jpg',np.vstack([cv2.resize(F[T-1],(1320,480),interpolation=cv2.INTER_AREA),cv2.resize(F[0],(1320,480),interpolation=cv2.INTER_AREA),cv2.resize(d,(1320,480),interpolation=cv2.INTER_AREA)]),[cv2.IMWRITE_JPEG_QUALITY,88])
print('bulb peaks',bpk,'seam last->first',float(np.abs(F[T-1].astype(int)-F[0].astype(int)).mean()),'f0->1',float(np.abs(F[1].astype(int)-F[0].astype(int)).mean()))
