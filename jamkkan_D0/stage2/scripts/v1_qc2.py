# QC images from the rendered lossless master: bulb crops at 100%, stills, loop seam
import numpy as np,cv2,json,subprocess,os
os.makedirs('stage2/qc',exist_ok=True)
J=json.load(open('elements.json',encoding='utf8')); BB={b['id']:b for b in J['bulbs']}
W,H=2640,960
def frames(idx):
    sel='+'.join('eq(n\\,%d)'%i for i in idx)
    p=subprocess.run(['ffmpeg','-loglevel','error','-f','concat','-safe','0','-i','stage2/parts.txt','-vf','select='+sel,'-fps_mode','passthrough','-f','rawvideo','-pix_fmt','bgr24','-'],capture_output=True)
    a=np.frombuffer(p.stdout,np.uint8).reshape(-1,H,W,3); assert len(a)==len(idx),len(a); return dict(zip(idx,a))
T=2185
ST=[0,540,1080,1620]
CR=[541,1302,1888,2160]
F=frames(sorted(set(ST+CR+[T-1,1,651])))
# 4 crops of 3 bulbs at 100% (2x nearest for viewing), fixed window around the rest position
rows=[]
for bid in ['B04','B28','B37']:
    b=BB[bid]; x,y=b['x'],b['y']; w,h=(110,130) if bid!='B37' else (70,80)
    tiles=[F[t][max(0,y-h+20):y+h+20,max(0,x-w):x+w] for t in CR]
    row=np.hstack([cv2.copyMakeBorder(cv2.resize(tl,None,fx=2,fy=2,interpolation=cv2.INTER_NEAREST),0,0,0,6,cv2.BORDER_CONSTANT,value=(255,255,255)) for tl in tiles])
    cv2.putText(row,'%s  frames %s (100%% px shown 2x)'%(bid,CR),(8,24),cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,255),2)
    rows.append(row)
mw=max(r.shape[1] for r in rows); rows=[cv2.copyMakeBorder(r,0,8,0,mw-r.shape[1],cv2.BORDER_CONSTANT,value=(255,255,255)) for r in rows]
cv2.imwrite('stage2/qc/04_bulb_crops_100pct.jpg',np.vstack(rows),[cv2.IMWRITE_JPEG_QUALITY,90])
for t in ST: cv2.imwrite('stage2/qc/05_still_%02ds_f%04d.jpg'%(t//60,t),F[t],[cv2.IMWRITE_JPEG_QUALITY,90])
# seam: last frame | first frame | |diff|x8
d=np.clip(np.abs(F[T-1].astype(int)-F[0].astype(int))*8,0,255).astype(np.uint8)
seam=np.vstack([cv2.resize(F[T-1],(1320,480),interpolation=cv2.INTER_AREA),cv2.resize(F[0],(1320,480),interpolation=cv2.INTER_AREA),cv2.resize(d,(1320,480),interpolation=cv2.INTER_AREA)])
cv2.imwrite('stage2/qc/01_loop_seam_last_first_diffx8.jpg',seam,[cv2.IMWRITE_JPEG_QUALITY,88])
print('seam last->first mean abs',float(np.abs(F[T-1].astype(int)-F[0].astype(int)).mean()),' frame0->1',float(np.abs(F[1].astype(int)-F[0].astype(int)).mean()))
for f in sorted(os.listdir('stage2/qc')): print(f,os.path.getsize('stage2/qc/'+f))
