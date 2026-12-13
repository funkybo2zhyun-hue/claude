# sign face + lettering masks, one pair per sign (for a later no-lettering version with the same motion)
import sys,json,os; sys.path.insert(0,'scripts'); from scene import *; n_=sys.argv[1]; EN=json.load(open('keep/names.json',encoding='utf8')); os.makedirs(f'keep/masks_{n_}',exist_ok=True)
f=rd('tmp/plate.png').astype(np.float32); lu=f@np.array([.114,.587,.299],np.float32); v=f*.45; J={}
for s in json.load(open('keep/signs.json',encoding='utf8'))['signs']:
    if s['main'] not in EN: continue
    n,ln,pol=EN[s['main']]; q=np.array(s['q'],np.float32); face=pm(q); a0,b0=np.maximum(np.floor(q.min(0)).astype(int),0); a1,b1=np.ceil(q.max(0)).astype(int); dx=min(a1-a0,b1-b0); kk=max(5,min(int(dx*.30)|1,61)); K=cv2.getStructuringElement(2,(kk,kk)); g=lu[b0:b1,a0:a1].astype(np.uint8); g2=cv2.copyMakeBorder(g,kk,kk,kk,kk,cv2.BORDER_REPLICATE); z=0
    for p in pol: d=((cv2.morphologyEx(g2,cv2.MORPH_CLOSE,K).astype(int)-g2) if p=='d' else (g2.astype(int)-cv2.morphologyEx(g2,cv2.MORPH_OPEN,K)))[kk:-kk,kk:-kk]; lo=14 if lu[b0:b1,a0:a1].mean()<90 else 18; z=np.maximum(z,np.clip((d-lo)/(16. if lo==14 else 30.),0,1))
    m=np.zeros((H,W),np.float32); m[b0:b1,a0:a1]=z; e=cv2.erode((face>.5).astype(np.uint8),np.ones((2*int(dx*.05)+1,)*2,np.uint8)); m=np.clip(cv2.GaussianBlur(cv2.dilate(m*e,np.ones((3,3),np.uint8)),(0,0),.7),0,1)*(face>.5)
    for w,i in (('face',face),('letters',m)): cv2.imencode('.png',(i*255).astype(np.uint8))[1].tofile(f'keep/masks_{n_}/{n}_{w}.png')
    v=v+face[...,None]*np.array([60,30,0]); v=v*(1-m[...,None])+m[...,None]*np.array([80,255,255]); J[n]=dict(text=s['main'],quad=s['q'],light=ln)
json.dump(J,open(f'keep/masks_{n_}/signs.json','w',encoding='utf8'),ensure_ascii=False,indent=1); cv2.imwrite('tmp/masks.png',cv2.resize(v.clip(0,255).astype(np.uint8),(1320,480),interpolation=3))
