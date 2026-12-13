# plate -> wire matte, clean plate, sky mask, loose pieces. Scene values come from scene.py
import sys; sys.path.insert(0,'scripts'); from scene import *
src=open('scripts/prep1b.py',encoding='utf8').read().split("bm=(band>.02)"); hd=src[0].split("from geo1 import *")[1].replace('tmp/plate/final_1_v61.png','tmp/plate.png'); exec(hd)
PIN=[k for k in WIRES]
bm=(band>.02).astype(np.float32); bg0=inp(I,dil(bm,2)); df=np.abs(I-bg0).max(-1); al=np.clip((df-.035)/.06,0,1)*band
bgw=inp(I,dil((al>.12).astype(np.float32),2)); df=np.abs(I-bgw).max(-1); al=np.clip((df-.02)/.07,0,1)*dil(band,1)
al=cv2.morphologyEx(al.astype(np.float32),cv2.MORPH_CLOSE,cv2.getStructuringElement(2,(3,3)))
al=np.clip(cv2.GaussianBlur(al,(0,0),.6)*1.1,0,1)*np.clip(cv2.GaussianBlur(dil(band,1),(0,0),.8)*1.2,0,1)
bs=cv2.GaussianBlur(cv2.dilate(lu(bgw).astype(np.float32),np.ones((3,3),np.uint8)),(0,0),1.5); dkk=np.clip((.86*bs-lumI)/(.50*bs+1e-3),0,1); rb=I[...,2]-I[...,0]; gold=np.clip((rb-GOLD)/.12,0,1)*(lumI<bs*1.02)*(lumI<.75)
near=np.zeros((H,W),np.float32); core2=near.copy()
for k in WIRES: near=np.maximum(near,np.clip((WIRES[k][1]+(1.5 if WIRES[k][4] else 0)+2.6-dist[k])/1.6,0,1)); core2=np.maximum(core2,np.clip(WIRES[k][1]-1-dist[k],0,1))
ad=cv2.morphologyEx(np.maximum(dkk,gold*.9).astype(np.float32),cv2.MORPH_CLOSE,cv2.getStructuringElement(2,(3,3)))*near; ad=np.clip(cv2.GaussianBlur(ad,(0,0),.6)*1.12,0,1)
br=np.clip((bs-.26)/.10,0,1); al=al*(1-br)+ad*br
for k in THICK: c=np.clip(WIRES[k][1]-dist[k],0,1)*(lumI<.30); al=np.maximum(al,cv2.GaussianBlur(cv2.morphologyEx(c.astype(np.float32),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8)),(0,0),.6))
nw=np.zeros((H,W),np.float32)
for p in NOWIRE: nw=np.maximum(nw,pm(poly(*p)))
if 'TUBES' in globals():        # single cables: a clean round matte on the cable itself, crossing lines stay behind
    al=np.zeros((H,W),np.float32)
    for k in TUBES: al=np.maximum(al,np.clip((WIRES[k][1]+.5-dist[k])/1.2,0,1))
    al=np.clip(cv2.GaussianBlur(al.astype(np.float32),(0,0),.45),0,1)
al=al*(1-nw); WA=al.astype(np.float32); b1=inp(I,dil((al>.05).astype(np.float32),2)); base=b1*(1-nw[...,None])+I*nw[...,None]
# pieces
R={}; grow=lambda m,r: cv2.GaussianBlur(cv2.dilate(m,cv2.getStructuringElement(2,(2*r+1,2*r+1))),(0,0),.6); M={}
for n,(kind,v,r,pad) in PIECES.items():
    m=cv2.imread(f'keep/m_{n}.png',0).astype(np.float32)/255 if kind=='sam' else pm(poly(*v))
    if kind=='sam':
        if v: m=m*pm(poly(*v))
        b=(m>.5).astype(np.uint8); k,lb,st,_=cv2.connectedComponentsWithStats(b); kp=np.isin(lb,[i for i in range(1,k) if st[i,4]>60]); m=m*cv2.dilate(kp.astype(np.uint8),np.ones((3,3)))
        m=cv2.morphologyEx(m.astype(np.float32),cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
    M[n]=m; R[n]=dict(a=(grow(m,r) if r else cv2.GaussianBlur(m,(0,0),.5)).astype(np.float32),c=I.copy())
tie=np.max([R[n]['a'] for n in R],0)
WA=WA*(1-np.clip(np.max([R[n]['a'] for n in PFRONT],0)*1.2,0,1)) if PFRONT else WA
for n in R: base=inp(base,dil((R[n]['a']>.02).astype(np.float32),2),PIECES[n][3])
# sky: smooth colour field fitted to the wire-free plate, mask by darkness against it
sp_=np.max([pm(poly(*p)) for p in SKYP],0); 
for p in SKYN: sp_=sp_*(1-pm(poly(*p)))
lb=lu(base); Xn,Yn=(xx-SKC[0])/SKC[2],(yy-SKC[1])/SKC[3]; A=np.stack([Xn**i*Yn**j for i in range(4) for j in range(4-i)],-1); fit=np.zeros_like(base); ok=(cv2.erode((sp_>.9).astype(np.uint8),np.ones((5,5)))>0); w=ok.copy()
for it in range(12):
    ys,xs=np.nonzero(w); s=slice(None,None,7); c,*_=np.linalg.lstsq(A[ys,xs][s],base[ys,xs][s],rcond=None); d=base[ok]-(A[ok]@c); ld=d@np.array([.0722,.7152,.2126],np.float32); hue=np.abs(d).max(-1); w[ok]=(ld>-SKT[0])&(ld<SKT[1])&(hue<.09)
fit=(A@c).astype(np.float32).clip(0,1); lf=lu(fit); sk=np.clip((lb/(lf+1e-3)-SKD)/.16,0,1)*np.clip(1-(np.abs((base-fit)[...,0]-(base-fit)[...,2])-.16)/.1,0,1)*sp_
sk=cv2.morphologyEx(sk.astype(np.float32),cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
# thin drawn wires that stay still: keep them as a real matte (line darkness against the sky just beside them), not as holes
K_=cv2.getStructuringElement(2,(9,9)); fill=cv2.morphologyEx(sk,cv2.MORPH_CLOSE,K_); loc=cv2.GaussianBlur(cv2.morphologyEx(lb.astype(np.float32),cv2.MORPH_CLOSE,K_),(0,0),1.5); thin=np.clip((lb/(loc+1e-3)-.28)/.60,0,1)
sk=np.where(fill>sk+.02,fill*thin,np.minimum(sk,cv2.GaussianBlur(thin,(0,0),.01+.3)+(sk<.99)*1.)); sk=cv2.GaussianBlur(sk.astype(np.float32),(0,0),.45); print('sky px',(sk>.5).sum())
clean=base*(1-sk[...,None])+fit*sk[...,None]
pickle.dump(dict(I=I,base=clean.astype(np.float32),L={},WA=WA.astype(np.float32),Q=Q_,dist={k:np.minimum(v,1e3).astype(np.float32) for k,v in dist.items()},sp=sp,R=R,SKY=sk.astype(np.float32),FIT=fit),open('tmp/layers.pkl','wb'),4)
cv2.imwrite('tmp/base60.png',(clean*255).round().clip(0,255).astype(np.uint8)); cv2.imwrite('tmp/alpha.png',(np.maximum(WA,tie)*255).astype(np.uint8)); cv2.imwrite('tmp/skym.png',(sk*255).astype(np.uint8))
cv2.imwrite('tmp/pv.png',np.vstack([cv2.resize(v,(1320,480),interpolation=3) for v in (cv2.imread('tmp/base60.png'),np.repeat(cv2.imread('tmp/alpha.png',0)[...,None],3,2)//2+np.dstack([cv2.imread('tmp/skym.png',0)*0]*2+[cv2.imread('tmp/skym.png',0)//2]))]))
