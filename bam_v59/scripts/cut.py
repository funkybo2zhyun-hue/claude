import re
s=open('scripts/prep.py',encoding='utf8').read()
s=s.replace("repo/bam_v55/final_5.png","repo/bam_v61/final_5.png")
i=s.index("# ---- big lantern"); j=s.index("L['paper']=dict("); 
new='''# ---- bulb string: one cord, six bulbs hanging from it
from strg import *
q,s_,ln_c=wire_path(CORD,800)
y0c,y1c,x0c,x1c=560,760,1515,1800; g=np.stack([xx[y0c:y1c,x0c:x1c],yy[y0c:y1c,x0c:x1c]],-1).reshape(-1,1,2); e=np.concatenate([((g[b:b+5000]-q[None].astype(np.float32))**2).sum(-1) for b in range(0,len(g),5000)])
dc=np.full((H,W),1e6,np.float32); dc[y0c:y1c,x0c:x1c]=np.sqrt(e.min(1)).reshape(y1c-y0c,-1); sc=np.zeros((H,W),np.float32); sc[y0c:y1c,x0c:x1c]=(s_[e.argmin(1)]/ln_c).reshape(y1c-y0c,-1)
hwd=np.interp(sc,[0,.06,.15,.8,1],[5,9,12,13,12]); band_=((dc<hwd)&(sc>.002)).astype(np.float32)
bp=[bulb_mask(b) for b in BLB]; stem=[stem_mask(b) for b in BLB]
shade=pm(SHADE)
allm=np.maximum(band_,np.max(bp+stem,0))
bgs=inp(base2,dil(allm,3)*(1-shade),120)
da=lu(bgs)-lu(I); ad=np.abs(I-bgs).max(-1)
mat=np.clip((np.maximum(da,ad*.8*(sc<.2))-.035)/.09,0,1); mat=np.maximum(mat,np.clip((.085-lu(I))/.03,0,1)*(dc<7)*(sc>.12))
cord=mat*band_*np.clip((yy*0+1),0,1); cord=cv2.GaussianBlur(cord.astype(np.float32),(0,0),.45)
low=np.max([np.clip(yy-(b['at'][1]+5),0,1)*np.maximum(bp[i],stem[i]) for i,b in enumerate(BLB)],0); cord=cord*(1-low)
L['cord']=dict(a=cord.astype(np.float32),s=sc,c=I.copy())
for i,b in enumerate(BLB):
    a=np.maximum(bp[i],mat*stem[i]*np.clip(yy-(b['at'][1]-2),0,1)); L['bulb%d'%i]=dict(a=cv2.GaussianBlur(a.astype(np.float32),(0,0),.5),c=I.copy())
L['shade']=dict(a=cv2.GaussianBlur(shade,(0,0),.5),c=I.copy())
base3=bgs
'''
s=s[:i]+new+s[j:]
s=re.sub(r"L\['pole'\]=dict.*\n","",s); s=s[:s.index("cv2.imwrite('tmp/p1.png'")]
s+='''
cv2.imwrite('tmp/p1.png',np.hstack([cr(b,1515,550,1830,820,4),cr(V,1515,550,1830,820,4)]))
cv2.imwrite('tmp/p2.png',cr(b,0,380,460,960,2))
'''
open('scripts/prep5.py','w',encoding='utf8').write(s)
