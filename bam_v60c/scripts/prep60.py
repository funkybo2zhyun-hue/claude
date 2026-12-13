# extra hanging pieces on top of the v59 layers: matte, hidden part filled, wall behind filled
import sys; sys.path.insert(0,'scripts'); import numpy as np
src=open('scripts/prep5.py',encoding='utf8').read().split("def line(")[0].replace('repo/bam_v61/final_5.png','tmp/plate.png'); exec(src)
D=pickle.load(open('tmp/layers.pkl','rb')); base=D['base'].copy(); R={}
mk=lambda n: cv2.imread(f'keep/m_{n}.png',0).astype(np.float32)/255
grow=lambda m,r: cv2.GaussianBlur(cv2.dilate(m,cv2.getStructuringElement(2,(2*r+1,2*r+1))),(0,0),.6)
M={n:mk(n) for n in ('swag1','swag2','cloth','plate','lamp0','lamp1','lamp2','lamp3','lamp4','green','flap','flower')}
for n in M:   # keep main blob, close pin holes
    b=(M[n]>.5).astype(np.uint8); k,lb,st,_=cv2.connectedComponentsWithStats(b); keep=np.isin(lb,[i for i in range(1,k) if st[i,4]>(60 if n[:4]=='swag' else 300)]); M[n]=M[n]*cv2.dilate(keep.astype(np.uint8),np.ones((3,3)))
for n in ('swag1','swag2'): M[n]=cv2.morphologyEx(M[n],cv2.MORPH_CLOSE,np.ones((7,7),np.uint8))
gol=pm(poly((902,700),(960,700),(962,703),(963,858),(960,860),(902,860),(899,857),(899,703)))
M['gol']=gol
I0=I.copy()
def add(n,r,col=None): R[n]=dict(a=grow(M[n],r) if r else cv2.GaussianBlur(M[n],(0,0),.5),c=I0 if col is None else col)
for n in ('swag1','swag2'): add(n,2)
for n in ('cloth','green','flap'): add(n,2)
add('plate',1); add('gol',1); add('flower',2)
# lamps: rightmost is in front; the part of the next one it hides is painted in
for i in range(5):
    c=I0; m=M['lamp%d'%i]
    if i:
        pts=np.argwhere(m>.5)[:,::-1]; h=cv2.convexHull(pts.astype(np.int32)); hu=np.zeros((H,W),np.uint8); cv2.fillPoly(hu,[h],255); hu=hu.astype(np.float32)/255
        nb=grow(M['lamp%d'%(i-1)],2); c=inp(I0,dil((nb>.02).astype(np.float32),1),40); m=np.maximum(m,np.where(nb>.02,hu,0)); M['lamp%d'%i]=m
    add('lamp%d'%i,2,c.astype(np.float32))
# cloth continues a little under the plate
c=inp(I0,dil((R['plate']['a']>.02).astype(np.float32),2),60); ex=pm(poly((1612,562),(1640,534),(1668,512),(1672,556),(1640,580),(1622,575)))*(R['plate']['a']>.02); 
cc=I0.copy(); cm=cv2.GaussianBlur((R['plate']['a']>.02).astype(np.float32),(0,0),1.)[...,None]; R['cloth']['c']=I0*(1-cm)+c*cm
# walls behind
order=[('swag1','swag2'),('cloth','plate'),('lamp0','lamp1','lamp2','lamp3','lamp4'),('green','flap'),('gol',),('flower',)]
for g in order:
    m=np.max([dil((R[n]['a']>.02).astype(np.float32),2) for n in g],0)
    if g[0]=='lamp0': m=np.maximum(m,pm(poly((1738,598),(1762,572),(1776,600),(1800,600),(1800,646),(1752,650),(1738,630))))
    base=inp(base,m,130 if g[0]!='flower' else 40)
# in front of the lower bundle: the sign box it hangs under
box=pm(poly((345,545),(372,540),(482,596),(486,656),(379,645),(345,643)))*(1-np.clip(R['swag2']['a']*1.5,0,1)); 
hop=pm(poly((345,546),(379,546),(482,596),(484,654),(379,646),(345,644))); ih=inp(I0,dil((hop>.02).astype(np.float32),2),70); base=inp(base,dil((hop>.02).astype(np.float32),2),70)
R['hbox']=dict(a=box,c=ih); R['hop']=dict(a=cv2.GaussianBlur(hop,(0,0),.5),c=I0)
pickle.dump(dict(base=base.astype(np.float32),R={k:dict(a=v['a'].astype(np.float32),c=v['c'].astype(np.float32)) for k,v in R.items()}),open('tmp/layers60.pkl','wb'),4)
cv2.imwrite('tmp/base60.png',(base*255).round().clip(0,255).astype(np.uint8))
