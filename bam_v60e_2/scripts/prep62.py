import sys; sys.path.insert(0,'scripts'); from geo2 import *
import torch,os,pickle
I=rd('tmp/plate/final_2_v61.png').astype(np.float32)/255
lu=lambda a:a@np.array([.0722,.7152,.2126],np.float32); src=open('scripts/prep1b.py',encoding='utf8').read(); exec(src[src.index('lama='):src.index("# the bundle's own outline")])
D=pickle.load(open('tmp/layers.pkl','rb')); base=D['base'].copy(); R={}; print('same plate',np.abs(D['I']-I).max())
mk=lambda n: cv2.imread(f'keep/m_{n}.png',0).astype(np.float32)/255
grow=lambda m,r: cv2.GaussianBlur(cv2.dilate(m,cv2.getStructuringElement(2,(2*r+1,2*r+1))),(0,0),.6)
M={n:mk(n) for n in ('bush','bag','cur1','cur2')}
M['jebon']=np.maximum(pm(poly((614,566),(669,566),(673,570),(673,695),(669,699),(614,698),(611,694),(611,570))),pm(poly((603,677),(613,677),(613,685),(603,685))))
M['h24']=pm(poly((699,576),(742,576),(745,579),(745,629),(741,632),(699,631),(697,628),(697,579)))
M['bag']=pm(poly((876,663),(884,661),(891,659),(905,661),(911,662),(918,671),(917,688),(919,698),(912,708),(904,714),(894,715),(884,711),(876,704),(879,696),(880,688),(877,676)))
M['post']=pm(poly((82,545),(139,548),(133,634),(77,631)))
for n in M:
    r=0 if n in('jebon','h24','post') else 1
    R[n]=dict(a=(grow(M[n],r) if r else cv2.GaussianBlur(M[n],(0,0),.5)).astype(np.float32),c=I.copy())
for n in M: base=inp(base,dil((R[n]['a']>.02).astype(np.float32),3),120)
pickle.dump(dict(base=base.astype(np.float32),R=R),open('tmp/layers60.pkl','wb'),4); cv2.imwrite('tmp/base60.png',(base*255).round().clip(0,255).astype(np.uint8))
