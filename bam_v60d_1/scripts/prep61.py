import sys; sys.path.insert(0,'scripts'); src=open('scripts/prep1b.py',encoding='utf8').read().split("yy,xx=np.mgrid")[0].replace('tmp/plate/final_1_v61.png','tmp/plate.png'); exec(src)
D=pickle.load(open('tmp/layers.pkl','rb')); base=D['base'].copy(); R={}; print('same plate',np.abs(D['I']-I).max())
mk=lambda n: cv2.imread(f'keep/m_{n}.png',0).astype(np.float32)/255
grow=lambda m,r: cv2.GaussianBlur(cv2.dilate(m,cv2.getStructuringElement(2,(2*r+1,2*r+1))),(0,0),.6)
M={n:mk(n) for n in ('maro','b1','b2','b0','spike')}
M['dong']=pm(poly((765,496),(899,496),(901,499),(901,634),(898,638),(766,637),(763,634),(763,499)))
M['jebon']=pm(poly((947,444),(1030,444),(1033,447),(1033,549),(1029,552),(948,551),(944,548),(944,448)))
M['whis']=pm(poly((2063,113),(2070,106),(2250,83),(2258,83),(2270,91),(2271,414),(2262,419),(2076,440),(2067,437),(2063,430)))
M['note']=pm(poly((2411,637),(2463,637),(2462,727),(2411,727)))
for n in M:
    r=0 if n in('dong','jebon','whis','note') else 2 if n=='maro' else 1
    R[n]=dict(a=(grow(M[n],r) if r else cv2.GaussianBlur(M[n],(0,0),.5)).astype(np.float32),c=I.copy())
R['maro']['a']*=np.clip(np.arange(W,dtype=np.float32)-1594.5,0,1)[None]     # no sliver of the pole on the cloth
for n in M: base=inp(base,dil((R[n]['a']>.02).astype(np.float32),2),110 if n in('dong','jebon','maro','whis') else 60)
pickle.dump(dict(base=base.astype(np.float32),R=R),open('tmp/layers60.pkl','wb'),4); cv2.imwrite('tmp/base60.png',(base*255).round().clip(0,255).astype(np.uint8))
