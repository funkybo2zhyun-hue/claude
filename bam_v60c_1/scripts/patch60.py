# after prep61: tower edge stays with the tower (not with wire A), two crumbs on the dark tower face go
import pickle,numpy as np,cv2
p=pickle.load(open('tmp/layers.pkl','rb')); q=pickle.load(open('tmp/layers60.pkl','rb')); I=p['I']; lu=I@np.array([.0722,.7152,.2126],np.float32)
s=(slice(96,172),slice(1146,1164)); g=np.clip((cv2.dilate(lu,np.ones((3,3)))[s]-.30)/.10,0,1)*np.clip((p['dist']['A'][s]-2.2)/1.,0,1); p['WA'][s]*=1-g
for b in (p['base'],q['base']):
    b[s]=b[s]*(1-g[...,None])+I[s]*g[...,None]
    y0,y1,x0,x1=74,94,1100,1146; a=b[y0-8:y0-2,x0:x1].mean(0); c=b[y1+2:y1+8,x0:x1].mean(0); k=np.linspace(0,1,y1-y0)[:,None,None]; w=np.clip(np.minimum(np.arange(x1-x0),np.arange(x1-x0)[::-1])/5,0,1)[None,:,None]; f=a[None]*(1-k)+c[None]*k; b[y0:y1,x0:x1]=b[y0:y1,x0:x1]*(1-w)+f*w
pickle.dump(p,open('tmp/layers.pkl','wb'),4); pickle.dump(q,open('tmp/layers60.pkl','wb'),4)
