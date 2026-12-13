import sys; sys.argv=['x','none']; exec(open('scripts/main5.py',encoding='utf8').read().replace("if __name__=='__main__':","if False:"))
ref=(I*255).round().astype(np.uint8); fc={}
def g(t):
    if t not in fc: fc[t]=u8(frame(t,False))
    return fc[t]
ts=range(0,N,4)
def out(n,f,box,s):
    v=[f(t) for t in ts]; a,b=ts[int(np.argmin(v))],ts[int(np.argmax(v))]; x0,y0,x1,y1=box
    cv2.imwrite(f'tmp/x_{n}.png',np.hstack([np.clip(cv2.resize(o[y0:y1,x0:x1],None,fx=s,fy=s,interpolation=2)*1.4,0,255).astype(np.uint8)[...,::-1] for o in (ref,g(a),g(b))])); print(n,a,b,'swing %.1f px'%(max(v)-min(v)))
out('str',lambda t:float(cord_d(.5,t)[0]),(1540,560,1800,815),3)
for q in SB: v=[float(cord_d(q['s'],t)[0])+q['th'][t]*(q['b']['bot']-q['at'][1]) for t in ts]; print('bulb s %.2f bottom swing %.1f px'%(q['s'],max(v)-min(v)))
for k,(p,*_) in WIRES.items():
    p=np.array(p); out(k,lambda t:wire_d(k,t)[0],(int(p[:,0].min())-25,max(0,int(p[:,1].min())-25),int(p[:,0].max())+25,int(p[:,1].max())+25),3)
