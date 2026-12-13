import sys; sys.argv=['x','none']; exec(open('scripts/main60.py',encoding='utf8').read().replace("if __name__=='__main__':","if False:"))
ref=(I*255).round().astype(np.uint8); FLY=[]
ts=range(0,N,4); fc={}
def g(t):
    if t not in fc: fc[t]=u8(frame(t,False))
    return fc[t]
def out(n,f,box,s):
    v=[f(t) for t in ts]; a,b=ts[int(np.argmin(v))],ts[int(np.argmax(v))]; x0,y0,x1,y1=box
    cv2.imwrite(f'tmp/x_{n}.png',np.hstack([np.clip(cv2.resize(o[y0:y1,x0:x1],None,fx=s,fy=s,interpolation=2)*1.35+6,0,255).astype(np.uint8)[...,::-1] for o in (ref,g(a),g(b))])); print(n,a,b)







out('lamp',lambda t:wire_d('w7',t)[0],(1080,320,1240,480),5)
out('or',lambda t:wire_d('w6',t)[0],(1290,400,1450,640),5)
