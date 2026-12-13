import sys; sys.argv=['x','none']; exec(open('scripts/main60.py',encoding='utf8').read().replace("if __name__=='__main__':","if False:"))
ref=(I*255).round().astype(np.uint8); FLY=[]
ts=range(0,N,4); fc={}
def g(t):
    if t not in fc: fc[t]=u8(frame(t,False))
    return fc[t]
def out(n,f,box,s):
    v=[f(t) for t in ts]; a,b=ts[int(np.argmin(v))],ts[int(np.argmax(v))]; x0,y0,x1,y1=box
    cv2.imwrite(f'tmp/x_{n}.png',np.hstack([np.clip(cv2.resize(o[y0:y1,x0:x1],None,fx=s,fy=s,interpolation=2)*1.35+6,0,255).astype(np.uint8)[...,::-1] for o in (ref,g(a),g(b))])); print(n,a,b)
out('sw',lambda t:sw(t,300,.45,-.1),(50,330,560,720),1.7)
out('cl',lambda t:sw(t,1730,.25,.1),(1540,340,1860,660),2.4)
out('lp',lambda t:sw(t,1935,.2,0,lag=8),(1740,400,2040,650),2.6)
out('st',lambda t:float(SW1[t]),(1540,560,1820,830),2.6)
out('go',lambda t:sw(t,930,.4,.3),(860,660,1220,880),2.2)
out('pa',lambda t:sw(t,2230,.3,0),(2080,700,2360,960),2.6)
out('wi',lambda t:wire_d('w5',t)[0],(1100,0,1580,640),1.6)
