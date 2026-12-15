import sys; sys.argv=['x','none']; exec(open('scripts/main61.py',encoding='utf8').read().replace("if __name__=='__main__':","if False:"))
ref=(I*255).round().astype(np.uint8); FLY=[]
ts=range(0,N,4); fc={}
def g(t):
    if t not in fc: fc[t]=u8(frame(t,False))
    return fc[t]
def out(n,f,box,s):
    v=[f(t) for t in ts]; a,b=ts[int(np.argmin(v))],ts[int(np.argmax(v))]; x0,y0,x1,y1=box
    cv2.imwrite(f'tmp/x_{n}.png',np.hstack([np.clip(cv2.resize(o[y0:y1,x0:x1],None,fx=s,fy=s,interpolation=2)*1.35+6,0,255).astype(np.uint8)[...,::-1] for o in (ref,g(a),g(b))])); print(n,a,b)
out('dg',lambda t:sw(t,900,.4,0),(740,430,1060,660),2)
out('ma',lambda t:sw(t,1620,.25,.1),(1560,450,1720,620),3.5)
out('bb',lambda t:sw(t,1450,.2,0),(1370,610,1580,760),3)
out('sp',lambda t:sw(t,1790,.2,.4),(1700,640,1880,730),3.5)
out('aw',lambda t:sw(t,590,.2,.3),(400,500,800,640),1.6)
out('w1',lambda t:wire_d('A',t),(380,0,1000,480),1)
out('w2',lambda t:wire_d('J',t),(1000,0,1640,480),1)
out('w3',lambda t:wire_d('R2',t),(1640,0,2200,480),1.1)
