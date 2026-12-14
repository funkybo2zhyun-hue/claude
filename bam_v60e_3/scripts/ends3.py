import sys; sys.argv=['x','none']; exec(open('scripts/main34.py',encoding='utf8').read().replace("if __name__=='__main__':","if False:"))
ref=cv2.imread('tmp/plate.png')[...,::-1]; FLY=[]
ts=range(0,N,4); fc={}
def g(t):
    if t not in fc: fc[t]=u8(frame(t,False))
    return fc[t]
def out(n,f,box,s):
    v=[f(t) for t in ts]; a,b=ts[int(np.argmin(v))],ts[int(np.argmax(v))]; x0,y0,x1,y1=box
    cv2.imwrite(f'tmp/x_{n}.png',np.hstack([np.clip(cv2.resize(o[y0:y1,x0:x1],None,fx=s,fy=s,interpolation=2)*1.35+6,0,255).astype(np.uint8)[...,::-1] for o in (ref,g(a),g(b))])); print(n,a,b,round(min(v),2),round(max(v),2))
out('mc',lambda t:wire_d('MC',t),(980,150,1520,470),1.2)
out('top',lambda t:wire_d('MC',t),(900,0,1480,360),1.1)
out('cl',lambda t:sw(t,1530,.4,-.2),(1420,100,1720,400),2)
out('pqr',lambda t:wire_d('p',t),(1520,100,1840,300),2)
out('bd',lambda t:sw(t,2500,.4,.2),(2340,40,2640,320),2)
out('sg',lambda t:sw(t,925,.4,-.1),(820,240,1000,700),2)
out('da',lambda t:sw(t,684,.45,.2),(560,570,820,770),2)
out('kn',lambda t:sw(t,150,.2,.3),(60,270,260,440),3)
out('fr',lambda t:sw(t,1050,.2,.1),(1010,660,1100,730),6)
out('h2',lambda t:sw(t,2042,.3,0.),(1960,560,2120,690),3.5)
