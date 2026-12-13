import sys; sys.argv=['x','none']; exec(open('scripts/main34.py',encoding='utf8').read().replace("if __name__=='__main__':","if False:"))
ref=cv2.imread('tmp/plate.png')[...,::-1]; FLY=[]; ts=range(0,N,8); fc={}
def g_(t):
    if t not in fc: fc[t]=u8(frame(t,False))
    return fc[t]
def out(n,f,box,s):
    v=[f(t) for t in ts]; a,b=ts[int(np.argmin(v))],ts[int(np.argmax(v))]; x0,y0,x1,y1=box
    cv2.imwrite(f'tmp/x_{n}.png',np.hstack([np.clip(cv2.resize(o[y0:y1,x0:x1],None,fx=s,fy=s,interpolation=2)*1.35+6,0,255).astype(np.uint8)[...,::-1] for o in (ref,g_(a),g_(b))])); print(n,a,b,round(min(v),2),round(max(v),2))
out('E',lambda t:wire_d('E',t),(1100,120,1540,360),1.4)
out('L1',lambda t:wire_d('L1',t),(890,130,1130,400),2)
out('val',lambda t:sw(t,500,.35,.2),(180,620,700,760),1.2)
out('v2',lambda t:sw(t,900,.35,.2),(680,620,1120,800),1.4)
out('ch',lambda t:sw(t,1066,.4,-.2),(920,400,1120,560),2.4)
out('aw',lambda t:math.sin(TAU*8*t/N),(1880,270,2640,420),.85)
out('lb',lambda t:sw(t,1197,.35,.5),(1120,560,1320,780),2.6)
out('tp',lambda t:sw(t,1450,.3,-.3),(1370,680,1580,960),2.2)
