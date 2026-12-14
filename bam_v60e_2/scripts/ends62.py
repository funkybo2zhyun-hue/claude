import sys; sys.argv=['x','none']; exec(open('scripts/main62.py',encoding='utf8').read().replace("if __name__=='__main__':","if False:"))
ref=(I*255).round().astype(np.uint8); FLY=[]
ts=range(0,N,4); fc={}
def g(t):
    if t not in fc: fc[t]=u8(frame(t,False))
    return fc[t]
def out(n,f,box,s):
    v=[f(t) for t in ts]; a,b=ts[int(np.argmin(v))],ts[int(np.argmax(v))]; x0,y0,x1,y1=box
    cv2.imwrite(f'tmp/x_{n}.png',np.hstack([np.clip(cv2.resize(o[y0:y1,x0:x1],None,fx=s,fy=s,interpolation=2)*1.35+6,0,255).astype(np.uint8)[...,::-1] for o in (ref,g(a),g(b))])); print(n,a,b)
out('c1',lambda t:float(CR[0].d[t]),(2300,320,2600,960),1.5)
out('c2',lambda t:float(CR[1].d[t]),(1700,460,1900,900),2)
out('bu',lambda t:sw(t,1360,.2,.1),(1270,370,1460,560),3.2)
out('jb',lambda t:sw(t,680,.25,0),(590,540,790,740),3)
out('po',lambda t:sw(t,110,.25,0),(50,500,200,670),3.6)
out('bg',lambda t:sw(t,890,.15,.5),(850,640,950,740),5)
out('f1',lambda t:float(FL_[0].d[t]),(0,0,500,330),1.3)
out('f2',lambda t:float(FL_[1].d[t]),(1550,190,2160,480),1.05)
out('f3',lambda t:float(FL_[2].d[t]),(670,440,840,560),3.6)
out('wl',lambda t:wire_d('L2',t),(900,180,1170,480),2.3)
out('wr',lambda t:wire_d('H2',t),(1130,0,1660,460),1.2)
out('wt',lambda t:wire_d('T1',t),(1780,0,2110,170),1.9)
