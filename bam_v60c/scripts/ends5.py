import sys; sys.argv=['x','none']; exec(open('scripts/main60.py',encoding='utf8').read().replace("if __name__=='__main__':","if False:"))
FLZ=FLY; FLY=[]; ts=range(0,N,8)
ref=cv2.imread('tmp/plate.png')[...,::-1]
v=[sw(t,430,.3,.35) for t in ts]; a,b=ts[int(np.argmin(v))],ts[int(np.argmax(v))]; print(a,b,min(v),max(v))
x0,y0,x1,y1=320,520,540,700
cv2.imwrite('tmp/x_hop.png',np.hstack([np.clip(cv2.resize(o[y0:y1,x0:x1],None,fx=3,fy=3,interpolation=2)*1.3+6,0,255).astype(np.uint8)[...,::-1] for o in (ref,u8(frame(a,False)),u8(frame(b,False)))]))
FLY=FLZ; RR=[]
for f in FLY:
    q_=[f.i0+int((f.t1-f.i0)*k) for k in (.3,.5,.7)]; row=[]
    for t in q_:
        o=u8(frame(t%N)); x,y=f.pos(t)[:2]; x=int(np.clip(x,200,W-200)); y=int(np.clip(y,150,H-150)); row.append(o[y-150:y+150,x-200:x+200,::-1])
    RR.append(np.hstack(row))
cv2.imwrite('tmp/x_fly.png',np.vstack(RR))
