import sys; sys.argv=['x','none']; exec(open('scripts/main61.py',encoding='utf8').read().replace("if __name__=='__main__':","if False:"))
ref=cv2.imread('tmp/plate.png')[...,::-1]; ts=range(0,N,8); FLZ=FLY; FLY=[]
def out(n,f,box,s):
    v=[f(t) for t in ts]; a_,b_=ts[int(np.argmin(v))],ts[int(np.argmax(v))]; x0,y0,x1,y1=box
    cv2.imwrite(f'tmp/x_{n}.png',np.hstack([np.clip(cv2.resize(o[y0:y1,x0:x1],None,fx=s,fy=s,interpolation=2)*1.3+6,0,255).astype(np.uint8)[...,::-1] for o in (ref,u8(frame(a_,False)),u8(frame(b_,False)))])); print(n,a_,b_,min(v),max(v))
out('wh',lambda t:sw(t,2170,.3,.15),(2030,60,2320,460),1.9); out('nt',lambda t:sw(t,2436,.25,.5),(2380,610,2500,750),4)
FLY=FLZ; RR=[]
for f_ in FLY:
    row=[]
    for k in (.3,.5,.7):
        tt=f_.i0+int((f_.t1-f_.i0)*k); o=u8(frame(tt%N)); x,y=f_.pos(tt)[:2]; x=int(np.clip(x,200,W-200)); y=int(np.clip(y,150,H-150)); row.append(o[y-150:y+150,x-200:x+200,::-1])
    RR.append(np.hstack(row))
cv2.imwrite('tmp/x_fly.png',np.vstack(RR))
