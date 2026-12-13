# each swinging part at its two extremes next to the original plate (no steam)
import sys; sys.argv=['x','none']; exec(open('scripts/main.py',encoding='utf8').read().replace("if __name__=='__main__':","if False:"))
ref=(I*255).round().astype(np.uint8); g=lambda t:u8(frame(t,False)); ts=range(0,N,4)
def out(n,f,box,s):
    v=[f(t) for t in ts]; a,b=ts[int(np.argmin(v))],ts[int(np.argmax(v))]; x0,y0,x1,y1=box
    cv2.imwrite(f'tmp/x_{n}.png',np.hstack([np.clip(cv2.resize(o[y0:y1,x0:x1],None,fx=s,fy=s,interpolation=2)*1.4,0,255).astype(np.uint8)[...,::-1] for o in (ref,g(a),g(b))])); print(n,a,b)
for k in LAN: x,y=LAN[k][1]; out(k,lambda t:lan_th(k,t),(x-70,y-10,x+70,y+135),5)
for k,(p,*_) in WIRES.items():
    p=np.array(p); out(k,lambda t:wire_d(k,t)[0],(int(p[:,0].min())-25,max(0,int(p[:,1].min())-25),int(p[:,0].max())+25,int(p[:,1].max())+25),3)
out('big',big_th,(40,390,420,960),2)
