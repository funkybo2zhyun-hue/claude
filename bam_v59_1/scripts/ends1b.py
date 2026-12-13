
import sys; sys.argv=['x','none']; exec(open('scripts/main1b.py',encoding='utf8').read())
ref=(I*255).round().clip(0,255).astype(np.uint8); g=lambda t:u8(frame(t)); R={}
def out(n,d,box,s):
    a,b=int(np.argmin(d)),int(np.argmax(d)); x0,y0,x1,y1=[int(v) for v in box]; x0=max(0,x0);y0=max(0,y0)
    cv2.imwrite(f'tmp/x_{n}.png',np.hstack([np.clip(cv2.resize(o[y0:y1,x0:x1],None,fx=s,fy=s,interpolation=2)*1.35,0,255).astype(np.uint8)[...,::-1] for o in (ref,g(a),g(b))])); print(n,'frames',a,b)
for k,j,bx in (('top','E',(1030,0,1330,340)),('bundle','H',(1130,0,1430,240)),('right','R1',(1330,0,1560,220)),('low','N',(1050,320,1330,580)),('low2','L',(1230,320,1500,580))): out(k,np.array([wire_d(j,t) for t in range(N)]),bx,3)
for k,r in WR.items(): print(k,'span %.0f'%QW[k][1],'mid swing %.1f px'%np.ptp([wire_d(k,t) for t in range(0,N,4)]))

out('awn',AWD,(400,500,770,590),2)
