import sys; sys.argv=['x','none']; exec(open('scripts/main2.py',encoding='utf8').read())
ref=(I*255).round().clip(0,255).astype(np.uint8); g=lambda t:u8(frame(t,False))
def out(n,d,box,s):
    a,b=int(np.argmin(d)),int(np.argmax(d)); x0,y0,x1,y1=box
    cv2.imwrite(f'tmp/x_{n}.png',np.hstack([np.clip(cv2.resize(o[y0:y1,x0:x1],None,fx=s,fy=s,interpolation=2)*1.35,0,255).astype(np.uint8)[...,::-1] for o in (ref,g(a),g(b))])); print(n,'frames',a,b)
for n,k,bx,s in (('sky','L2',(915,190,1135,420),4),('skyr','R2',(1140,20,1290,350),4),('bund','H2',(1290,90,1660,290),2.4),('diag','D3',(1290,230,1590,430),2.8),('topr','T1',(1780,0,2110,170),2.6)): out(n,np.array([wire_d(k,t) for t in range(N)]),bx,s)
out('awl',FL_[0].d,(0,0,500,330),1.8); out('awr',FL_[1].d,(1560,200,2150,470),1.5); out('aws',FL_[2].d,(670,440,840,560),5)
out('cur',CR[0].d,(2330,320,2540,960),1.8); out('curl',CR[1].d,(1730,460,1860,890),2.4)
for k,r in WR.items(): print(k,'span %.0f'%QW[k][1],'mid swing %.1f px'%np.ptp([wire_d(k,t) for t in range(0,N,4)]))
