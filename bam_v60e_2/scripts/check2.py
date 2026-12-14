# whole loop: clouds stay inside the sky, what moves on the folds
import sys; sys.argv=['x','none']; exec(open('scripts/main2.py',encoding='utf8').read())
out=T((cv2.dilate((SKY>0).astype(np.uint8),np.ones((3,3),np.uint8))==0).astype(np.float32)); w=0.
for t in range(N): i=base_t.clone(); sky(i,t); w=max(w,((i-base_t).abs().amax(0)*out).max().item())
print('clouds: largest change outside the sky mask over all %d frames: %.6f'%(N,w))
b=SKY[:,[1120,1520]]>.5; print('sky pixels on the folds x1120/x1520:',b.sum(0))
m={1120:0.,1520:0.}
for t in range(0,N,2):
    gn=np.array([wire_d(k,t) for k in KS]); E=T(ends_(gn)); d=WS1*T(gn)[:,None,None]; o=[(d*WN[:,c,None,None]+WTt*((1-FT)*E[:,0,c,None,None]+FT*E[:,1,c,None,None])).sum(0) for c in (0,1)]; o=[q*STA for q in o]; mg=torch.hypot(*o)*(WC.P[0,3]>.3)
    for x in m: m[x]=max(m[x],mg[:,x-WC.x0].max().item())
print('largest wire offset on the folds (px):',{k:round(v,1) for k,v in m.items()})
