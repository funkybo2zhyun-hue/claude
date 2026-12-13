import cv2,numpy as np,sys
c=cv2.VideoCapture(sys.argv[1]); th=[];st=[];prev=None;first=None;reg=[]
while True:
    ok,x=c.read()
    if not ok: break
    s=cv2.resize(x,(1320,480),interpolation=cv2.INTER_AREA).astype(np.float32)
    if prev is not None: st.append(np.abs(s-prev).mean())
    else: first=s
    prev=s; th.append(cv2.resize(x,(440,160),interpolation=cv2.INTER_AREA))
wrap=np.abs(first-prev).mean(); st=np.array(st); nb=np.r_[st[-6:],st[:6]].mean()
print('frames',len(th),'step med %.4f max %.4f @%d'%(np.median(st),st.max(),st.argmax()),'wrap %.4f seam ratio %.2f'%(wrap,wrap/nb))
loc=np.array([np.median(st[max(0,i-8):i+9]) for i in range(len(st))]); print('pops',np.nonzero(st>1.5*loc+.02)[0][:20])
th=np.stack(th).astype(np.int16); n=len(th); r={2:[],4:[],8:[]}; H=np.zeros((160,440))
for i in range(0,n,20):
    d=np.abs(th[(i+180)%n]-th[i]).max(-1); H+=d>=4
    for k in r: r[k].append((d>=k).mean())
for k in r: print('3s change >=%d: mean %.3f min %.3f'%(k,np.mean(r[k]),np.min(r[k])))
cv2.imwrite('tmp/heat.png',cv2.resize((H/H.max()*255).astype(np.uint8),(1320,480)))
for a in (0,900,1800,2700): pass
cv2.imwrite('tmp/thumbs.png',np.vstack([np.hstack([th[i+j*180] for j in range(4)]) for i in (0,1200,2400)]).astype(np.uint8))
