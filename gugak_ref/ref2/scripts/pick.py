import cv2, sys, numpy as np
src,out=sys.argv[1],sys.argv[2]; fs=[int(x) for x in sys.argv[3].split(',')]
cap=cv2.VideoCapture(src); cells={}; i=0; last=max(fs)
while i<=last:
    ok,f=cap.read()
    if not ok: break
    if i in fs:
        t=cv2.resize(f,(480,270),interpolation=cv2.INTER_AREA); cv2.rectangle(t,(0,0),(480,20),(0,0,0),-1)
        cv2.putText(t,f"f{i} {i*1001/30000:.2f}s",(4,15),cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,255,255),1); cells[i]=t
    i+=1
c=[cells[x] for x in fs]
while len(c)%5: c.append(np.zeros_like(c[0]))
cv2.imwrite(out,np.vstack([np.hstack(c[r:r+5]) for r in range(0,len(c),5)]),[cv2.IMWRITE_JPEG_QUALITY,80])
