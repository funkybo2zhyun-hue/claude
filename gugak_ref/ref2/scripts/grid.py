import cv2, sys, numpy as np
src,out,a,b,step=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5])
fps=30000/1001
cap=cv2.VideoCapture(src); cells=[]; i=0
while i<=b:
    ok,f=cap.read()
    if not ok: break
    if i>=a and (i-a)%step==0:
        t=cv2.resize(f,(256,144),interpolation=cv2.INTER_AREA); cv2.rectangle(t,(0,0),(256,18),(0,0,0),-1)
        cv2.putText(t,f"f{i} {i/fps:.1f}s",(3,13),cv2.FONT_HERSHEY_SIMPLEX,0.42,(0,255,255),1); cells.append(t)
    i+=1
while len(cells)%10: cells.append(np.zeros_like(cells[0]))
cv2.imwrite(out,np.vstack([np.hstack(cells[r:r+10]) for r in range(0,len(cells),10)]),[cv2.IMWRITE_JPEG_QUALITY,80])
