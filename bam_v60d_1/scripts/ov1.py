import sys; sys.path.insert(0,'scripts'); from geo1 import *
I=rd('tmp/final_1.png'); lum=I.astype(np.float32)@np.array([.114,.587,.299],np.float32)/255
s=4; x0,y0,x1,y1=1020,0,1560,570; v=cv2.resize(I[y0:y1,x0:x1],None,fx=s,fy=s,interpolation=2); v=np.clip(v*1.3,0,255).astype(np.uint8)
for i,(k,(p,h,*_,r)) in enumerate(WIRES.items()):
    q,_,ln=snap(lum,p,r); c=[(0,0,255),(0,255,255),(0,255,0),(255,0,255),(255,255,0)][i%5]
    cv2.polylines(v,[np.round((q-[x0,y0]+.5)*s).astype(np.int32)],0,c,1,cv2.LINE_AA); m=q[len(q)//2]; cv2.putText(v,k,(int((m[0]-x0)*s)+6,int((m[1]-y0)*s)-6),0,.7,c,2)
cv2.imwrite('tmp/ov_a.png',v[:1400]); cv2.imwrite('tmp/ov_b.png',v[1200:])
