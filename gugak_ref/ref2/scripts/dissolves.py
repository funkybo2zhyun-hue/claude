# Dissolve finder: Bhattacharyya distance between frame i-W and i+W (HSV hist), all frames of a range.
import cv2, sys, numpy as np
src,a,b,W=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4])
cap=cv2.VideoCapture(src); H={}; G={}; i=0
while i<=b:
    ok,f=cap.read()
    if not ok: break
    if i>=a:
        s=cv2.resize(f,(240,135),interpolation=cv2.INTER_AREA)
        hsv=cv2.cvtColor(s,cv2.COLOR_BGR2HSV)
        h=cv2.normalize(cv2.calcHist([hsv],[0,1,2],None,[16,8,8],[0,180,0,256,0,256]),None).flatten()
        H[i]=h; G[i]=cv2.cvtColor(s,cv2.COLOR_BGR2GRAY).astype(np.float32)
    i+=1
D=np.zeros(b+1)
for i in range(a+W,b-W+1):
    D[i]=cv2.compareHist(H[i-W],H[i+W],cv2.HISTCMP_BHATTACHARYYA)
# peaks
pk=[]
for i in range(a+W,b-W+1):
    if D[i]>0.35 and D[i]==D[max(a,i-W):i+W+1].max():
        # span: where D above half-peak
        lo=i
        while lo>a+W and D[lo-1]>D[i]*0.5: lo-=1
        hi=i
        while hi<b-W and D[hi+1]>D[i]*0.5: hi+=1
        pk.append((i,round(float(D[i]),3),lo,hi))
for p in pk: print("peak f%d D=%.3f half-span f%d-f%d (%.2fs-%.2fs)"%(p[0],p[1],p[2],p[3],p[2]*1001/30000,p[3]*1001/30000))
