import cv2,sys,numpy as np
def g(p):
    c=cv2.VideoCapture(p); L=[]; i=0
    while True:
        ok,f=c.read()
        if not ok: break
        if i<14 or i>=3794: L.append(f.astype(np.float32))
        i+=1
    return L
def s(a,b): return abs(a-b).mean()
for p in sys.argv[1:]:
    L=g(p); A=L[14:]+L[:14]; print(p,' '.join('%.2f'%s(A[i],A[i+1]) for i in range(27)),'| 6-frame-gap across seam %.2f, before %.2f, after %.2f'%(s(A[10],A[17]),s(A[4],A[11]),s(A[16],A[23])))
