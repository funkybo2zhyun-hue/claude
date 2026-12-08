import cv2,numpy as np,sys
for f in sys.argv[1:]:
    cap=cv2.VideoCapture(f); fr=[]
    while True:
        ok,x=cap.read()
        if not ok: break
        fr.append(cv2.resize(x,(660,240),interpolation=cv2.INTER_AREA).astype(np.int16))
    n=len(fr); d=np.array([np.abs(fr[(i+1)%n]-fr[i]).mean() for i in range(n)])
    s=d[:-1]
    # pop detection: step much larger than neighbours
    nb=np.maximum(np.convolve(s,np.ones(5)/5,'same'),0.05)
    pops=np.nonzero(s>2.5*nb+0.3)[0]
    print(f,'frames',n,'step median %.3f max %.3f wrap %.3f'%(np.median(s),s.max(),d[-1]),'wrap/neighbours %.2f'%(d[-1]/((s[-3:].mean()+s[:3].mean())/2+1e-6)),'pops',pops[:10])
    top=np.argsort(s)[-4:]; print('  largest steps at',top, s[top].round(3))
