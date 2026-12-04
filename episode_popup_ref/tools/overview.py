import cv2, numpy as np, sys, os
src, out = sys.argv[1], sys.argv[2]
cap = cv2.VideoCapture(src); fps = cap.get(cv2.CAP_PROP_FPS); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
step = int(round(fps*2)); thumbs=[]; i=0
while True:
    ok = cap.grab()
    if not ok: break
    if i % step == 0:
        ok, f = cap.retrieve()
        t = cv2.resize(f, (240, int(240*f.shape[0]/f.shape[1])))
        s=i/fps; cv2.putText(t, f"{int(s//60)}:{s%60:04.1f}", (4,18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,255,255), 2)
        thumbs.append(t)
    i+=1
cols=12; h,w=thumbs[0].shape[:2]
rows=(len(thumbs)+cols-1)//cols
sheet=np.zeros((rows*h, cols*w,3),np.uint8)
for k,t in enumerate(thumbs): sheet[(k//cols)*h:(k//cols+1)*h,(k%cols)*w:(k%cols+1)*w]=t
cv2.imwrite(out, sheet, [cv2.IMWRITE_JPEG_QUALITY, 80]); print(src, fps, n, sheet.shape)
