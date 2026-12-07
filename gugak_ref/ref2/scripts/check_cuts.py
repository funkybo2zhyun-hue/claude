import cv2, sys, numpy as np
src=sys.argv[1]; out=sys.argv[2]; cs=[int(x) for x in sys.argv[3].split(',')]
need={c+d:c for c in cs for d in range(-3,3)}
cap=cv2.VideoCapture(src); tiles={}; i=0
while True:
    ok,f=cap.read()
    if not ok: break
    if i in need: tiles[i]=cv2.resize(f,(320,180),interpolation=cv2.INTER_AREA)
    i+=1
rows=[]
for c in cs:
    cells=[]
    for d in range(-3,3):
        t=tiles[c+d].copy(); cv2.rectangle(t,(0,0),(320,20),(0,0,0),-1)
        cv2.putText(t,f"f{c+d}",(4,15),cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,255,255) if d==0 else (255,255,255),1)
        cells.append(t)
    rows.append(np.hstack(cells))
for k in range(0,len(rows),9):
    cv2.imwrite(f"{out}_{k//9}.jpg",np.vstack(rows[k:k+9]),[cv2.IMWRITE_JPEG_QUALITY,80])
