# Palette per LED scene: k-means (k=6) on LED-box pixels of full PNGs; top 5 by share, plus mean luma / saturation.
import cv2, sys, glob, numpy as np
scenes={
 'A 배 띄워라 수묵산수+홍매':[(1400,(0,80,1920,460)),(1950,(0,200,1920,700))],
 'B 쓰리랑 수채 백합':[(2117,(0,40,1920,600)),(2390,(0,0,1920,560))],
 'C 강원도아리랑 적색 동백':[(3350,(0,120,1920,560)),(3870,(0,60,1920,400))],
 'D 뱃노래 색동 조각보+물결':[(4800,(0,0,1920,560)),(5500,(0,40,1920,560))],
 'E 아리랑 분홍 동백':[(7100,(0,0,1920,560)),(7750,(0,0,1680,480))],
}
d=sys.argv[1]
for name,items in scenes.items():
    px=[]
    for f,(x0,y0,x1,y1) in items:
        p=glob.glob(f'{d}/frame_{f:05d}_*.png')[0]; im=cv2.imread(p)[y0:y1,x0:x1]
        px.append(cv2.resize(im,None,fx=0.25,fy=0.25,interpolation=cv2.INTER_AREA).reshape(-1,3))
    X=np.float32(np.vstack(px))
    _,lab,cen=cv2.kmeans(X,6,None,(cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_MAX_ITER,50,0.5),5,cv2.KMEANS_PP_CENTERS)
    cnt=np.bincount(lab.ravel(),minlength=6); o=np.argsort(-cnt)[:5]
    hexs=[f"#{int(cen[k][2]):02X}{int(cen[k][1]):02X}{int(cen[k][0]):02X} {cnt[k]/cnt.sum()*100:.0f}%" for k in o]
    hsv=cv2.cvtColor(X.reshape(-1,1,3).astype(np.uint8),cv2.COLOR_BGR2HSV).reshape(-1,3)
    y=cv2.cvtColor(X.reshape(-1,1,3).astype(np.uint8),cv2.COLOR_BGR2GRAY).ravel()
    print(f"{name} | {' / '.join(hexs)} | luma {y.mean():.0f} | sat {hsv[:,1].mean():.0f}")
