import cv2,numpy as np,json,sys
S=sys.argv[1]
p8=cv2.imread('plate_2640x960.png')
p=p8.astype(np.float32)/255
y=0.2126*p[:,:,2]+0.7152*p[:,:,1]+0.0722*p[:,:,0]
m=((y>0.72)).astype(np.uint8); m[590:]=0
m=cv2.morphologyEx(m,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))
n,l,st,c=cv2.connectedComponentsWithStats(m,8)
cands=[]
for i in range(1,n):
    if st[i][4]<8: continue
    x,yy,w,h,a=st[i]
    cands.append(dict(cx=float(c[i][0]),cy=float(c[i][1]),bbox=[int(x),int(yy),int(w),int(h)],area=int(a)))
print(len(cands))
for k,cd in enumerate(cands): print(k,round(cd['cx']),round(cd['cy']),cd['bbox'],cd['area'])
json.dump(cands,open(S+'/cands.json','w'))
v=cv2.convertScaleAbs(p8,alpha=1.5,beta=8)
for k,cd in enumerate(cands):
    x,yy,w,h=cd['bbox']
    cv2.rectangle(v,(x-3,yy-3),(x+w+3,yy+h+3),(0,255,0),1)
    cv2.putText(v,str(k),(x+w+4,yy+8),cv2.FONT_HERSHEY_SIMPLEX,0.45,(0,255,255),1)
for i in range(4): cv2.imwrite(S+'/a%d.jpg'%i,v[100:620,i*660:(i+1)*660])
