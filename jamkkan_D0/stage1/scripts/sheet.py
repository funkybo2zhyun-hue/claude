import sys,os,numpy as np,cv2,json
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from bulbs_list import B
S=sys.argv[1]; ids=[int(x) for x in sys.argv[3].split(',')]; out=sys.argv[2]
p8=cv2.imread('plate_2640x960.png'); M=np.load(S+'/bulbmasks.npy')
tiles=[]
for i in ids:
    cx,cy,sz,st=B[i]; r=50 if sz=='L' else 30 if sz=='M' else 16
    y0,y1,x0,x1=cy-r-10,cy+r-10+ (10 if sz!='L' else 0),cx-r,cx+r
    c=cv2.convertScaleAbs(p8[y0:y1,x0:x1],alpha=1.5,beta=8); m=M[i][y0:y1,x0:x1].astype(np.uint8)
    s=200/(x1-x0); c=cv2.resize(c,None,fx=s,fy=s,interpolation=cv2.INTER_NEAREST); m=cv2.resize(m,(c.shape[1],c.shape[0]),interpolation=cv2.INTER_NEAREST)
    cnt,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); cv2.drawContours(c,cnt,-1,(0,255,0),1)
    c=cv2.resize(c,(200,200)); cv2.putText(c,'%d %s'%(i,st[:4]),(2,12),cv2.FONT_HERSHEY_SIMPLEX,0.4,(0,255,255),1); tiles.append(c)
while len(tiles)%6: tiles.append(np.zeros_like(tiles[0]))
cv2.imwrite(S+'/'+out,np.vstack([np.hstack(tiles[j:j+6]) for j in range(0,len(tiles),6)]))
