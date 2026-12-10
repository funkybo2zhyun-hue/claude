import sys,os,numpy as np,cv2,json
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from bulbs_list import B
S=sys.argv[1]
p8=cv2.imread('plate_2640x960.png'); p=p8.astype(np.float32)/255
Y=0.2126*p[:,:,2]+0.7152*p[:,:,1]+0.0722*p[:,:,0]
raw=np.load('masks/_sam_bulbs_raw.npy'); sc=json.load(open('masks/_sam_bulbs_scores.json'))
masks=[];info=[]
for i,(cx,cy,sz,st) in enumerate(B):
    M=np.zeros(Y.shape,bool)
    if sz=='T':
        r=9; y0,y1,x0,x1=cy-r,cy+r+1,cx-r,cx+r+1
        loc=Y[y0:y1,x0:x1]; bg=np.median(np.concatenate([loc[0],loc[-1],loc[:,0],loc[:,-1]]))
        if st=='lit':
            pk=loc.max(); mm=loc>bg+0.45*(pk-bg)
        else:
            col=p[y0:y1,x0:x1]; bgc=np.median(np.concatenate([col[0],col[-1],col[:,0],col[:,-1]]),axis=0)
            d=np.abs(col-bgc).sum(-1); mm=d>max(0.06,0.5*d.max())
        n,l,stt,c=cv2.connectedComponentsWithStats(mm.astype(np.uint8),8)
        k=l[r,r] if l[r,r]>0 else (1+np.argmax(stt[1:,4]) if n>1 else 0)
        mm=(l==k)&(k>0)
        mm=cv2.dilate(mm.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)
        M[y0:y1,x0:x1]=mm; pick=-1
    else:
        cand=raw[i]; s=sc[i]
        bx=[cx-30,cy-62,cx+30,cy+36] if sz=='L' else [cx-19,cy-34,cx+19,cy+20]
        ba=(bx[2]-bx[0])*(bx[3]-bx[1])
        best=None
        for k in np.argsort(s)[::-1]:
            a=cand[k].sum()
            if 20<a<0.75*ba and cand[k][cy,cx]: best=k;break
        if best is None: best=int(np.argmax(s))
        mm=cand[best].copy(); mm[:bx[1]]=0; mm[bx[3]:]=0; mm[:,:bx[0]]=0; mm[:,bx[2]:]=0
        n,l,stt,c=cv2.connectedComponentsWithStats(mm.astype(np.uint8),8)
        if n>2:
            k=l[cy,cx] if l[cy,cx]>0 else 1+np.argmax(stt[1:,4]); mm=l==k
        M=mm; pick=int(best)
    ys,xs=np.nonzero(M)
    masks.append(M)
    info.append(dict(i=i,cx=cx,cy=cy,sz=sz,state=st,pick=pick,area=int(M.sum()),bbox=[int(xs.min()),int(ys.min()),int(xs.max()),int(ys.max())] if len(xs) else None))
np.save(S+'/bulbmasks.npy',np.array(masks))
json.dump(info,open(S+'/bulbinfo.json','w'))
# contact sheet
tiles=[]
for i,(cx,cy,sz,st) in enumerate(B):
    r=48 if sz=='L' else 26 if sz=='M' else 14
    y0,y1,x0,x1=max(0,cy-r-20),cy+r,cx-r,cx+r
    c=cv2.convertScaleAbs(p8[y0:y1,x0:x1],alpha=1.5,beta=8)
    m=masks[i][y0:y1,x0:x1].astype(np.uint8)
    c=cv2.resize(c,(160,int(160*(y1-y0)/(x1-x0))),interpolation=cv2.INTER_NEAREST)
    m=cv2.resize(m,(c.shape[1],c.shape[0]),interpolation=cv2.INTER_NEAREST)
    cnt,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(c,cnt,-1,(0,255,0),1)
    c=cv2.copyMakeBorder(c,0,max(0,200-c.shape[0]),0,0,cv2.BORDER_CONSTANT)[:200]
    cv2.putText(c,'%d %s %s'%(i,st[:4],info[i]['area']),(2,12),cv2.FONT_HERSHEY_SIMPLEX,0.38,(0,255,255),1)
    tiles.append(c)
while len(tiles)%8: tiles.append(np.zeros_like(tiles[0]))
sheet=np.vstack([np.hstack(tiles[j:j+8]) for j in range(0,len(tiles),8)])
cv2.imwrite(S+'/bulbsheet.jpg',sheet)
