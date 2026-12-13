import sys,cv2,numpy as np,torch,os
sys.path.insert(0,os.path.expanduser('~/video-tools/sam2/src'))
from sam2.build_sam import build_sam2; from sam2.sam2_image_predictor import SAM2ImagePredictor
I=cv2.imdecode(np.fromfile('tmp/plate.png',np.uint8),1)[...,::-1]; H,W=I.shape[:2]
ck=os.path.expanduser('~/video-tools/sam2/checkpoints/sam2.1_hiera_large.pt')
P=SAM2ImagePredictor(build_sam2('configs/sam2.1/sam2.1_hiera_l.yaml',ck,device='cuda'))
# name: crop, positive pts, negative pts, box
Q={
 'maro':((1560,460,1700,620),[(1625,530),(1615,580),(1640,500),(1630,560)],[(1690,560),(1660,600),(1580,480),(1600,600),(1600,500)],None),
 'b1':((1380,600,1500,780),[(1450,650),(1440,690),(1470,680),(1460,720),(1450,740)],[(1415,650),(1490,650),(1440,770),(1400,700)],None),
 'b2':((1480,620,1580,760),[(1520,670),(1545,680),(1545,710),(1515,690)],[(1490,700),(1570,700),(1520,640),(1520,735)],None),
 'b0':((1370,630,1430,720),[(1400,665),(1400,690)],[(1420,680),(1380,700)],None),
 'spike':((1700,650,1880,730),[(1745,700),(1790,695),(1830,700),(1770,705)],[(1790,722),(1710,680),(1860,690)],None),
 'lidp':((2080,680,2140,800),[(2107,740),(2105,760)],[(2090,700),(2130,740)],None),
}
V=[]
for n,((x0,y0,x1,y1),pos,neg,box) in Q.items():
    c=I[y0:y1,x0:x1]; s=max(1,1024/max(c.shape[:2])); C=cv2.resize(c,None,fx=s,fy=s,interpolation=3)
    P.set_image(C); pt=(np.array(pos+neg,float)-[x0,y0])*s; lb=np.r_[np.ones(len(pos)),np.zeros(len(neg))]
    b=None if box is None else (np.array(box,float)-[x0,y0,x0,y0])*s
    with torch.autocast('cuda',torch.float16):
        m,sc,lg=P.predict(pt,lb,box=b,multimask_output=False); 
        for _ in range(2): m,sc,lg=P.predict(pt,lb,box=b,mask_input=lg[:1],multimask_output=False,return_logits=True)
    m=cv2.resize(m[0].astype(np.float32),(x1-x0,y1-y0),interpolation=cv2.INTER_AREA); a=np.clip(m/3+.5,0,1)
    F=np.zeros((H,W),np.float32); F[y0:y1,x0:x1]=a; cv2.imwrite(f'keep/m_{n}.png',(F*255).astype(np.uint8)); print(n,sc,(a>.5).sum())
    v=np.clip(c*1.3+10,0,255); v=v*(1-.45*a[...,None])+a[...,None]*.45*np.array([0,255,120]); v=cv2.resize(v.astype(np.uint8),(int((x1-x0)*420/(y1-y0)),420),interpolation=3); cv2.putText(v,n,(8,24),0,.8,(255,255,0),2); V.append(v[...,::-1])
rows=[];r=[];w=0
for v in V:
    if w+v.shape[1]>1900: rows.append(np.hstack(r)); r=[];w=0
    r.append(v);w+=v.shape[1]
rows.append(np.hstack(r)); mw=max(r.shape[1] for r in rows); cv2.imwrite('tmp/sam.png',np.vstack([np.pad(r,((0,0),(0,mw-r.shape[1]),(0,0))) for r in rows]))
