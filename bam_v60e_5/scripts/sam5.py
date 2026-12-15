import sys,cv2,numpy as np,torch,os
sys.path.insert(0,os.path.expanduser('~/video-tools/sam2/src'))
from sam2.build_sam import build_sam2; from sam2.sam2_image_predictor import SAM2ImagePredictor
I=cv2.imdecode(np.fromfile('tmp/plate.png',np.uint8),1)[...,::-1]; H,W=I.shape[:2]
ck=os.path.expanduser('~/video-tools/sam2/checkpoints/sam2.1_hiera_large.pt')
P=SAM2ImagePredictor(build_sam2('configs/sam2.1/sam2.1_hiera_l.yaml',ck,device='cuda'))
# name: crop, positive pts, negative pts, box
Q={
 'swag1':((40,300,560,560),[(200,465),(330,470),(400,478),(440,420),(455,370),(470,455),(485,420),(140,465),(300,455)],[(250,420),(300,510),(465,400),(475,520),(520,430),(440,445),(380,430),(60,430)],None),
 'swag2':((60,440,520,720),[(150,540),(200,575),(260,605),(320,635),(380,665),(420,672)],[(200,520),(150,600),(420,610),(420,700),(300,660),(85,600)],None),
 'cloth':((1560,330,1900,640),[(1800,420),(1760,480),(1700,530),(1640,590),(1720,470)],[(1640,500),(1860,400),(1800,520),(1720,590),(1650,440)],None),
 'plate':((1500,380,1740,620),[(1620,450),(1600,520),(1650,530)],[(1700,450),(1640,580),(1550,500)],(1567,430,1670,558)),
 'lamp0':((1880,400,2080,540),[(1985,450),(1990,480),(1960,460)],[(2040,470),(1930,490),(1900,440)],(1936,438,2014,498)),
 'lamp1':((1840,450,2020,580),[(1930,505),(1935,530),(1900,525)],[(1990,470),(1930,560),(1860,500)],(1883,492,1975,543)),
 'lamp2':((1790,500,1960,620),[(1880,545),(1880,570),(1850,565)],[(1940,540),(1880,590),(1810,540)],(1835,535,1918,578)),
 'lamp3':((1750,540,1900,640),[(1830,580),(1833,595),(1800,595)],[(1870,570),(1830,620),(1770,570)],(1791,568,1866,603)),
 'lamp4':((1720,560,1860,670),[(1795,610),(1790,625),(1770,625)],[(1830,590),(1790,650),(1750,590)],(1758,602,1825,636)),
 'green':((960,720,1240,880),[(1060,790),(1120,800),(1150,760),(1100,810),(1030,790)],[(1060,740),(1060,850),(1170,820),(1220,780)],None),
 'flap':((1100,740,1240,880),[(1180,810),(1190,830)],[(1150,800),(1120,790),(1215,800)],None),
 'flower':((480,720,570,800),[(520,755),(530,765)],[(550,740),(495,770)],None),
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
