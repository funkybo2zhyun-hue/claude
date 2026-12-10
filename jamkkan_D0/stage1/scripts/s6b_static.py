import numpy as np,cv2,torch,os
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
torch.set_num_threads(max(1,os.cpu_count()-2))
model=build_sam2('configs/sam2.1/sam2.1_hiera_l.yaml','C:/Users/JAEHYUN/video-tools/sam2/checkpoints/sam2.1_hiera_large.pt',device='cpu')
pred=SAM2ImagePredictor(model); p8=cv2.imread('plate_2640x960.png'); pred.set_image(cv2.cvtColor(p8,cv2.COLOR_BGR2RGB))
H,W=p8.shape[:2]
bh=np.load('masks/bh.npy'); th=np.load('masks/th.npy'); ridge=(bh>0.022)|(th>0.045)
B=cv2.imread('masks/bulbs_all.png',0)>0; Sm=cv2.imread('masks/strings_all.png',0)>0
items={'pole_left':([55,20,92,960],'thin'),'antenna1_rod':([685,325,990,347],'thin'),'mast_733':([720,330,748,660],'thin'),
 'mast_875':([866,370,887,660],'thin'),'antenna2':([1678,352,1832,428],'thin'),'mast_1750':([1740,360,1762,640],'thin'),
 'pole_1905':([1893,375,1932,660],'thin'),'dish_1':([1585,500,1700,612],'solid'),'antenna3':([2198,442,2428,487],'thin'),
 'mast_2290':([2281,450,2302,620],'thin'),'dish_2':([2272,512,2398,618],'solid'),'pole_right':([2576,20,2614,960],'thin')}
allm=np.zeros((H,W),bool); rec={}
for k,(bx,kind) in items.items():
    m,s,_=pred.predict(box=np.array(bx,np.float32),multimask_output=True)
    ba=(bx[2]-bx[0])*(bx[3]-bx[1]); order=np.argsort(s)[::-1]
    j=next((j for j in order if m[j].sum()<0.7*ba),order[0]); mm=m[j].astype(bool)
    mm[:bx[1]]=0;mm[bx[3]:]=0;mm[:,:bx[0]]=0;mm[:,bx[2]:]=0
    if kind=='thin':
        near=cv2.dilate(mm.astype(np.uint8),np.ones((7,7),np.uint8))>0
        box=np.zeros_like(mm); box[bx[1]:bx[3],bx[0]:bx[2]]=True
        mm=(near&ridge)|(cv2.erode(mm.astype(np.uint8),np.ones((7,7),np.uint8))>0)
    mm&=~(cv2.dilate(B.astype(np.uint8),np.ones((5,5),np.uint8))>0)
    n,l,st,_=cv2.connectedComponentsWithStats(mm.astype(np.uint8),8); keep=np.zeros(n,bool); keep[1:]=st[1:,4]>=12; mm=keep[l]
    mm=cv2.dilate(mm.astype(np.uint8),np.ones((3,3),np.uint8))>0
    allm|=mm; rec[k]=mm; print(k,s[j],int(mm.sum()))
cv2.imwrite('masks/static_thin_objects.png',(allm*255).astype(np.uint8))
np.savez_compressed('masks/_static_items.npz',**rec)
