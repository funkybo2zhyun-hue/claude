import numpy as np,cv2,torch,os,sys
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
torch.set_num_threads(max(1,os.cpu_count()-2))
model=build_sam2('configs/sam2.1/sam2.1_hiera_l.yaml','C:/Users/JAEHYUN/video-tools/sam2/checkpoints/sam2.1_hiera_large.pt',device='cpu')
pred=SAM2ImagePredictor(model); pred.set_image(cv2.cvtColor(cv2.imread('plate_2640x960.png'),cv2.COLOR_BGR2RGB))
fix={17:([[616,410],[617,392]],[1,1],[602,382,630,424]),
     18:([[637,451],[637,438]],[1,1],[627,430,648,464]),
     42:([[1976,420],[1975,408]],[1,1],[1966,398,1987,437]),
     19:([[698,442]],[1],[688,426,708,455])}
out={}
for i,(pt,lb,bx) in fix.items():
    m,s,_=pred.predict(point_coords=np.array(pt,np.float32),point_labels=np.array(lb,np.int32),box=np.array(bx,np.float32),multimask_output=True)
    ba=(bx[2]-bx[0])*(bx[3]-bx[1])
    order=np.argsort(s)[::-1]; k=next((k for k in order if 15<m[k].sum()<0.8*ba),order[0])
    mm=m[k].astype(bool); mm[:bx[1]]=0;mm[bx[3]:]=0;mm[:,:bx[0]]=0;mm[:,bx[2]:]=0
    out[i]=mm; print(i,s,k,mm.sum())
np.savez('masks/_sam_fix.npz',**{str(k):v for k,v in out.items()})
