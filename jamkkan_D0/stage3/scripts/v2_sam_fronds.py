# SAM 2.1 per-frond pieces (palm right, left tree, left pots). Saves all 3 candidates per prompt for review
import os,sys,numpy as np,cv2,torch,json
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
torch.set_num_threads(max(1,os.cpu_count()-2))
model=build_sam2('configs/sam2.1/sam2.1_hiera_l.yaml','C:/Users/JAEHYUN/video-tools/sam2/checkpoints/sam2.1_hiera_large.pt',device='cpu')
pred=SAM2ImagePredictor(model)
img=cv2.cvtColor(cv2.imread('plate_2640x960.png'),cv2.COLOR_BGR2RGB); pred.set_image(img)
P=json.load(open(sys.argv[1],encoding='utf8'))
out={}
for k,v in P.items():
    pos=v['pos']; neg=v.get('neg',[]); box=v.get('box')
    m,s,_=pred.predict(point_coords=np.array(pos+neg,np.float32),point_labels=np.array([1]*len(pos)+[0]*len(neg),np.int32),
        box=None if box is None else np.array(box,np.float32),multimask_output=True)
    out[k]=m.astype(bool); print(k,[round(float(x),3) for x in s],[int(x.sum()) for x in m])
np.savez_compressed(sys.argv[2],**out)
