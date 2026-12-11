# SAM 2.1 masks for the moving props of v02: plants (one mask each), water tanks, AC unit
import os,numpy as np,cv2,torch
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
torch.set_num_threads(max(1,os.cpu_count()-2))
model=build_sam2('configs/sam2.1/sam2.1_hiera_l.yaml','C:/Users/JAEHYUN/video-tools/sam2/checkpoints/sam2.1_hiera_large.pt',device='cpu')
pred=SAM2ImagePredictor(model)
img=cv2.cvtColor(cv2.imread('plate_2640x960.png'),cv2.COLOR_BGR2RGB); pred.set_image(img)
ITEMS={ # name: (pos points, neg points, box)
 'tree_left':([[90,480],[40,600],[160,560],[60,440]],[[75,700],[300,700]],[0,400,215,780]),
 'palm_right':([[2470,430],[2560,470],[2430,520],[2600,560]],[[2350,700],[2560,860]],[2380,350,2640,820]),
 'tree_mid':([[1025,615],[1045,640]],[[1000,760]],[985,585,1075,700]),
 'palm_pot':([[1065,715]],[[1100,800]],[1030,670,1100,760]),
 'bush_mid':([[1385,705]],[[1385,775]],[1330,675,1440,760]),
 'plant_l1':([[300,690]],[[300,800]],[255,640,365,770]),
 'plant_l2':([[235,720]],[[230,840]],[195,670,285,800]),
 'plant_l3':([[470,690]],[[470,760]],[430,640,530,740]),
 'plant_l4':([[800,705]],[[800,770]],[760,660,850,750]),
 'plant_r1':([[2080,740]],[[2080,800]],[2040,690,2120,800]),
 'plant_r2':([[2450,700],[2560,640]],[[2440,860]],[2370,560,2640,900]),
 'tank_r1':([[2185,740]],[[2185,860]],[2115,635,2260,840]),
 'tank_r2':([[2355,700]],[[2355,880]],[2300,585,2415,850]),
 'tank_l':([[495,515]],[[495,600]],[440,465,545,565]),
 'ac_unit':([[1860,725]],[[1860,800]],[1795,685,1925,775]),
}
out={}
for k,(pos,neg,box) in ITEMS.items():
    m,s,_=pred.predict(point_coords=np.array(pos+neg,np.float32),point_labels=np.array([1]*len(pos)+[0]*len(neg),np.int32),box=np.array(box,np.float32),multimask_output=True)
    j=int(np.argmax(s)); out[k]=m[j].astype(bool); print(k,[round(float(x),3) for x in s],'pick',j,int(out[k].sum()))
np.savez_compressed('stage3/sam_props.npz',**out)
ov=cv2.imread('plate_2640x960.png'); rng=np.random.default_rng(3)
for k,m in out.items():
    c=rng.integers(60,255,3); ov[m]=(0.45*ov[m]+0.55*c).astype(np.uint8)
    ys,xs=np.nonzero(m)
    if len(xs): cv2.putText(ov,k,(int(xs.min()),int(ys.min())-3),cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,255,255),2)
cv2.imwrite('stage3/sam_props_overlay.jpg',ov,[cv2.IMWRITE_JPEG_QUALITY,88])
