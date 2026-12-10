import sys,os,numpy as np,cv2,torch,json
sys.path.insert(0,os.path.dirname(__file__))
from bulbs_list import B
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
torch.set_num_threads(max(1,os.cpu_count()-2))
ck='C:/Users/JAEHYUN/video-tools/sam2/checkpoints/sam2.1_hiera_large.pt'
model=build_sam2('configs/sam2.1/sam2.1_hiera_l.yaml',ck,device='cpu')
pred=SAM2ImagePredictor(model)
img=cv2.cvtColor(cv2.imread('plate_2640x960.png'),cv2.COLOR_BGR2RGB)
pred.set_image(img)
out={}
def run(points,labels,box,multi=True):
    m,s,_=pred.predict(point_coords=np.array(points,np.float32) if points else None,
        point_labels=np.array(labels,np.int32) if labels else None,
        box=np.array(box,np.float32) if box is not None else None,multimask_output=multi)
    return m,s
res=[]
for i,(cx,cy,sz,st) in enumerate(B):
    if sz=='T': res.append(None); continue
    if sz=='L': bx=[cx-30,cy-62,cx+30,cy+36]
    else: bx=[cx-19,cy-34,cx+19,cy+20]
    m,s=run([[cx,cy]],[1],bx)
    res.append((m.astype(bool),s,bx))
np.save('masks/_sam_bulbs_raw.npy',np.array([r[0] if r else np.zeros((3,960,2640),bool) for r in res]))
json.dump([[float(x) for x in r[1]] if r else None for r in res],open('masks/_sam_bulbs_scores.json','w'))
# sky
pos=[[300,30],[1300,40],[2300,30],[1500,400],[800,560],[1800,470],[2000,200],[600,250],[100,300],[2550,250],[1250,600]]
neg=[[500,650],[1500,700],[2200,640],[900,800],[2500,700],[100,700]]
m,s=run(pos+neg,[1]*len(pos)+[0]*len(neg),None)
np.save('masks/_sam_sky_raw.npy',m.astype(bool)); print('sky',s)
tw=[]
for bx in ([2050,505,2115,705],[2115,490,2215,705],[2215,495,2335,705],[2375,480,2460,690]):
    cx=(bx[0]+bx[2])//2; cy=(bx[1]+bx[3])//2
    m,s=run(None,None,bx,multi=False); tw.append(m[0].astype(bool)); print('tower',s)
np.save('masks/_sam_towers_raw.npy',np.array(tw))
print('done')
