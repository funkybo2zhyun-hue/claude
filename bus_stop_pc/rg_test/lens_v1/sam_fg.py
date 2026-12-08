# SAM2.1 large: foreground (in-focus) objects of H5 at plate res 1808x656, box + point prompts
import sys, json, numpy as np, cv2, torch
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
plate, out = sys.argv[1], sys.argv[2]
im = cv2.imdecode(np.fromfile(plate, np.uint8), 1)[:, :, ::-1].copy()
m = build_sam2('configs/sam2.1/sam2.1_hiera_l.yaml', 'C:/Users/JAEHYUN/video-tools/sam2/checkpoints/sam2.1_hiera_large.pt', device='cuda')
Pr = SAM2ImagePredictor(m)
SPEC = json.load(open(sys.argv[3], encoding='utf-8'))
res = {}
with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
    Pr.set_image(im)
    for name, d in SPEC.items():
        kw = {}
        if 'box' in d: kw['box'] = np.array(d['box'], np.float32)
        if 'pos' in d:
            pts = d['pos'] + d.get('neg', []); kw['point_coords'] = np.array(pts, np.float32)
            kw['point_labels'] = np.array([1]*len(d['pos']) + [0]*len(d.get('neg', [])), np.int32)
        ms, sc, lg = Pr.predict(multimask_output=d.get('multi', False), return_logits=True, **kw)
        k = int(np.argmax(sc)) if d.get('pick') is None else d['pick']
        res[name] = (1/(1+np.exp(-ms[k].astype(np.float32)))).astype(np.float16)   # soft prob
        print(name, [round(float(s), 3) for s in sc], 'px', int((ms[k] > 0).sum()), flush=True)
np.savez_compressed(out, **res)
