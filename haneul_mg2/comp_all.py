# usage: python comp_all.py CLOUD_DIR OUT_DIR [workers]
import sys, os, numpy as np
from multiprocessing import Pool
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
CD, OD = sys.argv[1], sys.argv[2]; NW = int(sys.argv[3]) if len(sys.argv) > 3 else 4
NF = 360
def job(f):
    import comp2
    o = os.path.join(OD, 'f_%04d.png' % f)
    if os.path.exists(o): return f
    cl = np.array(Image.open(os.path.join(CD, 'cl_%04d.png' % f)).convert('RGBA').resize((comp2.W, comp2.H), Image.BICUBIC))
    img = comp2.frame(f / NF, cl)
    Image.fromarray((img * 255 + 0.5).astype(np.uint8)).save(o)
    return f
if __name__ == '__main__':
    os.makedirs(OD, exist_ok=True)
    with Pool(NW) as p:
        for f in p.imap_unordered(job, range(NF)):
            if f % 30 == 0: print('comp', f, flush=True)
    # QC: adjacent diff at 660x240 incl. seam 359->0
    sm = [np.asarray(Image.open(os.path.join(OD, 'f_%04d.png' % f)).resize((660, 240)), np.float32) for f in range(NF)]
    d = [float(np.abs(sm[(i + 1) % NF] - sm[i]).mean()) for i in range(NF)]
    med = float(np.median(d))
    over = [i for i, v in enumerate(d) if v > 2 * med]
    print('QC median %.3f max %.2fx at %d seam(359->0) %.2fx over2x %s' % (med, max(d) / med, int(np.argmax(d)), d[NF - 1] / med, over))
