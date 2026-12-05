# 누구없소 업스케일 v3: v2 위에 "잠깐 나타났다 사라지는 줄무늬 얼룩"(x4plus 환각)을 원본으로 덮음
# usage: python tguard_v3.py ORIG.mp4 V2.mov OUT_DIR  -> OUT_DIR/%04d.png  (3840x1646)
import sys,os,subprocess,numpy as np,cv2
from collections import deque
W,H=3840,1646;R=8  # window +-4 frames
def frames(path,vf):
    p=subprocess.Popen(['ffmpeg','-v','error','-i',path,'-fps_mode','passthrough','-vf',vf,'-pix_fmt','bgr24','-f','rawvideo','-'],stdout=subprocess.PIPE,bufsize=W*H*6)
    while True:
        b=p.stdout.read(W*H*3)
        if len(b)<W*H*3: break
        yield np.frombuffer(b,np.uint8).reshape(H,W,3)
def small(g): return cv2.resize(g,(W//8,H//8),interpolation=cv2.INTER_AREA).astype(np.float32)
def fix(O,U,medO,medU,gO,gU):
    # transient deviation of U not explained by the original, measured at 1/4 res
    tu=np.abs(gU-medU);to=np.abs(gO-medO)
    t=cv2.GaussianBlur(np.clip(tu-to-1.0,0,None),(0,0),1)
    m=np.clip((t-0.6)/2.0,0,1)
    m=cv2.dilate(m,np.ones((5,5)));m=cv2.GaussianBlur(m,(0,0),2)
    m=cv2.resize(m,(W,H),interpolation=cv2.INTER_LINEAR)[...,None]
    out=U.astype(np.float32)*(1-m)+O.astype(np.float32)*m
    return np.clip(out+0.5,0,255).astype(np.uint8),float((m>0.5).mean())
PATCH=None  # optional static patch: (cx,cy,rx,ry) in 3840x1646 px, replaced by original
def patchmask():
    m=np.zeros((H,W),np.float32)
    if PATCH:
        cx,cy,rx,ry=PATCH;cv2.ellipse(m,(cx,cy),(rx,ry),0,0,360,1.0,-1);m=cv2.GaussianBlur(m,(0,0),max(rx,ry)/3)
    return m[...,None]
def write(path,img):
    ok,buf=cv2.imencode('.png',img,[cv2.IMWRITE_PNG_COMPRESSION,1]);buf.tofile(path)
if __name__=='__main__':
    orig,up,out=sys.argv[1:4];os.makedirs(out,exist_ok=True)
    if os.environ.get('PATCH'): PATCH=tuple(int(v) for v in os.environ['PATCH'].split(','))
    PM=patchmask()
    only=set(int(x) for x in sys.argv[4].split(',')) if len(sys.argv)>4 else None
    it=zip(frames(orig,f'scale={W}:{H}:flags=lanczos'),frames(up,'null'))
    buf=[]  # (index, O, U, gO, gU)
    nxt=0;written=0;ended=False
    def load():
        global nxt
        try:o,u=next(it)
        except StopIteration:return False
        buf.append((nxt,o,u,small(cv2.cvtColor(o,cv2.COLOR_BGR2GRAY)),small(cv2.cvtColor(u,cv2.COLOR_BGR2GRAY))));nxt+=1;return True
    cur=0
    while True:
        while not ended and nxt<=cur+R:
            if not load(): ended=True
        if not any(b[0]==cur for b in buf): break
        win=[b for b in buf if abs(b[0]-cur)<=R]
        c=[b for b in buf if b[0]==cur][0]
        if only is None or (cur+1) in only:
            mo=np.median(np.stack([b[3] for b in win]),0);mu=np.median(np.stack([b[4] for b in win]),0)
            img,frac=fix(c[1],c[2],mo,mu,c[3],c[4])
            if PATCH: img=np.clip(img.astype(np.float32)*(1-PM)+c[1].astype(np.float32)*PM+0.5,0,255).astype(np.uint8)
            if not os.environ.get('NOWRITE'): write(os.path.join(out,f'{cur+1:04d}.png'),img);written+=1
            if frac>0.0005: print('frame',cur+1,'fixed frac %.4f'%frac,flush=True)
        buf=[b for b in buf if b[0]>=cur-R+1];cur+=1
    print('done',cur,'written',written)
