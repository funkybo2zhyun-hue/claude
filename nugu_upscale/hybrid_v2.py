# 누구없소 업스케일 v2: x4plus 결과(U)에 원본(O, lanczos 3840)의 별·촛불 빛갈래·달 표면 디테일을 되살림
# usage: python hybrid_v2.py ORIG.mp4 UPSCALED_v1.mov OUT_DIR   -> OUT_DIR/%04d.png (3840x1646)
import sys,os,subprocess,numpy as np,cv2
W,H=3840,1646
def hybrid(O,U):
    Of=O.astype(np.float32);Uf=U.astype(np.float32)
    Lo=cv2.cvtColor(O,cv2.COLOR_BGR2GRAY).astype(np.float32)
    bg=cv2.morphologyEx(Lo,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(15,15)))
    th=Lo-bg
    dark=(cv2.blur(Lo,(61,61))<45).astype(np.float32)
    star=np.clip((th-5)/12,0,1)*dark
    star=cv2.GaussianBlur(cv2.dilate(star,np.ones((5,5))),(0,0),2.0)
    star=np.clip(star*1.5,0,1)[...,None]
    out=Uf*(1-star)+np.maximum(Of,Uf)*star
    b,g,r=O[...,0].astype(np.float32),O[...,1].astype(np.float32),O[...,2].astype(np.float32)
    warm=np.clip((r-b-25)/40,0,1)*np.clip((Lo-90)/60,0,1)
    warm=cv2.GaussianBlur(cv2.dilate(warm,np.ones((9,9))),(0,0),6)[...,None]
    out=out*(1-warm)+np.maximum(out,Of)*warm
    moon=np.clip((Lo-170)/40,0,1)*np.clip((b-r)/30,0,1)
    moon=cv2.GaussianBlur(cv2.erode(moon,np.ones((7,7))),(0,0),5)[...,None]
    hpO=Of-cv2.GaussianBlur(Of,(0,0),3);hpU=Uf-cv2.GaussianBlur(Uf,(0,0),3)
    out=out+moon*0.7*(hpO-hpU)
    return np.clip(out+0.5,0,255).astype(np.uint8)
def frames(path,vf):
    p=subprocess.Popen(['ffmpeg','-v','error','-i',path,'-fps_mode','passthrough','-vf',vf,'-pix_fmt','bgr24','-f','rawvideo','-'],stdout=subprocess.PIPE,bufsize=W*H*3*2)
    while True:
        b=p.stdout.read(W*H*3)
        if len(b)<W*H*3: break
        yield np.frombuffer(b,np.uint8).reshape(H,W,3)
if __name__=='__main__':
    orig,up,out=sys.argv[1:4];os.makedirs(out,exist_ok=True);n=0
    for O,U in zip(frames(orig,f'scale={W}:{H}:flags=lanczos'),frames(up,'null')):
        n+=1;cv2.imwrite(os.path.join(out,f'{n:04d}.png'),hybrid(O,U),[cv2.IMWRITE_PNG_COMPRESSION,1])
        if n%50==0: print(n,flush=True)
    print('done',n)
