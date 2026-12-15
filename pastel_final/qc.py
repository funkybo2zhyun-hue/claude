# full-frame QC of the lossless master parts: frame count, seam, consecutive-frame change profile (jump frames)
import subprocess,numpy as np,sys,glob
d,out=sys.argv[1],sys.argv[2]; W,H=2640,960
parts=sorted(glob.glob(d+'/part_*.mkv'))
prev=None; first=None; n=0; diffs=[]; static_mask=None
for p in parts:
    pr=subprocess.Popen(['ffmpeg','-loglevel','error','-i',p,'-f','rawvideo','-pix_fmt','rgb24','-'],stdout=subprocess.PIPE)
    while True:
        b=pr.stdout.read(W*H*3)
        if len(b)<W*H*3: break
        f=np.frombuffer(b,np.uint8).reshape(H,W,3)
        if first is None: first=f.copy(); chg=np.zeros((H,W),bool)
        if prev is not None:
            dd=np.abs(f.astype(np.int16)-prev).max(2); chg|=dd>0
            diffs.append((int((dd>0).sum()),float(dd.astype(np.float64).sum())))
        prev=f.astype(np.int16); n+=1
dd=np.abs(first.astype(np.int16)-prev).max(2); seam=(int((dd>0).sum()),float(dd.astype(np.float64).sum()))
px=np.array([x[0] for x in diffs]); mn=np.array([x[1] for x in diffs])
med=np.median(px[px>0]) if (px>0).any() else 0
print('frames',n)
print('seam (last->first): changed px',seam[0],' typical frame step: median changed px',int(med),' max',int(px.max()))
print('seam step vs max normal step:', 'OK' if seam[0]<=px.max() else 'CHECK')
# jump frames: a step much larger than its neighbours (x4 and >5000 px)
# jump = a step whose total change (sum of |diff|) is far above both neighbours and visible (>3e5)
jumps=[(i+1,int(mn[i])) for i in range(1,len(mn)-1) if mn[i]>4*max(mn[i-1],mn[i+1],1) and mn[i]>3e5]
print('jump frames (isolated spikes, total |diff| >4x neighbours):',jumps[:20],' max step total |diff| %.0f'%mn.max())
print('pixels that ever change: %.2f%% of frame (everything else is identical in all %d frames)'%(100*chg.mean(),n))

