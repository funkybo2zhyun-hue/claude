# qc.py master.mkv scene QCDIR [h264.mp4] : every-frame QC of a finished loop.
# - frame count, every consecutive step (mean abs diff), spikes (>2.5x local median), loop wrap (last->first) vs median step
# - comparison with cloud reference stats (ref.json) for frames 0/488/976/1464
# - 100% crop sheets around the seam and at each quarter, written as PNG for viewing
import sys, os, json, subprocess, numpy as np, cv2
m,sc,qd=sys.argv[1],sys.argv[2],sys.argv[3]; h264=sys.argv[4] if len(sys.argv)>4 else None
FF=os.environ.get('FFMPEG','ffmpeg'); W,H=2640,960; n=W*H*3
ref=json.load(open('ref.json'))[sc]
def frames(f):
    p=subprocess.Popen([FF,'-v','error','-i',f,'-f','rawvideo','-pix_fmt','rgb24','-'],stdout=subprocess.PIPE)
    while True:
        b=p.stdout.read(n)
        if len(b)<n: break
        yield np.frombuffer(b,np.uint8).reshape(H,W,3)
def stats(f): return [float(x) for x in f.reshape(-1,3).mean(0)]+[float(f[::8,::8].astype(np.float32).std())]
keep={0,1,486,487,488,489,976,1464,1950,1951}
first=prev=None; st=[]; refd={}; saved={}
for i,f in enumerate(frames(m)):
    if first is None: first=f
    else: st.append(float(np.abs(f.astype(np.int16)-prev).mean()))
    if str(i) in ref: refd[i]=max(abs(a-b) for a,b in zip(stats(f),ref[str(i)]))
    if i in keep: saved[i]=f.copy()
    prev=f
st=np.array(st); wrap=float(np.abs(prev.astype(np.int16)-first).mean()); med=max(float(np.median(st)),1e-3)
loc=np.array([np.median(st[max(0,k-15):k+16]) for k in range(len(st))]); sp=np.where(st>2.5*loc+0.05)[0]
res=dict(scene=sc,frames=len(st)+1,median_step=round(med,3),max_step=round(float(st.max()),3),max_at=int(st.argmax()),
         wrap=round(wrap,3),wrap_ratio=round(wrap/med,2),spikes=[int(x) for x in sp[:20]],n_spikes=int(len(sp)),
         ref_maxdiff={k:round(v,3) for k,v in refd.items()})
if h264:
    s2=[];a=None;b0=None
    for f in frames(h264):
        if a is None: b0=f
        else: s2.append(float(np.abs(f.astype(np.int16)-a).mean()))
        a=f
    res['h264_frames']=len(s2)+1; res['h264_wrap_ratio']=round(float(np.abs(a.astype(np.int16)-b0).mean())/max(float(np.median(s2)),1e-3),2)
# sheets: seam (1950,1951 | 0,1) and mid (486-489), full frame halved + 100% crops of 4 regions
crops=[(0,0),(1000,0),(1500,400),(1980,200)]
for name,ids in (('seam',[1950,1951,0,1]),('mid',[486,487,488,489])):
    rows=[np.hstack([cv2.resize(saved[i],(660,240),interpolation=cv2.INTER_AREA) for i in ids])]
    for x,y in crops: rows.append(np.hstack([saved[i][y:y+240,x:x+660] for i in ids]))
    cv2.imencode('.png',np.vstack(rows)[...,::-1])[1].tofile(os.path.join(qd,f'{sc}_{name}_100pct.png'))
json.dump(res,open(os.path.join(qd,f'{sc}_qc.json'),'w'),indent=1)
ok=res['frames']==1952 and res['wrap_ratio']<2.5 and res['n_spikes']==0 and all(v<1.0 for v in refd.values())
print('QC',sc,'PASS' if ok else 'CHECK',json.dumps(res))
