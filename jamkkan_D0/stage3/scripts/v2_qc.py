# QC for loop v02: periodicity, motion curve, visibility at 440x160, bulb crops, stills
import numpy as np,cv2,glob,json,subprocess,sys,os
os.makedirs('stage3/qc',exist_ok=True)
T=2185
parts=sorted(glob.glob('stage3/part_*.mkv.qc.npz'))
mad=np.concatenate([np.load(p)['mad'] for p in parts]); th=np.concatenate([np.load(p)['thumbs'] for p in parts])
assert len(mad)==T and len(th)==T, (len(mad),len(th))
res={}
# 1 periodicity: render(T) with the modulo removed vs frame 0
import sys; sys.path.insert(0,'scripts'); sys.argv=['x']; src=open('scripts/v2_render.py',encoding='utf8').read().replace("if __name__=='__main__':",'if False:').replace("    t=t%T\n","",1)
g={}; exec(src,g)
f0=g['render'](0).astype(int); fT=g['render'](T).astype(int)
res['frame0_vs_T_maxabs']=int(np.abs(f0-fT).max()); res['frame0_vs_T_mean']=float(np.abs(f0-fT).mean())
# wrap step (last -> first) vs typical step
fl=g['render'](T-1).astype(int); res['wrap_step_mad']=float(np.abs(f0-fl).mean())
# 2 motion curve
res['mad_mean']=float(mad.mean()); res['mad_max']=float(mad.max()); res['mad_min']=float(mad.min())
res['mad_max_over_median']=float(mad.max()/np.median(mad))
d2=np.abs(np.diff(np.r_[mad,mad[0]])); res['mad_jump_max']=float(d2.max())
H_,W_=360,1200; img=np.full((H_,W_,3),255,np.uint8)
mx=max(mad.max(),res['wrap_step_mad'])*1.1
for x in range(W_-60):
    t=int(x*T/(W_-60)); y=int(H_-30-(mad[t]/mx)*(H_-60)); cv2.circle(img,(40+x,y),1,(40,40,40),-1)
for k in range(0,65,4):
    xx=40+int(k*(T/64)*(W_-60)/T); cv2.line(img,(xx,H_-30),(xx,H_-24),(0,0,200),1)
cv2.putText(img,'per-frame mean abs diff (0-255), loop T=2185 @60fps; red ticks = bar starts; wrap step %.3f'%res['wrap_step_mad'],(40,20),cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,0,0),1)
cv2.imwrite('stage3/qc/02_motion_curve.png',img)
# 3 visibility at 440x160, 3 s apart (thumbs are RGB)
Y=lambda a:(a.astype(np.float32)@np.array([0.2126,0.7152,0.0722],np.float32))
for thr in (2,4,8):
    fr=np.array([float((np.abs(Y(th[t])-Y(th[(t+180)%T]))>=thr).mean()) for t in range(0,T,15)])
    res['vis_frac_ge%d'%thr]=dict(mean=float(fr.mean()),min=float(fr.min()),max=float(fr.max()))
json.dump(res,open('stage3/qc/qc_numbers.json','w'),indent=1)
print(json.dumps(res,indent=1))
