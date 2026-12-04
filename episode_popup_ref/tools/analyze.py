import cv2, json, os, sys, numpy as np, csv
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
base=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
seg=sys.argv[1]; S=json.load(open(os.path.join(base,'tools','segments.json')))[seg]
W=os.path.join(base,'work',seg); O=os.path.join(base,'out',seg); os.makedirs(O,exist_ok=True)
F=np.load(os.path.join(W,'frames.npy')); N=len(F); f0=S['f0']
cap=cv2.VideoCapture(os.path.join(base,'src',S['vid']+'.mp4')); fps=cap.get(cv2.CAP_PROP_FPS)
R=np.load(os.path.join(W,'tracks.npy'),allow_pickle=True).item()
P=json.load(open(os.path.join(W,'points.json'),encoding='utf8'))
cfg=P.pop('_cfg',{}) if '_cfg' in P else {}
k720=720.0/F[0].shape[0]   # px -> 720p-equivalent px
G=[cv2.cvtColor(f,cv2.COLOR_BGR2GRAY) for f in F]
names=list(R.keys())
def L(n,i):
    r=R[n]; x,y=r['x'][i],r['y'][i]
    if np.isnan(x): return np.nan
    h=max(2,int(6/k720)); X,Y=int(x),int(y)
    p=G[i][max(0,Y-h):Y+h+1,max(0,X-h):X+h+1]
    return float(p.mean()) if p.size else np.nan
lum={n:np.array([L(n,i) for i in range(N)]) for n in names}
# CSV
with open(os.path.join(O,'tracks.csv'),'w',newline='') as fh:
    w=csv.writer(fh); hdr=['frame','time_s']
    for n in names: hdr+= [f'{n}_x',f'{n}_y',f'{n}_src',f'{n}_lum']
    w.writerow(hdr)
    for i in range(N):
        row=[f0+i,round((f0+i)/fps,4)]
        for n in names:
            r=R[n]; row+=['' if np.isnan(r['x'][i]) else round(float(r['x'][i]),2),'' if np.isnan(r['y'][i]) else round(float(r['y'][i]),2),r['src'][i],'' if np.isnan(lum[n][i]) else round(lum[n][i],1)]
        w.writerow(row)
kind=S['kind']; M={'segment':seg,'video':S['vid'],'fps':round(fps,3),'frame_range':[f0,f0+N-1],'n_frames':N,'resolution':[F[0].shape[1],F[0].shape[0]],'px_to_720p':round(k720,4),'roles':{n:R[n]['role'] for n in names}}
basept=cfg.get('base')  # reference point name to subtract (book motion)
def rel(n):
    x=R[n]['x'].copy(); y=R[n]['y'].copy()
    if basept and n!=basept: x=x-R[basept]['x']; y=y-R[basept]['y']
    return x,y
def crossings(s,th):
    ok=np.where(~np.isnan(s)&(s>=th))[0]; return int(ok[0]) if len(ok) else None
fig,ax=plt.subplots(2,1,figsize=(11,7),sharex=True)
fr=np.arange(f0,f0+N)
if kind in('a','c'):
    pieces=cfg.get('pieces',[n for n in names if n not in (cfg.get('page',[]) + [basept])])
    prog={}
    # page progress
    pg=cfg.get('page',[])
    if len(pg)==2:
        d=np.hypot(R[pg[0]]['x']-R[pg[1]]['x'],R[pg[0]]['y']-R[pg[1]]['y'])
    elif len(pg)==1:
        x,y=rel(pg[0]); d=np.hypot(x,y)
    else: d=None
    if d is not None:
        dfin=np.nanmedian(d[-4:]); d0=d[~np.isnan(d)][0]
        pp=(d-d0)/(dfin-d0); prog['PAGE']=pp
        fa=cfg.get('final_angle',180); ang=np.degrees(2*np.arcsin(np.clip(d/dfin*np.sin(np.radians(fa)/2),0,1))) if len(pg)==2 else None
        M['page']={'points':pg,'dist_start_px':round(float(d0),1),'dist_final_px':round(float(dfin),1),
                   't10_idx':crossings(pp,0.1),'t50_idx':crossings(pp,0.5),'t90_idx':crossings(pp,0.9),'t99_idx':crossings(pp,0.99)}
        for kk in ('t10','t50','t90','t99'):
            v=M['page'][kk+'_idx']; M['page'][kk]=None if v is None else f0+v
        M['page']['overshoot_pct']=round(float(np.nanmax(pp)-1)*100,1); M['page']['assumed_final_angle_deg']=cfg.get('final_angle',180)
        if ang is not None:
            M['page']['angle_est_deg_by_frame']=[None if np.isnan(a) else round(float(a),1) for a in ang]
            ax[1].plot(fr,ang,'k-',lw=2,label='spread angle est (deg, right)')
    for n in pieces:
        x,y=rel(n); ok=~np.isnan(x)
        if ok.sum()<3: continue
        i0=np.where(ok)[0][0]; pa=np.array([x[i0],y[i0]]); pb=np.array([np.nanmedian(x[-4:]),np.nanmedian(y[-4:])])
        v=pb-pa; Lp=np.linalg.norm(v)
        s=((x-pa[0])*v[0]+(y-pa[1])*v[1])/(Lp**2) if Lp>0 else x*0
        prog[n]=s
        t90=crossings(s,0.9)
        after=s[t90:] if t90 is not None else np.array([])
        over=float(np.nanmax(after)-1) if after.size else 0
        # residual oscillation around rest after t90 along path, in px
        res=(after-1)*Lp*k720 if after.size else np.array([])
        sig=np.sign(np.round(res,0)); sig=sig[sig!=0]
        wob=int(np.sum(sig[1:]!=sig[:-1])) if sig.size>1 else 0
        within=np.where(np.abs(res)>1.0)[0]
        settle=int(within[-1]+1) if len(within) else 0
        M.setdefault('pieces',{})[n]={'role':R[n]['role'],'first_tracked_frame':f0+int(i0),'path_len_px_720p':round(Lp*k720,1),
            't10':None if crossings(s,0.1) is None else f0+crossings(s,0.1),'t50':None if crossings(s,0.5) is None else f0+crossings(s,0.5),
            't90':None if t90 is None else f0+t90,'overshoot_px_720p':round(over*Lp*k720,2),'overshoot_pct_of_path':round(over*100,1),
            'sign_changes_after_t90(>=1px)':wob,'frames_from_t90_to_settle_within_1px':settle,
            'lum_start':None if np.isnan(lum[n][i0]) else round(float(lum[n][i0]),1),'lum_end':round(float(np.nanmedian(lum[n][-4:])),1)}
        if 'PAGE' in prog and t90 is not None:
            ex=(s-prog['PAGE'])[t90:]
            M['pieces'][n]['excess_over_page_max_pct']=round(float(np.nanmax(ex))*100,1)
            M['pieces'][n]['excess_over_page_max_px_720p']=round(float(np.nanmax(ex))*Lp*k720,1)
            M['pieces'][n]['excess_peak_frame']=f0+t90+int(np.nanargmax(ex))
        if 'page' in M and M['page']['t90_idx'] is not None and t90 is not None:
            M['pieces'][n]['lag_t90_vs_page_frames']=t90-M['page']['t90_idx']
            M['pieces'][n]['lag_t50_vs_page_frames']=(crossings(s,0.5)-M['page']['t50_idx']) if crossings(s,0.5) is not None and M['page']['t50_idx'] is not None else None
    for n,s in prog.items(): ax[1].plot(fr,s*100 if n!='PAGE' else s*100,'--' if n=='PAGE' else '-',lw=2.5 if n=='PAGE' else 1.4,label=f'{n} progress %')
    ax[1].set_ylabel('progress % / angle deg'); ax[1].axhline(100,color='gray',lw=.6); ax[1].axhline(180,color='gray',lw=.4,ls=':')
else:
    # hold: relative motion
    pieces=cfg.get('pieces',[n for n in names if n!=basept])
    bx,by=R[basept]['x'],R[basept]['y']
    def spec(sig):
        sig=sig[~np.isnan(sig)]; 
        if len(sig)<8: return None,None
        t=np.arange(len(sig)); sig=sig-np.polyval(np.polyfit(t,sig,1),t)
        sp=np.abs(np.fft.rfft(sig*np.hanning(len(sig)))); fq=np.fft.rfftfreq(len(sig),1/fps)
        k=np.argmax(sp[1:])+1; return float(fq[k]),float(np.ptp(sig))
    bfx,bax=spec(bx.copy()); bfy,bay=spec(by.copy())
    M['book_motion']={'point':basept,'ptp_x_px_720p':round(float(np.nanmax(bx)-np.nanmin(bx))*k720,2),'ptp_y_px_720p':round(float(np.nanmax(by)-np.nanmin(by))*k720,2),'dom_freq_x_hz':None if bfx is None else round(bfx,2),'dom_freq_y_hz':None if bfy is None else round(bfy,2)}
    relsig={}
    for n in pieces:
        x,y=rel(n); ok=~np.isnan(x)
        if ok.sum()<8: continue
        h=float(np.nanmedian(np.hypot(x,y)))
        fx,ax_=spec(x.copy()); fy,ay_=spec(y.copy())
        # velocity corr with book & lag
        vb=np.gradient(np.nan_to_num(by-np.nanmean(by))); vp=np.gradient(np.nan_to_num(y-np.nanmean(y)))
        best=(0,0)
        for lag in range(-8,9):
            a=vb[max(0,-lag):N-max(0,lag)]; b=vp[max(0,lag):N-max(0,-lag)]
            if a.std()>0 and b.std()>0:
                c=np.corrcoef(a,b)[0,1]
                if abs(c)>abs(best[1]): best=(lag,c)
        relsig[n]=y-np.nanmean(y)
        M.setdefault('pieces',{})[n]={'role':R[n]['role'],'dist_to_base_px_720p':round(h*k720,1),
            'rel_ptp_x_px_720p':round(float(np.nanmax(x)-np.nanmin(x))*k720,2),'rel_ptp_y_px_720p':round(float(np.nanmax(y)-np.nanmin(y))*k720,2),
            'rel_ptp_pct_of_dist':round(100*max(np.nanmax(x)-np.nanmin(x),np.nanmax(y)-np.nanmin(y))/h,2) if h>0 else None,
            'rel_detrended_ptp_y_px_720p':None if ay_ is None else round(ay_*k720,2),'rel_dom_freq_y_hz':None if fy is None else round(fy,2),
            'vel_y_corr_with_book':round(float(best[1]),2),'lag_frames_vs_book':int(best[0]),
            'lum_min':round(float(np.nanmin(lum[n])),1),'lum_max':round(float(np.nanmax(lum[n])),1)}
    ks=list(relsig)
    M['pairwise_rel_y_corr']={f'{a}|{b}':round(float(np.corrcoef(np.nan_to_num(relsig[a]),np.nan_to_num(relsig[b]))[0,1]),2) for ii,a in enumerate(ks) for b in ks[ii+1:]}
    for n in ks: ax[1].plot(fr,relsig[n]*k720,label=f'{n} rel. y (720p px)')
    ax[1].plot(fr,(by-np.nanmean(by))*k720,'k--',lw=2,label=f'book ({basept}) y')
    ax[1].set_ylabel('y deviation, 720p px')
# ROI motion energy (timing of pieces that are hard to point-track, e.g. white-on-white flaps)
for rn,(x0,y0,x1,y1) in cfg.get('rois',{}).items():
    e=np.array([0.0]+[float(np.abs(G[i][y0:y1,x0:x1].astype(np.int16)-G[i-1][y0:y1,x0:x1]).mean()) for i in range(1,N)])
    pk=e.max(); act=np.where(e>0.25*pk)[0]
    M.setdefault('roi_motion',{})[rn]={'box':[x0,y0,x1,y1],'peak_frame':f0+int(e.argmax()),'start_frame(>25%peak)':f0+int(act[0]),'end_frame(>25%peak)':f0+int(act[-1]),'active_frames':int(act[-1]-act[0]+1),'peak_mean_absdiff':round(pk,2)}
    ax[1].plot(fr,e/pk*100,':',lw=2,label=f'ROI {rn} motion (% of peak)')
# bend groups
for g in cfg.get('bend',[]):
    a,m,b=g; bb=[]
    for i in range(N):
        A=np.array([R[a]['x'][i],R[a]['y'][i]]); Mm=np.array([R[m]['x'][i],R[m]['y'][i]]); B=np.array([R[b]['x'][i],R[b]['y'][i]])
        if np.isnan(A).any() or np.isnan(Mm).any() or np.isnan(B).any(): bb.append(np.nan); continue
        v=B-A; Ln=np.linalg.norm(v); dev=abs(np.cross(v,Mm-A))/Ln if Ln>0 else np.nan
        bb.append(dev/Ln*100)
    bb=np.array(bb); M.setdefault('bend',{})['|'.join(g)]={'max_mid_offset_pct_of_len':round(float(np.nanmax(bb)),2),'final_pct':round(float(np.nanmedian(bb[-4:])),2),'start_pct':round(float(bb[~np.isnan(bb)][0]),2)}
# top plot: tip y (screen, up = up) 
for n in names:
    ax[0].plot(fr,-R[n]['y']*k720,label=n)
ax[0].set_ylabel('-y (720p px, up = up)'); ax[0].legend(fontsize=7,ncol=4); ax[1].legend(fontsize=7,ncol=3)
ax[1].set_xlabel(f'frame ({fps:.3f} fps)'); ax[0].set_title(f'{seg}  [{S["vid"]}]  frames {f0}-{f0+N-1}')
ax[0].grid(alpha=.3); ax[1].grid(alpha=.3); fig.tight_layout()
ok,b=cv2.imencode('.png',cv2.cvtColor(np.asarray(fig.canvas.buffer_rgba() if fig.canvas.draw() is None else 0)[...,:3],cv2.COLOR_RGB2BGR)); b.tofile(os.path.join(O,'plot.png'))
json.dump(M,open(os.path.join(O,'metrics.json'),'w'),indent=1,default=lambda o: int(o) if isinstance(o,np.integer) else float(o))
# contact sheet: all frames, 8 cols, 240px, with tracked points
cols=[(0,0,255),(0,200,0),(255,0,0),(0,200,255),(255,0,255),(255,255,0),(0,128,255),(128,0,255)]
th=[]
for i in range(N):
    im=cv2.resize(F[i],(240,int(240*F[i].shape[0]/F[i].shape[1])),interpolation=cv2.INTER_AREA); sc=240/F[i].shape[1]
    for j,n in enumerate(names):
        if not np.isnan(R[n]['x'][i]): cv2.circle(im,(int(R[n]['x'][i]*sc),int(R[n]['y'][i]*sc)),3,cols[j%8],-1)
    cv2.putText(im,str(f0+i),(3,13),0,0.4,(0,255,255),1); th.append(im)
c=10; h,w=th[0].shape[:2]; rows=(N+c-1)//c; sh=np.full((rows*h,c*w,3),20,np.uint8)
for k,t in enumerate(th): sh[(k//c)*h:(k//c+1)*h,(k%c)*w:(k%c+1)*w]=t
ok,b=cv2.imencode('.jpg',sh,[cv2.IMWRITE_JPEG_QUALITY,80]); b.tofile(os.path.join(O,'contact_sheet.jpg'))
print(json.dumps({k:v for k,v in M.items() if k not in('roles',)},default=float)[:3000].replace('"angle_est_deg_by_frame"','"ang"'))
