# measured swing in px at 2640: lantern bottom tip, wire mid-span, big lantern bottom  (analytic, whole loop)
import sys; sys.argv=['x','none']; exec(open('scripts/main.py',encoding='utf8').read().replace("if __name__=='__main__':","if False:"))
ts=range(0,N,4)
for k,(p,pv,ry,tl,am) in LAN.items():
    yb=tl[3] if tl else p[:,1].max(); R=yb-pv[1]; a=np.array([lan_th(k,t) for t in ts]); x=np.sin(np.radians(a))*R; print(k,'len %.0f'%R,'swing %.1f px'%(x.max()-x.min()),'deg %.2f..%.2f'%(a.min(),a.max()))
a=np.array([big_th(t) for t in ts]); x=np.sin(np.radians(a))*(960-BIG_PIV[1]); print('big swing %.1f px'%(x.max()-x.min()))
for k,(p,h,am,c) in WIRES.items():
    q,s,ln=wire_path(p); d=np.array([wire_d(k,t) for t in ts]); m=d[:,0]; print(k,'span %.0f'%ln,'mid swing %.1f px'%(m.max()-m.min()))
