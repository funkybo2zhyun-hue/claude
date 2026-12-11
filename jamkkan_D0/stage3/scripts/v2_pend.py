# bulb pendulums driven by the attach-point acceleration (+ small direct wind lean), 3 loops, keep the 3rd
import numpy as np,json,math,sys
sys.path.insert(0,'scripts')
import v2_motion as M
exec(open('scripts/v2_dyn.py',encoding='utf8').read().split('N=3*T*SUB')[0])   # gust_f, F_at, constants
J=json.load(open('elements.json',encoding='utf8')); BL=J['bulbs']
KAP=float(sys.argv[1]) if len(sys.argv)>1 else 0.6; LEAN=float(sys.argv[2]) if len(sys.argv)>2 else 0.04
G=9.81; n=T*SUB; dt=1.0/(FPS*SUB)
ang=np.zeros((len(BL),T),np.float32); info=[]
for i,b in enumerate(BL):
    k=b['string'] or 'S2'; ax,ay=b['attach']
    xs=np.array([M.disp(k,np.array([float(ax)]),f) for f in range(n)])[:,:,0]   # (n,2) dx,dy px
    acc=(np.roll(xs,-1,0)-2*xs+np.roll(xs,1,0))/dt**2
    s=min(0.012,0.11/(2*max(b['radius_px'],4.0)))          # metres per pixel at this bulb
    Lpx=max(6.0,math.hypot(b['x']-ax,b['y']-ay)); Lm=max(0.05,Lpx*s)
    w=math.sqrt(G/Lm); z=0.06
    th=0.0; om=0.0
    lean=np.array([LEAN*F_at(ax,f*dt) for f in range(n)])
    for it in range(3):
        for f in range(n):
            axm,aym=acc[f]*s; axm=axm+KAP*aym   # oblique view: the string swing (seen mostly as vertical) also pushes the bob sideways
            a=(-G*math.sin(th)-axm*math.cos(th)+aym*math.sin(th))/Lm-2*z*w*om+w*w*lean[f]*math.cos(th)
            om+=a*dt; th+=om*dt
            if it==2 and f%SUB==0: ang[i,f//SUB]=-math.degrees(th)
    info.append((b['id'],round(2*math.pi/w,2),round(float(np.abs(ang[i]).max()),2)))
np.save('stage3/dyn_bulbs.npy',ang)
print(info)
pk=np.abs(ang).max(1); print('peak deg min/median/max',pk.min().round(2),np.median(pk).round(2),pk.max().round(2))
print('f0 vs fT check: |ang[0]-ang_end_next| proxy',float(np.abs(ang[:,0]-ang[:,-1]).max()))
