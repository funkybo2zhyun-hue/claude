# v02 wind dynamics: calm base sway (35% of v01 sines) + 3 gust pressure waves travelling L->R at 700 px/s.
# strings: damped modal oscillators driven by the gust; bulbs: 2nd-order pendulums driven by attach acceleration.
# simulated 3 loops with dt=1/240 s, 3rd loop kept (periodic steady state). Output tables per frame.
import numpy as np,json,math
T=2185; FPS=60; SUB=4; dt=1.0/(FPS*SUB); BEAT=T/64; BAR=4*BEAT
J=json.load(open('elements.json',encoding='utf8')); BL=J['bulbs']
V01={'S1':dict(a1=14.0,k1=4,a1b=3.0,k1b=7,a2=4.0,k2=8,br=2.0,kb=2,ph1=0.3,ph1b=1.9,ph2=4.1,phb=0.7,hx=0.10,span=(48,2590)),
     'S2':dict(a1=22.0,k1=3,a1b=4.5,k1b=5,a2=6.0,k2=7,br=4.0,kb=2,ph1=2.2,ph1b=5.0,ph2=0.9,phb=3.3,hx=0.12,span=(56,1905)),
     'S2b':dict(a1=9.0,k1=4,a1b=2.0,k1b=9,a2=2.5,k2=8,br=2.0,kb=2,ph1=0.4,ph1b=3.1,ph2=5.2,phb=1.2,hx=0.10,span=(1905,2590)),
     'S3':dict(a1=10.0,k1=5,a1b=2.0,k1b=8,a2=3.0,k2=9,br=3.0,kb=3,ph1=4.6,ph1b=2.7,ph2=2.5,phb=5.4,hx=0.10,span=(555,1906))}
CALM=0.35
# string modes: own periods (longer string = slower), damping settles in 2-3 cycles
MODE={'S1':dict(P=2.7,z=0.14,g=1.2),'S2':dict(P=2.3,z=0.14,g=1.2),'S2b':dict(P=1.35,z=0.16,g=1.2),'S3':dict(P=1.75,z=0.15,g=1.2)}
GUSTS=[dict(bar=1.0,s=0.62,rise=1.1,hold=0.5,fall=1.9),   # bar 2, medium
       dict(bar=6.25,s=0.36,rise=0.9,hold=0.3,fall=1.5),  # bar 7, small
       dict(bar=10.0,s=1.0,rise=1.3,hold=0.8,fall=2.4)]   # bar 11, strong
VW=700.0
def gust_f(tsec):
    """sum of gust pressure at the frame origin (x=0) for time tsec (periodic)"""
    tot=0.0; tsec=tsec%(T/FPS)
    for g in GUSTS:
        t0=g['bar']*BAR/FPS
        for sh in (-1,0,1):
            u=tsec-t0-sh*T/FPS
            if u<0: continue
            if u<g['rise']: v=0.5-0.5*math.cos(math.pi*u/g['rise'])
            elif u<g['rise']+g['hold']: v=1.0
            elif u<g['rise']+g['hold']+g['fall']: v=0.5+0.5*math.cos(math.pi*(u-g['rise']-g['hold'])/g['fall'])
            else: v=0.0
            tot+=g['s']*v
    return tot
def F_at(x,tsec): return gust_f(tsec-x/VW)
def calm(k,tframe):
    p=V01[k]; tt=2*math.pi*tframe/T
    m1=p['a1']*math.sin(tt*p['k1']+p['ph1'])+p['a1b']*math.sin(tt*p['k1b']+p['ph1b'])
    m2=p['a2']*math.sin(tt*p['k2']+p['ph2']); br=p['br']*math.sin(tt*p['kb']+p['phb'])
    return CALM*(m1+br),CALM*m2
N=3*T*SUB
qs={k:np.zeros((T*SUB,4)) for k in V01}   # per frame: m1, m2 (gust parts), plus calm m1,m2
state={k:[0.0,0.0,0.0,0.0] for k in V01}  # q1,v1,q2,v2
for n in range(N):
    tsec=n*dt; tf=n/SUB
    for k,p in V01.items():
        xa,xb=p['span']; xm=(xa+xb)/2; L=xb-xa; md=MODE[k]
        w1=2*math.pi/md['P']; w2=2*w1; z=md['z']
        f1=md['g']*p['a1']*F_at(xm,tsec)
        f2=0.45*p['a1']*(F_at(xa+0.25*L,tsec)-F_at(xa+0.75*L,tsec))
        q1,v1,q2,v2=state[k]
        a1=w1*w1*(f1-q1)-2*z*w1*v1; a2=w2*w2*(f2-q2)-2*(z+0.04)*w2*v2
        v1+=a1*dt; q1+=v1*dt; v2+=a2*dt; q2+=v2*dt
        state[k]=[q1,v1,q2,v2]
    if n>=2*T*SUB:
        f=n-2*T*SUB
        for k in V01:
            c1,c2=calm(k,f/SUB); qs[k][f]=[state[k][0],state[k][2],c1,c2]
np.savez('stage3/dyn_strings.npz',**qs)
print({k:(round(float((v[:,0]+v[:,2]).min()),1),round(float((v[:,0]+v[:,2]).max()),1)) for k,v in qs.items()})
