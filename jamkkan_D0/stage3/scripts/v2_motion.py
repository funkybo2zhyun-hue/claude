# shared v02 string displacement from the simulated tables (sub-step resolution SUB per frame)
import numpy as np
T=2185; SUB=4
D=dict(np.load('stage3/dyn_strings.npz'))
SPAN={'S1':(48,2590),'S2':(56,1905),'S2b':(1905,2590),'S3':(555,1906)}
HX={'S1':0.10,'S2':0.12,'S2b':0.10,'S3':0.10}
def _q(k,fs):
    q=D[k][int(round(fs))%(T*SUB)]; return q[0]+q[2],q[1]+q[3]
def disp1(k,x,fs):
    xa,xb=SPAN[k]; s=np.clip((np.asarray(x,float)-xa)/(xb-xa),0,1)
    m1,m2=_q(k,fs)
    dy=m1*np.sin(np.pi*s)+m2*np.sin(2*np.pi*s)
    return HX[k]*dy,dy
def disp(k,x,fs):
    x=np.asarray(x,float)
    if k=='S2':
        a=disp1('S2',x,fs); b=disp1('S2b',x,fs); m=x<1905
        return np.where(m,a[0],b[0]),np.where(m,a[1],b[1])
    if k=='S3':
        c=np.clip((1000-x)/300,0,1)*0.4+0.6
        c=np.where(x<1905,c*np.clip((1905-x)/250,0,1),0)
        a=disp1('S2',x,fs); o=disp1('S3',x,fs)
        return a[0]*c+o[0],a[1]*c+o[1]
    return disp1(k,x,fs)
