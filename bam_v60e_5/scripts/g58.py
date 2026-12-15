import json
def s(n,**k): json.dump(k,open(f'tmp/g_{n}.json','w'))
G=dict(b=.010,conf=0.,stir=.004,U=.45,W0=1.3,hold=.03,fade=.9965,erode=.0002,co=.9,Uc=.03,U0=.2)
A=dict(dim=[200,64,224],K=.10,kd=.10,vg=.8,visc=.25,neddy=8)
s('t1',**A,seed=5,xw=26,xp=.03,xe=.05,src=[dict(x=44,r=18,d=1.1,v=.8,thr=.6,puff=1.2,c=15)],g={**G})
s('t2',**{**A,'visc':.6},seed=7,xw=26,xp=.03,xe=.05,src=[dict(x=36,r=9,d=1.2,v=.8,thr=.3,puff=1.3,c=11),dict(x=53,r=9,d=1.2,v=.8,thr=.3,puff=1.3,c=14)],g={**G,'stir':.006})
s('t3',**{**A,'visc':.4},seed=9,xw=26,xp=.03,xe=.05,src=[dict(x=35,r=7,d=1.3,v=.8,thr=.2,puff=1.,c=11),dict(x=45,r=6,d=1.1,v=.8,thr=.2,puff=1.6,c=17),dict(x=55,r=7,d=1.3,v=.8,thr=.2,puff=1.2,c=13)],g={**G,'stir':.009,'conf':.02})
A=dict(dim=[208,64,232],K=.10,kd=.10,vg=.8)
G=dict(b=.012,conf=0.,stir=.004,U=.35,W0=1.5,hold=.03,fade=.9975,erode=.0001,co=1.1,Uc=.03,U0=.45)
s('t4',**A,visc=.25,neddy=8,seed=5,src=[dict(x=70,r=22,d=1.0,v=.9,thr=.45,puff=.6,c=15)],g={**G})
s('t5',**A,visc=.3,neddy=12,seed=12,src=[dict(x=60,r=11,d=1.1,v=.9,thr=.3,puff=.6,c=11),dict(x=82,r=11,d=1.0,v=.9,thr=.3,puff=.8,c=14)],g={**G,'stir':.005})
s('t6',**A,visc=.15,neddy=12,seed=21,src=[dict(x=70,r=24,d=1.0,v=.8,thr=.5,puff=.5,c=13)],g={**G,'stir':.006,'co':1.2,'U':.45})
A=dict(dim=[224,64,232],K=.10,kd=.10,vg=.8)
s('P',**A,visc=.25,neddy=8,seed=5,src=[dict(x=112,r=22,d=1.0,v=.9,thr=.45,puff=.6,c=15)],g={**G})                              # broad body
s('R',**A,visc=.3,neddy=12,seed=12,src=[dict(x=103,r=10,d=1.1,v=.9,thr=.3,puff=.6,c=11),dict(x=122,r=10,d=1.0,v=.9,thr=.3,puff=.8,c=14)],g={**G,'stir':.004})   # folds
s('S',dim=[128,48,136],K=.10,kd=.10,vg=.8,visc=.25,neddy=6,seed=31,src=[dict(x=64,r=14,d=.8,v=.6,thr=.4,puff=.7,c=12)],g={**G,'W0':1.0,'U':.15,'co':.7,'U0':.3,'stir':.003})
