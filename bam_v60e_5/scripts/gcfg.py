import json
def s(n,**k): json.dump(k,open(f'tmp/g_{n}.json','w'))
G=dict(b=.012,conf=.06,stir=.003,U=.40,W0=1.5,hold=.03,fade=.9965,erode=.0004,co=.9,Uc=.03)
s('A',xw=30,xp=.035,xe=.06,dim=[184,80,208],seed=5,K=.10,kd=.10,vg=.8,src=[dict(x=45,r=19,d=1.15,v=.8,thr=.75,puff=1.5,c=15)],g={**G,'conf':.08,'stir':.005,'U':.52,'U0':.32})
s('B',dim=[168,64,184],seed=11,K=.10,kd=.10,vg=.8,src=[dict(x=48,r=17,d=1.0,v=.7,c=12,thr=.8,puff=1.5),dict(x=88,r=13,d=.9,v=.7,c=17,thr=.8,puff=1.6)],g={**G,'U':.24,'conf':.075,'stir':.005,'U0':.15,'W0':1.2,'co':.75})
s('C',dim=[104,48,136],seed=23,K=.10,kd=.10,vg=.8,src=[dict(x=40,r=12,d=.6,v=.6)],g={**G,'U':.12,'U0':.1,'W0':1.0,'co':.6})
