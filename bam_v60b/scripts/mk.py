import json,sys
base=dict(frames=260,res=160,size=[2.7,1.5,4.0],ts=1.4,beta=1.0,vort=.15,diss=110,turb=.35,tsize=.8,wind=.25,up=.15,seed=3,src=[dict(x=-.45,r=.36,d=1.2,t=1.0,v=.35,sy=.7)])
T={'t1':{},'t2':dict(vort=.5,beta=1.6,up=.05,wind=.35),'t3':dict(vort=.3,beta=2.5,up=0,ts=1.1,wind=.5,turb=.6,tsize=.5)}
for k,v in T.items():
    c={**base,**v,'out':f'E:/밤무대_버스정류장_PC/loop_v57/tmp/{k}'}; json.dump(c,open(f'tmp/{k}.json','w',encoding='utf8'),ensure_ascii=False)
