# v60d: slack cables at the far right pole, the painted loop of cable on the pole sways too, top sheets of the paper stacks lift in the wind
TSH=[TopSheet((1042,749),(1086,753),(1036,757),(1078,760),36,(.50,.31,.235),1060,.2,seed=4),
    TopSheet((1148,749),(1201,750),(1137,763),(1190,762),38,(.34,.205,.16),1170,-.5,seed=5),
    TopSheet((992,823),(1046,825),(977,834),(1027,835),30,(.060,.072,.098),1010,.9,seed=4),
    TopSheet((1641,775),(1702,778),(1655,785),(1708,786),40,(.25,.165,.150),1670,-.2,seed=5,tw=-.7),
    TopSheet((1731,881),(1794,881),(1738,889),(1794,889),34,(.42,.22,.165),1760,.5,seed=4,tw=-.8)]
CBK=[Cable((2546,150),(2690,60),150,[(1.,2.6,0),(.86,1.9,7),(1.12,1.6,-6)],2600,.3,th=.30,hi=(.085,.088,.094),skew=.25)]
R60['pcab']=pickle.load(open('tmp/pcab.pkl','rb')) if os.path.exists('tmp/pcab.pkl') else None
PB=piece('pcab',26); pbf=((PB.Y-322)/(574-322)).clamp(0,1); pbw=torch.sin(math.pi*pbf).clamp(min=0)**1.1
def extra(img,t):
    d=16*sw(t,2465,.35,-.3); PB.put(img,pbw*d,pbw*abs(d)*-.04)
    for q in TSH: q.draw(img,t)
    for q in CBK: q.draw(img,t)
