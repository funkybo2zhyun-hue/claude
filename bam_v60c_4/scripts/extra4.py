# v60c: slack cables over the big wall at the upper left, an old weather cloth tied along the wall edge, and the side flap of the green awning.
# The four round wall lamps are bolted to their brackets: they and their light stay exactly as in v60b.
_wl=dict(core=(.0040,.0085,.0110),hi=(.048,.062,.066),ink=(.0012,.0022,.0030),shadow=.30)
CAB=[Cable((70,-14),(596,74),118,[(1.,3.6,0),(.90,2.4,8),(1.10,2.1,-7)],330,.2,th=.26,soff=(16,22),skew=.25,**_wl),
     Cable((487,346),(700,207),66,[(1.,2.8,0),(1.20,2.0,9)],590,-.5,th=.32,soff=(11,16),skew=-.3,**_wl)]
exec(open('scripts/tarp.py',encoding='utf8').read())
_pole=cv2.GaussianBlur(Q((181,628),(204,634),(202,652),(24,960),(-6,960),(178,648)),(0,0),.7)
CLO=[Tarp([(756,300),(845,366),(930,430)],[(752,436),(838,492),(918,548)],31,ties=4,wx=840,ph=.3,warm=.75,fold=40,rag=.7,sw_=17,wv=12,wl=130.,sag=6.,dark=(.0120,.0200,.0230),mid=(.052,.062,.056),lit=(.290,.180,.120),seams=(.5,),tears=((.70,.05,14),)),
     Tarp([(-40,571),(80,598),(186,629)],[(-44,706),(50,722),(116,738)],12,ties=4,wx=90,ph=-.3,warm=.55,fold=46,rag=.5,sw_=18,wv=13,wl=150.,sag=4.,dark=(.0030,.0085,.0075),mid=(.0150,.0330,.0200),lit=(.085,.088,.034),seams=(.5,),tears=((.30,.04,10),),occ=_pole)]
def extra(img,t):
    for c in CAB+CLO: c.draw(img,t)
