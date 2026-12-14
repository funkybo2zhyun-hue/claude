# v60e: much more moving area. tree shadows on the three large still faces, weather cloths, top sheets, bigger paper
exec(open('scripts/leafshade.py',encoding='utf8').read()); exec(open('scripts/tarp.py',encoding='utf8').read()); exec(open('scripts/kit2.py',encoding='utf8').read())
_g=lambda m,s_:cv2.GaussianBlur(m.astype(np.float32),(0,0),s_)
wallR=_g(Q((1832,-6),(2352,-6),(2352,176),(2140,196),(1990,272),(1832,322)),1.); wallR*=1-_g(Q((1660,60),(1800,60),(1800,340),(1660,340)),4)
shut_=_g(Q((396,418),(602,496),(590,850),(372,948)),1.); gr=np.clip((xx-372)/60,0,1); shut_=shut_*(.55+.45*gr)
vy_=np.maximum(yy-660,20.); rU,rV=(xx-1018)/vy_*260,171000/vy_; rd_m=_g(Q((1000,690),(1080,690),(1330,838),(1600,966),(700,966),(880,812)),3)*np.clip((yy-748)/46,0,1)
rV=2000-rV                                        # near = large
LS=[LeafShade((1826,0,2360,326),wallR,(xx,yy),[(2420,-70,158,470),(2330,-110,128,420),(2080,-120,102,330),(2440,90,178,400)],40,5,2150,lit=1.42,dark=.46,amp=1.25),
    LeafShade((366,414,610,952),shut_,(xx,yy),[(420,360,52,420),(640,420,112,460),(330,640,18,330)],30,11,480,lit=1.28,dark=.48,amp=1.2,blur=1.4),
    LeafShade((690,744,1610,960),rd_m,(rU,rV),[(-560,1560,-18,620),(620,1640,-160,640),(-80,1800,-96,640),(760,1180,172,600)],74,23,1100,lit=1.24,dark=.55,amp=1.15,blur=3.0)]
_wp=dict(ties=5,seams=(.5,))
_post=_g(Q((1484,552),(1501,550),(1501,812),(1484,812)),.6)
CLO=[Tarp([(1326,566),(1404,556),(1482,545)],[(1322,672),(1404,664),(1476,650)],41,wx=1400,ph=.2,warm=.7,fold=40,rag=.7,sw_=19,wv=13,wl=120.,sag=5.,dark=(.010,.016,.020),mid=(.040,.052,.052),lit=(.200,.135,.100),tears=((.66,.05,13),),**_wp),
     Tarp([(1506,542),(1580,531),(1652,521)],[(1508,622),(1580,630),(1646,606)],17,wx=1580,ph=-.4,warm=.6,fold=36,rag=.6,sw_=17,wv=12,wl=105.,sag=5.,dark=(.012,.010,.016),mid=(.048,.034,.046),lit=(.190,.105,.092),tears=((.30,.05,10),),**_wp),
     Tarp([(406,404),(505,444),(598,480)],[(400,520),(498,560),(576,580)],29,wx=500,ph=.1,warm=.75,light=-1,fold=46,rag=.7,sw_=22,wv=15,wl=140.,sag=6.,dark=(.0075,.0140,.0150),mid=(.036,.044,.034),lit=(.215,.135,.070),tears=((.38,.05,15),),**_wp)]
TOPS=[TopSheet((1632,642),(1690,640),(1572,643),(1628,645),30,(.30,.22,.16),1620,.3,seed=4)] if os.environ.get('TOPS') else []
def extra(img,t):
    for c in CLO+TOPS: c.draw(img,t)
# shop front: lower panels, the two door leaves. the glass, its frame and the boxes in front keep still
_box=_g(Q((2070,876),(2110,852),(2270,868),(2270,966),(2070,966)),1.2)
panS=np.maximum.reduce([Q((2000,752),(2256,758),(2256,966),(2000,966)),Q((1880,490),(1956,474),(1956,966),(1880,966)),Q((2286,412),(2388,388),(2412,560),(2418,740),(2392,966),(2286,966))]); panS=_g(panS,.8)*(1-_box)
LS.append(LeafShade((1870,384,2424,960),panS,(xx,yy),[(1800,560,24,420),(2500,470,150,380),(1960,1010,-38,420),(2460,900,-164,330)],38,37,2200,lit=1.34,dark=.52,amp=1.25))
# underside of the big awning: the canvas fills and empties, its light side travels slowly along the cloth
_cv=_g(Q((-6,40),(112,120),(246,176),(372,246),(330,236),(214,214),(128,208),(-6,148)),2.5); CVm=T(_cv[:270,:390]); cY,cX=torch.meshgrid(torch.arange(270,device=dev)+0.,torch.arange(390,device=dev)+0.,indexing='ij')
def canvas(img,t):
    a=TAU*((cX+.6*cY)/210.-8*t/N); img[:,:270,:390]*=1+CVm*(.30*torch.sin(a)+.20*sw(t,200,.3,.2))
