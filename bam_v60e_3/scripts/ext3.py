# extremes of one mover: python ext3.py wx ph slow -> prints the frames of min / max
import sys,math; N=3808;W=2640;TAU=2*math.pi; exec(open('scripts/sway.py',encoding='utf8').read().split("def sst")[0]); wx,ph,sl=map(float,sys.argv[1:4]); v=[sw(t,wx,sl,ph) for t in range(0,N,4)]; print(v.index(min(v))*4,v.index(max(v))*4)
