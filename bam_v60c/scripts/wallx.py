import sys; sys.argv=['x','none']; exec(open('scripts/main60.py',encoding='utf8').read().replace("if __name__=='__main__':","if False:")); FLY=[]
m=T(pm(poly(*EXTRA['wall right of noraebang']))); W8=T((.299,.587,.114))[:,None,None]
def me(tag):
    a=np.array([((frame(t,False)*W8*255).sum(0)*m).sum().item() for t in range(0,N,32)]); print(tag,'%.1f %%'%(np.ptp(a)/a.mean()*100)); return a
PO0=list(PO); H0=list(HL2); AS0=AS.copy(); AF0=AF.copy(); me('now')
for k in ('neon','jamkkan','street','ball','nogari','golbaengi'):
    PO=[p for p in PO0 if k not in p[0]]; me('no pool '+k); PO=PO0
for k in ('neon','jamkkan'):
    HL2=[h for h in H0 if k not in h[0]]; me('no halo '+k); HL2=H0
for k in ('neon','neonframe','jamkkan','street'):
    if k in names: AS=AS0.copy(); AF=AF0.copy(); i=names.index(k); AS[i]*=.3; AF[i]*=.3; me('still '+k); AS,AF=AS0,AF0
