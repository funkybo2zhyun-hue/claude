import sys; sys.argv=['x','none']; exec(open('scripts/main.py',encoding='utf8').read().replace("if __name__=='__main__':","if False:"))
W8=T([.299,.587,.114])[:,None,None]
for sh in range(0,1904,136):
    B_.sh=sh; th=[]
    for t in range(0,N,20): th.append(F.interpolate((frame(t)*W8*255).sum(0)[None,None],size=(160,440),mode='area')[0,0])
    n=len(th); r=[((th[(i+9)%n]-th[i]).abs()>8).float().mean().item() for i in range(n)]; print(sh,'mean %.3f min %.3f'%(np.mean(r),min(r)),'low',sorted(zip(np.round(r,3),range(0,N,20)))[:2],flush=True)
