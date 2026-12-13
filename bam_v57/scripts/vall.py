import sys; sys.argv=['x','none']; exec(open('scripts/main.py',encoding='utf8').read().replace("if __name__=='__main__':","if False:"))
W8=T([.299,.587,.114])[:,None,None]; th=[F.interpolate((frame(t)*W8*255).sum(0)[None,None],size=(160,440),mode='area')[0,0] for t in range(0,N,4)]; n=len(th)
v=np.array([((th[(i+45)%n]-th[i]).abs()>8).float().mean().item() for i in range(n)]); print('mean %.4f min %.4f @%d'%(v.mean(),v.min(),v.argmin()*4))
