import sys; sys.argv=['x','none']; exec(open('scripts/main.py',encoding='utf8').read().replace("if __name__=='__main__':","if False:"))
W8=T([.299,.587,.114])[:,None,None]; th=[F.interpolate((frame(t)*W8*255).sum(0)[None,None],size=(160,440),mode='area')[0,0] for t in range(0,N,4)]; n=len(th)
D=torch.stack([((th[(i+45)%n]-th[i]).abs()>8).float() for i in range(n)]); v=D.mean((1,2)).cpu().numpy(); i=int(v.argmin()); print('frames under 10%%: %.1f%%'%(100*(v<.1).mean()), [(a*4,round(float(v[a]),4)) for a in np.nonzero(v<.1)[0]][:40])
for nm,(a,b) in dict(big=(0,62),leftsteam=(62,182),mid=(182,258),rightsteam=(258,350),right=(350,440)).items(): c=D[:,:,a:b].sum((1,2))/70400; print(nm,'mean %.4f at-min %.4f'%(c.mean(),c[i]))
