import sys; sys.argv=['x','none']; exec(open('scripts/main1c.py',encoding='utf8').read().replace("if __name__=='__main__':","if False:"))
W8=T([.299,.587,.114])[:,None,None]; th=[F.interpolate((frame(t)*W8*255).sum(0)[None,None],size=(160,440),mode='area')[0,0] for t in range(0,N,4)]; n=len(th)
v=np.array([((th[(i+45)%n]-th[i]).abs()>8).float().mean().item() for i in range(n)]); print('mean %.4f min %.4f @%d'%(v.mean(),v.min(),v.argmin()*4))
h=sum(((th[(i+45)%n]-th[i]).abs()>8).float() for i in range(n)); cv2.imwrite('tmp/heat.png',cv2.resize((h/n*255).cpu().numpy().astype(np.uint8),(1320,480)))
for q,(a,b) in {'L':(0,187),'C':(187,253),'R':(253,440)}.items(): print(q,'%.3f'%np.mean([((th[(i+45)%n]-th[i]).abs()>8).float()[:,a:b].mean().item() for i in range(n)]))
np.save('tmp/v.npy',v); print('worst windows',[(i*4,round(float(v[i]),3)) for i in range(0,n,24)])

exec(open('scripts/faces.py',encoding='utf8').read())
