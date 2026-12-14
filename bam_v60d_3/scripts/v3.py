# v3.py main34.py : 3 s change (same measure as qc57) straight from the renderer, every 20th frame, whole picture and per LED face
import sys; M_=sys.argv[1]; sys.argv=['x','none']; exec(open('scripts/'+M_,encoding='utf8').read().replace("if __name__=='__main__':","if False:"))
L_=T((.299,.587,.114))[:,None,None]; th=[]
for t in list(range(0,N,20)): th.append(F.interpolate((frame(t)*255*L_).sum(0)[None,None],size=(160,440),mode='area')[0,0])
n=len(th); C=torch.stack([((th[(i+9)%n]-th[i]).abs()>8).float() for i in range(n)]); f=lambda a:(a.mean((1,2))*100).cpu().numpy()
for k,a in (('whole',C),('left',C[:,:,:187]),('mid',C[:,:,187:253]),('right',C[:,:,253:])): v=f(a); print(k,'mean %.1f min %.1f (frame %d) max %.1f'%(v.mean(),v.min(),v.argmin()*20,v.max()))
v=f(C); print('lowest at',[(int(i)*20,round(float(v[i]),1)) for i in np.argsort(v)[:14]])
