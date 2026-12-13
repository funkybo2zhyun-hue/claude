import sys; sys.argv=['x','none']; exec(open('scripts/main.py',encoding='utf8').read().replace("if __name__=='__main__':","if False:"))
W8=T([.299,.587,.114])[:,None,None]; ts=list(range(0,N,12))
sm=lambda t:F.interpolate((frame(t)*W8*255).sum(0)[None,None],size=(160,440),mode='area')[0,0]
# left half only depends on B, right half on A/C: score halves separately, then combine
B_.sh=0; full=[sm(t) for t in range(0,N,4)]; n=len(full); D=torch.stack([((full[(i+45)%n]-full[i]).abs()>8)[:,200:].sum() for i in range(n)]).float().cpu().numpy()
A.draw=lambda *a:None; C_.draw=lambda *a:None; best=[]
for sh in range(0,1904,56):
    B_.sh=sh; th=[sm(t) for t in range(0,N,12)]; m=len(th); L_=np.array([ ((th[(i+15)%m]-th[i]).abs()>8)[:,:200].sum().item() for i in range(m)]); r=(L_+D[::3][:m])/70400; best.append((r.min(),sh,r.mean()))
for b in sorted(best)[::-1][:6]: print('min %.4f sh %d mean %.4f'%b)
