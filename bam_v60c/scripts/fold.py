import sys; sys.argv=['x','none']; exec(open('scripts/main.py',encoding='utf8').read().replace("if __name__=='__main__':","if False:"))
lo=[];hi=[];cm=[]
for t in range(N):
    frame(t); f=lambda s,th:torch.nonzero((s.last>th).any(0)); lo.append(A.cx0+f(A,.01).min().item()); hi.append(B_.cx0+f(B_,.01).max().item()); cm.append(C_.cx0+f(C_,.01).max().item() if f(C_,.01).numel() else 0)
print('all %d frames, steam mask alpha>1%%: right plume left edge min x=%d (fold 1520) | left plume right edge max x=%d (fold 1120) | small far-alley steam max x=%d'%(N,min(lo),max(hi),max(cm)))
