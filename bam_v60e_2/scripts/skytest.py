import cv2,numpy as np,torch,os
H,W=960,2640; I=cv2.imread('tmp/plate/final_2_v61.png').astype(np.float32)/255
lama=torch.jit.load(os.path.expanduser('~/video-tools/lama/big-lama.pt'),map_location='cuda').eval()
def inp(img,m,box):
    x0,y0,x1,y1=box; c=img[y0:y1,x0:x1]; k=(m[y0:y1,x0:x1]>.02).astype(np.float32); h,w=k.shape; ph,pw=(-h)%8,(-w)%8
    c2=np.pad(c,((0,ph),(0,pw),(0,0)),'reflect'); m2=np.pad(k,((0,ph),(0,pw)),'reflect')
    with torch.no_grad(): o=lama(torch.tensor(c2[...,::-1].copy()).permute(2,0,1)[None].cuda(),torch.tensor(m2)[None,None].cuda())
    o=o[0].permute(1,2,0).float().cpu().numpy()[:h,:w,::-1]; a=np.maximum(cv2.GaussianBlur(k,(0,0),.8),k)[...,None]; r=img.copy(); r[y0:y1,x0:x1]=c*(1-a)+o*a; return r
K=cv2.getStructuringElement(2,(19,19)); g=cv2.GaussianBlur(I,(0,0),.7)
bh=cv2.morphologyEx(g,cv2.MORPH_CLOSE,K)-g; th=g-cv2.morphologyEx(g,cv2.MORPH_OPEN,K); m=(bh.max(-1)>.055).astype(np.uint8)
reg=np.zeros((H,W),np.uint8); cv2.fillPoly(reg,[np.array([(934,200),(1060,200),(1040,0),(1285,0),(1285,360),(1180,400),(1140,440),(934,440)])],1)
m=m*reg; m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8)); m=cv2.dilate(m,cv2.getStructuringElement(2,(5,5)))
b=inp(I,m.astype(np.float32),(620,0,1400,520)); cv2.imwrite('tmp/b0.png',(b*255).clip(0,255).astype(np.uint8)); cv2.imwrite('tmp/m0.png',m*255)
