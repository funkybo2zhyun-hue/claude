import sys; sys.path.insert(0,'scripts'); exec(open('scripts/render.py',encoding='utf8').read())
sfx=os.environ.get('SFX','')
lanm=np.clip(cv2.GaussianBlur(np.max([pm(LAN[k][0]) for k in LAN],0),(0,0),16)*1.25,0,1)   # lanterns hang partly in front of the plume
A=Steam('tmp/A_p.npy',1831,961,3.6,3.8,0,.78,gam=1.3,lum=1.28,lean=lambda h:30*h,occ=1-(1-potm)*(1-.45*lanm),dens=lambda h:1+2.6*h,fade=lambda X,Y:np.clip((Y-418)/70,0,1),er=(428,575,3.6),lim=(1560,1596),tint=(1.10,.93,.84))
_h=(961-torch.arange(A.cy0,A.cy1,device=dev)[:,None])/748.
A.brk=((_h/.05).clamp(0,1)*(1-((_h-.55)/.3).clamp(0,1)*.75),9.,.72)
B_=Steam('tmp/B_p.npy',800,1012,3.9,2.5,896,.66,gam=1.3,lum=1.5,dens=lambda h:.4+2.9*h,fade=lambda X,Y:np.clip((Y-400)/90,0,1),er=(415,540,2.2),tint=(1.18,.80,.90))
C_=Steam('tmp/C_p.npy',1420,905,2.6,2.2,1200,.55,gam=1.25,lum=1.0,occ=stack,tint=(1.15,.80,.88),flip=True)
base_t=T(Bl).permute(2,0,1)
TRI=None
def frame(t,steam=True):
    img=base_t.clone(); clouds(img,t)
    wires(img,t)
    fans(img,t); rooms(img,t)
    for k in LAN: lantern(img,k,t)
    a=PL.P[0]; PL.over(img,a)
    biglan(img,t); paper(img,t)
    G=1+(light_vec(t)[None]@Mt).reshape(1,H//2,W//2); G=F.interpolate(G[None],size=(H,W),mode='bilinear',align_corners=False)[0]
    img=img*G
    dust(img,t,G); moth(img,t,(1010,505),(46,34),7,.4,8); moth(img,t,(2300,478),(52,34),6,2.2,7)
    if steam: C_.draw(img,t,G); A.draw(img,t,G); B_.draw(img,t,G)
    return tol(img.clamp(0,1)).clamp(0,1)
g_=torch.Generator(device=dev); g_.manual_seed(1); DITH=(torch.rand((1,H,W),generator=g_,device=dev)-.5)
def u8(x): return (x*255+.5+DITH*.6).clamp(0,255).byte().permute(1,2,0).contiguous().cpu().numpy()
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='still':
        import time
        for t in map(int,sys.argv[2:]):
            t0=time.time(); o=u8(frame(t)); print(t,time.time()-t0); cv2.imwrite(f'tmp/f{t:04d}.png',o[...,::-1])
    else:
        a,b,out=int(sys.argv[2]),int(sys.argv[3]),sys.argv[4]
        p=subprocess.Popen(['ffmpeg','-y','-v','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r','60','-i','-']+sys.argv[5:]+[out],stdin=subprocess.PIPE)
        st=[];pv=None;f0=None
        for t in range(a,b):
            o=u8(frame(t%N)); p.stdin.write(o.tobytes())
            h=torch.tensor(o,device=dev).float().permute(2,0,1)
            if pv is None: f0=h
            else:
                d=(h-pv).abs().mean(0); st.append([d.mean().item()]+F.avg_pool2d(d[None],(96,88))[0].flatten().tolist())
            pv=h
            if t%400==0: print(t,flush=True)
        p.stdin.close(); print('done',p.wait())
        d=(f0-pv).abs().mean(0); st.append([d.mean().item()]+F.avg_pool2d(d[None],(96,88))[0].flatten().tolist()); np.save('tmp/steps.npy',np.array(st,np.float32))
