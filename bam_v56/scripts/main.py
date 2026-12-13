import sys; sys.path.insert(0,'scripts'); exec(open('scripts/render.py',encoding='utf8').read())
sfx=os.environ.get('SFX','')
lanm=np.clip(cv2.GaussianBlur(np.max([pm(LAN[k][0]) for k in LAN],0),(0,0),16)*1.25,0,1)   # lanterns hang partly in front of the plume
A=Steam(f'tmp/sA{sfx}_p.npy',1668,962,4.35,1.3,0,.42,occ=1-(1-potm)*(1-.5*lanm),fade=lambda X,Y: .35+.65*np.clip((Y-470)/190,0,1),tint=(1.10,.93,.84))
B_=Steam(f'tmp/sB{sfx}_p.npy',800,1030,5.2,1.0,700,.34,tint=(1.18,.76,.92),bl_=1)
C_=Steam(f'tmp/sC{sfx}_p.npy',1392,905,3.3,.95,1200,.4,occ=stack,tint=(1.15,.80,.88),bl_=1,flip=True)
V_=Steam(f'tmp/sC{sfx}_p.npy',1607,612,1.7,.9,333,.4,tint=(1.1,.86,.84))
base_t=T(Bl).permute(2,0,1)
TRI=None
def frame(t,steam=True):
    img=base_t.clone(); clouds(img,t)
    for k in ('w2','w4','w1','w3','w12','w13','w10','w11','w7','w8','w9','w5','w6'): wire(img,k,t)
    fans(img,t); rooms(img,t)
    for k in LAN: lantern(img,k,t)
    a=PL.P[0]; PL.over(img,a)
    biglan(img,t); paper(img,t)
    G=1+(light_vec(t)[None]@Mt).reshape(1,H//2,W//2); G=F.interpolate(G[None],size=(H,W),mode='bilinear',align_corners=False)[0]
    img=img*G
    dust(img,t,G); moth(img,t,(1010,505),(46,34),7,.4,8); moth(img,t,(2300,478),(52,34),6,2.2,7)
    if steam: C_.draw(img,t,G); V_.draw(img,t,G); A.draw(img,t,G); B_.draw(img,t,G)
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
