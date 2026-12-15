import sys; sys.path.insert(0,'scripts'); r_=open('scripts/render5.py',encoding='utf8').read()
r_=r_.replace("    g=G[:,SH.y0:SH.y1,SH.x0:SH.x1]; SH.over(","    if 'SH_MOV' in globals(): return\n    g=G[:,SH.y0:SH.y1,SH.x0:SH.x1]; SH.over("); exec(r_)
exec(open('scripts/light2.py',encoding='utf8').read()); exec(open('scripts/cfg5.py',encoding='utf8').read()); setup_light(); setup_pools(); setup_halo()
m_=open('scripts/main5b.py',encoding='utf8').read(); lanm=np.clip(cv2.GaussianBlur(np.max([bulb_mask(b) for b in BLB],0),(0,0),16)*1.25,0,1)
exec(open('scripts/paint.py',encoding='utf8').read()); C_=Steam('tmp/C_p.npy',1420,905,2.6,1.6,1200,.55,gam=1.25,lum=.85,occ=stack,tint=(1.15,.80,.88),flip=True)
exec(open('scripts/move5.py',encoding='utf8').read()); exec(open('scripts/tarp.py',encoding='utf8').read()); exec(open('scripts/scene5c.py',encoding='utf8').read()); exec(open('scripts/leaf5.py',encoding='utf8').read()); base_t=T(Bl).permute(2,0,1)
OFF=set(os.environ.get('OFF','').split(','))
def frame(t,steam=True):
    img=base_t.clone(); clouds(img,t); [q.draw(img,t) for q in LS]; swags(img,t); wires(img,t); fans(img,t); rooms(img,t); hang_back(img,t); paper(img,t); [q.draw(img,t) for q in TP]
    img,G=lit(img,t); halo2(img,t); string(img,t,G); lamp(img,4,t,G)
    dust(img,t,G); moth2(img,t,(1010,515),(64,38),8,.4,13); moth2(img,t,(2330,480),(80,36),6,2.2,14); moth2(img,t,(740,735),(58,34),7,4.,12)
    if steam: C_.draw(img,t,G); A.draw(img,t,G); A2.draw(img,t,G); B_.draw(img,t,G)
    for f in FLY: f.draw(img,t)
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
