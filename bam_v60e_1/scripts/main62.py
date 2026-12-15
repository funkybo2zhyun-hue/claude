import sys; sys.path.insert(0,'scripts'); exec(open('scripts/render1b.py',encoding='utf8').read())
exec(open('scripts/light2.py',encoding='utf8').read()); exec(open('scripts/cfg1.py',encoding='utf8').read()); setup_light(); setup_pools(); exec(open("scripts/calm.py",encoding="utf8").read()); setup_calm(); setup_halo()
exec(open('scripts/move1.py',encoding='utf8').read()); exec(open('scripts/kit2.py',encoding='utf8').read()); exec(open('scripts/extra1.py',encoding='utf8').read()); exec(open('scripts/leaf1.py',encoding='utf8').read()); base_t=T(Bl).permute(2,0,1); setup_steam()
def frame(t,steam=True):
    img=base_t.clone(); sky(img,t); glass(img,t); rooms(img,t)
    g=light_field(t)[0]; G0=F.interpolate(g[None],size=(H,W),mode='bilinear',align_corners=False)[0]
    haze(img,t,G0); [q.draw(img,t) for q in LS]; hang(img,t); wires(img,t); awning(img,t); tvp(img,t); extra(img,t); img,G=lit(img,t); halo2(img,t)
    moth2(img,t,(905,575),(56,44),8,.4,12); moth2(img,t,(2170,520),(80,50),6,2.2,14); moth2(img,t,(490,300),(70,80),7,4.0,15)
    if steam:
        for s in ST: s.draw(img,t,G)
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
