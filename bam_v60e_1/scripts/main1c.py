import sys; sys.path.insert(0,'scripts'); exec(open('scripts/render1b.py',encoding='utf8').read())
exec(open('scripts/light2.py',encoding='utf8').read()); exec(open('scripts/cfg1.py',encoding='utf8').read()); setup_light(); setup_pools(); exec(open("scripts/calm.py",encoding="utf8").read()); setup_calm(); setup_halo()
def frame(t,moths=True):
    img=base_t.clone(); sky(img,t); glass(img,t); rooms(img,t)
    g=light_field(t)[0]; G0=F.interpolate(g[None],size=(H,W),mode='bilinear',align_corners=False)[0]
    haze(img,t,G0); wires(img,t); awning(img,t); tvp(img,t); img,G=lit(img,t); halo2(img,t)
    if moths: moth(img,t,(905,560),(34,46),7,.4,8); moth(img,t,(2168,520),(60,60),6,2.2,9); moth(img,t,(470,300),(46,90),5,4.0,14,blur=1.8,op=.55)
    return tol(img.clamp(0,1)).clamp(0,1)
if __name__=='__main__':
    if sys.argv[1]=='still':
        for t in map(int,sys.argv[2:]): cv2.imwrite(f'tmp/f{t:04d}.png',u8(frame(t%N))[...,::-1])
    elif sys.argv[1]=='video':
        a,b,out=int(sys.argv[2]),int(sys.argv[3]),sys.argv[4]
        p=subprocess.Popen(['ffmpeg','-y','-v','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r','60','-i','-']+sys.argv[5:]+[out],stdin=subprocess.PIPE)
        for t in range(a,b):
            p.stdin.write(u8(frame(t%N)).tobytes())
            if t%400==0: print(t,flush=True)
        p.stdin.close(); print('done',p.wait())
