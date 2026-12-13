import sys; sys.path.insert(0,'scripts'); exec(open('scripts/render1b.py',encoding='utf8').read())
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
