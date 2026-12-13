# preview source: smoothed copy in the middle of the loop, untouched frames around the loop point, 200-frame crossover
import sys,subprocess,numpy as np
a,b,o,hold,ramp=sys.argv[1],sys.argv[2],sys.argv[3],int(sys.argv[4]),int(sys.argv[5]); S=1320*480*3//2; N=3808
rd=lambda p:subprocess.Popen(['ffmpeg','-nostdin','-v','error','-i',p,'-f','rawvideo','-pix_fmt','yuv420p','-'],stdout=subprocess.PIPE).stdout
A,B=rd(a),rd(b); w=subprocess.Popen(['ffmpeg','-y','-v','error','-f','rawvideo','-pix_fmt','yuv420p','-color_range','tv','-s','1320x480','-r','60','-i','-','-c:v','libx264','-preset','ultrafast','-qp','0',o],stdin=subprocess.PIPE)
for t in range(N):
    x,y=(np.frombuffer(f.read(S),np.uint8) for f in (A,B)); m=min(1,max(0,(min(t,N-1-t)-hold)/ramp)); m=m*m*(3-2*m)
    w.stdin.write((x if m==0 else y if m==1 else np.round(x*(1-m)+y.astype(np.float32)*m).astype(np.uint8)).tobytes())
w.stdin.close(); w.wait()
