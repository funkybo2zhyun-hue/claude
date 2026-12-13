# eyes first: strips of what a viewer sees. 1) two frames 3 s apart, side by side 2) a 24-frame sheet, 1 s apart
import sys,subprocess,numpy as np,cv2
from PIL import Image,ImageDraw,ImageFont
mov,a,out=sys.argv[1],int(sys.argv[2]),sys.argv[3]
def fr(t,w=1320,h=480): r=subprocess.run(['ffmpeg','-v','error','-ss','%.4f'%(t/60),'-i',mov,'-frames:v','1','-vf',f'scale={w}:{h}:flags=lanczos','-f','rawvideo','-pix_fmt','rgb24','-'],stdout=subprocess.PIPE).stdout; return np.frombuffer(r,np.uint8).reshape(h,w,3)
A,B=fr(a),fr(a+180); ft=ImageFont.truetype('C:/Windows/Fonts/malgunbd.ttf',26)
S=Image.new('RGB',(1320,480*2+36*2+4),(14,14,18)); d=ImageDraw.Draw(S)
for i,(x,n) in enumerate(((A,'%.1f초'%(a/60)),(B,'%.1f초 (3초 뒤)'%((a+180)/60)))): S.paste(Image.fromarray(x),(0,36+i*520)); d.text((10,i*520),n,font=ft,fill=(255,255,255))
S.save(out+'_3s.png')
im=[fr(a+60*i,660,240) for i in range(16)]; cv2.imwrite(out+'_sheet.png',np.vstack([np.hstack(im[i:i+2]) for i in range(0,16,2)])[...,::-1])
