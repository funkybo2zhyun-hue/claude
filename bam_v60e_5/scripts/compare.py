# 100% crops, v56 next to v58, same frame
import cv2,numpy as np
from PIL import Image,ImageDraw,ImageFont
rd=lambda p: cv2.imdecode(np.fromfile(p,np.uint8),1)[...,::-1]
a,b=rd('../loop_v57/repo/bam_v56/still_2100.png'),rd('repo/bam_v58/still_2100.png')
bx=(1500,250,2200,960); z=np.full((710+44,1412,3),18,np.uint8)
for i,o in enumerate((a,b)): z[44:,i*712:i*712+700]=o[bx[1]:bx[3],bx[0]:bx[2]]
im=Image.fromarray(z); d=ImageDraw.Draw(im); f=ImageFont.truetype('C:/Windows/Fonts/malgun.ttf',24); d.text((12,6),'v56',font=f,fill=(230,)*3); d.text((724,6),'v58',font=f,fill=(230,)*3); im.save('repo/bam_v58/김_비교_v56_v58.png')
