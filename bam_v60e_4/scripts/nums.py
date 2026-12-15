# nums.py "title" notes.txt : numbers.txt from the measured files
import sys; r=lambda p:open(p,encoding='utf8').read().strip()
f=r('tmp/faces_out.txt').split('\n'); f=[l for l in f if 'peak-to-peak' in l]
open('tmp/numbers.txt','w',encoding='utf8').write(sys.argv[1]+' - 2640x960, 60 fps, 3808 frames (63.47 s), HAP Q, 8 chunks\n\nFINAL HAP, every decoded frame\n'+r('tmp/qc_hap.txt')+'\n\nPREVIEW (1320x480), every decoded frame\n'+r('tmp/qc_prev.txt')+'\n\nNEWSPAPER PATH (real outline, every 3rd frame)\n'+r('tmp/flyout.txt').split('\n')[-1]+'\n\nSIGN PANEL vs THE LIGHT IT THROWS (light only)\n'+'\n'.join(f)+'\n\n'+r(sys.argv[2])+'\n')
