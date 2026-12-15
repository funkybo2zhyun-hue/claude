"""파스텔 루프 최종본 만들기 (PC용).
사용: python run_final.py [출력폴더] [루프이름 ...]
 - 기본 출력폴더: F:\\연말\\파스텔
 - 루프마다: 2640x960 60fps 2240프레임 무손실 렌더(4개 동시) -> 전 프레임 검사(QC) -> HAP(-chunks 8) -> 렌더 조각 삭제
 - 필요: python3 + numpy, opencv-python, pillow / PATH의 ffmpeg (hap 인코더)
"""
import os, sys, subprocess, glob, time
HERE=os.path.dirname(os.path.abspath(__file__))
LOOPS=['1A_크레파스막대_v05','1C_음표_v04','2_타일_v07','4_조각_v03','6_테이프_v02','7_기호_v03','8_세로획_v02']
out_root=sys.argv[1] if len(sys.argv)>1 else r'F:\연말\파스텔'
todo=sys.argv[2:] or LOOPS
enc=subprocess.run(['ffmpeg','-hide_banner','-encoders'],capture_output=True,text=True).stdout
if ' hap ' not in enc: sys.exit('ffmpeg에 hap 인코더가 없어요')
os.makedirs(out_root,exist_ok=True)
for name in todo:
    d=os.path.join(HERE,name); t0=time.time()
    for p in glob.glob(os.path.join(d,'part_*.mkv')): os.remove(p)
    procs=[subprocess.Popen([sys.executable,os.path.join(d,'render.py'),str(a),str(a+560),'full'],cwd=d) for a in (0,560,1120,1680)]
    if any(p.wait() for p in procs): sys.exit(name+' 렌더 실패')
    parts=sorted(glob.glob(os.path.join(d,'part_*.mkv')))
    lst=os.path.join(d,'parts.txt')
    open(lst,'w',encoding='utf-8').write(''.join("file '%s'\n"%p.replace('\\','/') for p in parts))
    qc=subprocess.run([sys.executable,os.path.join(HERE,'qc.py'),d,d],capture_output=True,text=True).stdout
    mov=os.path.join(out_root,'파스텔_%s_2640x960_60fps_HAP.mov'%name)
    subprocess.run(['ffmpeg','-y','-loglevel','error','-f','concat','-safe','0','-i',lst,'-c:v','hap','-format','hap','-chunks','8','-r','60',mov],check=True)
    n=subprocess.run(['ffprobe','-v','error','-count_frames','-select_streams','v','-show_entries','stream=nb_read_frames','-of','csv=p=0',mov],capture_output=True,text=True).stdout.strip()
    open(os.path.join(out_root,'파스텔_%s_QC.txt'%name),'w',encoding='utf-8').write(qc+'HAP frames %s\n'%n)
    for p in parts: os.remove(p)
    os.remove(lst)
    print(name,'완료 %.0f분'%((time.time()-t0)/60),'HAP 프레임',n); print(qc,flush=True)
