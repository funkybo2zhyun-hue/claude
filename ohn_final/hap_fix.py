# hap_fix.py OUTDIR : check why the HAP Q finals look blue/lifted and re-encode HAP from the lossless masters.
# 1) for each scene decode frame 0/976 of the ProRes and the HAPQ with this PC's ffmpeg, compare per-channel means -> _QC\hap_check.txt
# 2) encode plain HAP (DXT1, no YCoCg) and a fresh HAP Q from master_<sc>.mkv (or the ProRes if the master is gone) as *_HAP_v2.mov / *_HAPQ_v2.mov
# 3) check the new files the same way. CPU only.
import os,sys,subprocess,numpy as np
out=sys.argv[1]; FF=os.environ.get('FFMPEG','ffmpeg'); here=os.path.dirname(os.path.abspath(__file__)); os.chdir(here)
W,H=2640,960; rep=open(os.path.join(out,'_QC','hap_check.txt'),'a',encoding='utf-8')
def say(s): print(s,flush=True); rep.write(s+'\n'); rep.flush()
say(subprocess.run([FF,'-version'],capture_output=True,text=True).stdout.splitlines()[0])
def fr(f,i):
    b=subprocess.run([FF,'-v','error','-threads','2','-i',f,'-vf',f'select=eq(n\\,{i})','-frames:v','1','-f','rawvideo','-pix_fmt','rgb24','-'],capture_output=True).stdout
    return np.frombuffer(b,np.uint8).reshape(H,W,3).astype(np.float32)
def cmp(tag,a,b):
    for i in (0,976):
        A,B=fr(a,i),fr(b,i)
        say(f'{tag} f{i} ref RGB {A.reshape(-1,3).mean(0).round(1)} test RGB {B.reshape(-1,3).mean(0).round(1)} mad {np.abs(A-B).mean():.2f} dark-px(ref<20) test mean {B[A.max(2)<20].mean(0).round(1)}')
for sc in ['14C','04C','11C','08C','10D']:
    N=os.path.join(out,f'OHN_{sc}_2640x960_60fps'); pr=N+'_ProRes422HQ.mov'
    if not os.path.exists(pr): pr=f'master_{sc.lower()}.mkv'  # ProRes not kept in OUTDIR: compare to the lossless master
    say(f'--- {sc} probe '+subprocess.run(['ffprobe','-v','error','-show_entries','stream=codec_tag_string,pix_fmt,color_range,color_space,color_transfer,color_primaries','-of','csv=p=0',N+'_HAPQ.mov'],capture_output=True,text=True).stdout.strip())
    say(f'{sc} ref = {pr}'); cmp(sc+' old HAPQ',pr,N+'_HAPQ.mov')
    src=f'master_{sc.lower()}.mkv'
    if not os.path.exists(src): src=pr
    for fmt,suf in (('hap','_HAP_v2.mov'),('hap_q','_HAPQ_v2.mov')):
        subprocess.check_call([FF,'-y','-loglevel','error','-threads','4','-i',src,'-vf','format=rgba','-c:v','hap','-format',fmt,'-chunks','4',
                               '-color_range','pc','-colorspace','rgb','-color_primaries','bt709','-color_trc','iec61966-2-1','-movflags','+write_colr',N+suf])
        cmp(sc+' new '+fmt,pr,N+suf)
say('done')
