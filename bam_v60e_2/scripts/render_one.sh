# render_one.sh main.py final.mov : one pass straight into the final file (no second copy on disk)
P=~/video-tools/venv/Scripts/python.exe
$P $1 video 0 3808 "$2" -c:v hap -format hap_q -chunks 8 > tmp/r.log 2>&1; tail -1 tmp/r.log
[ "$(ffprobe -v error -show_entries stream=nb_frames -of csv=p=0 "$2")" = 3808 ] && $P scripts/qc57.py "$2" 2640 960 | tee tmp/qc_hap.txt
