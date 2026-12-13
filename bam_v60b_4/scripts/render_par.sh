# render_par.sh main.py final.mov : three parts at once (HAP is intra only, so joining is lossless)
P=~/video-tools/venv/Scripts/python.exe; i=0; pids=()
for r in "0 1270" "1270 2539" "2539 3808"; do $P $1 video $r out/p$i.mov -c:v hap -format hap_q -chunks 8 > tmp/r$i.log 2>&1 & pids+=($!); i=$((i+1)); done
ok=1; for p in ${pids[@]}; do wait $p || ok=0; done; grep -h done tmp/r?.log
[ $ok = 1 ] && printf "file 'p0.mov'\nfile 'p1.mov'\nfile 'p2.mov'\n" > out/l.txt && ffmpeg -nostdin -y -v error -f concat -safe 0 -i out/l.txt -c copy "$2" && [ "$(ffprobe -v error -show_entries stream=nb_frames -of csv=p=0 "$2")" = 3808 ] && rm out/p?.mov && $P scripts/qc57.py "$2" 2640 960 > tmp/qc_hap.txt && cat tmp/qc_hap.txt
