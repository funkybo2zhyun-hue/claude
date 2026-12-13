# mkprev.sh final.mov : half size lossless -> light grain smoothing -> one long GOP
P=~/video-tools/venv/Scripts/python.exe
ffmpeg -nostdin -y -v error -i "$1" -vf scale=1320:480:flags=area,format=yuv420p -color_range tv -c:v libx264 -preset ultrafast -qp 0 out/half.mp4 && $P scripts/previewsrc.py out/half.mp4 out/src.mp4 15 12 220 > tmp/prev_start.txt && bash scripts/preview5.sh out/src.mp4 out/prev.mp4 ${2:-15.7} 40 190 10 0.29 && rm out/half.mp4 out/src.mp4; ls -la out; cat tmp/prev_start.txt
$P scripts/qc57.py out/prev.mp4 1320 480 | tee tmp/qc_prev.txt; $P scripts/eye.py out/prev.mp4 tmp/eye.png
