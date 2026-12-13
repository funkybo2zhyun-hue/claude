P=~/video-tools/venv/Scripts/python.exe
$P scripts/runfaces.py main34.py > tmp/faces_out.txt; $P scripts/flycheck.py main34.py tmp/fly.png | tail -5 > tmp/flyout.txt; bash scripts/mkprev.sh BAM_04_CHEOLMUL_LOOP_v60b_HAPQ.mov > tmp/mkprev.txt 2>&1; echo packed
