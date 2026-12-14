# packmeas.sh "TITLE" final.mov crf : light numbers, newspaper path, preview, numbers.txt
P=~/video-tools/venv/Scripts/python.exe
$P scripts/runfaces.py main62.py > tmp/faces_out.txt; $P scripts/flycheck.py main62.py tmp/fly.png > tmp/flyout.txt; $P scripts/eye.py $2 tmp/eye_hap.png > tmp/eye.txt; bash scripts/mkprev.sh $2 ${3:-15.7} > tmp/mkprev.txt 2>&1; $P scripts/nums.py "$1" tmp/notes.txt; cat tmp/numbers.txt tmp/eye.txt; ls -la out
