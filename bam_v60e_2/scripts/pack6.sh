# pack6.sh loopdir repo outdir mp4name mov tag tA tB : put one delivery together in the branch folder
set -e; L=$1; R=$2; D=$2/$3; F=$L/$5; S=$(git -C $R rev-parse --git-path info/sparse-checkout); case $S in /*|?:*) ;; *) S=$R/$S;; esac
grep -q "/$3/\*" "$S" || echo "/$3/*" >> "$S"
mkdir -p $D/scripts; cp $L/out/prev.mp4 $D/$4; cp $L/tmp/wA_3s.png $D/3초비교_A.png; cp $L/tmp/wB_3s.png $D/3초비교_B.png; cp $L/tmp/eye_hap.png $D/움직임지도_$6.png; cp $L/tmp/fly.png $D/신문지경로_$6.png
for t in $7 $8; do ffmpeg -nostdin -y -v error -ss $(python -c "print($t/60+.0001)") -i $F -frames:v 1 $D/still_$(printf %04d $t).png; done
cp $L/scripts/*.py $L/scripts/*.sh $D/scripts/; cp $L/tmp/numbers.txt $D/; du -sh $D
