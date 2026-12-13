# pack.sh loopdir repo outdir mp4name mov tA tB : put one delivery together in the branch folder
set -e; L=$1; R=$2; D=$2/$3; F=$L/$5; S=$(git -C $R rev-parse --git-path info/sparse-checkout); case $S in /*|?:*) ;; *) S=$R/$S;; esac
grep -q "/$3/\*" "$S" || echo "/$3/*" >> "$S"
mkdir -p $D/scripts; cp $L/out/prev.mp4 $D/$4; cp $L/tmp/wA_3s.png $D/3초비교_A.png; cp $L/tmp/wB_3s.png $D/3초비교_B.png; cp $L/tmp/eye_hap.png $D/움직임지도_v60b.png
for t in $6 $7; do ffmpeg -nostdin -y -v error -ss $(awk "BEGIN{print $t/60+.0001}") -i $F -frames:v 1 $D/still_$(printf %04d $t).png; done
cp $L/scripts/*.py $L/scripts/*.sh $D/scripts/; cp $L/tmp/numbers.txt $D/; du -sh $D
