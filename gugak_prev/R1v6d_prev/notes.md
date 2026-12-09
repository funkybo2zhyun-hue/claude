# R1v6d — R1v6c with the lower cloud sea and mist 25 % slower (재현 12/9 "밑에 안개 조금만 더 천천히")

- Loop is now **120 s (T = 7200 frames, 60 fps)**. The cloud layers keep their lap counts, so all of them are 25 % slower and their depth ratios stay the same.
- Everything else keeps its old speed: plum branch/blossom sway, spray, gust cycles and petal falls were re-counted for 120 s (N per 90 s → round(N × 4/3) per 120 s). The mist banks keep their breathing speed.
- Rock and branch masks unchanged from v6c (solid crevice fill).
- Preview: `R1v6d_prev.mp4` = full 120 s loop + first 10 s again (the loop point is at 2:00 inside the file). 1980x720 H.264 crf 16 intra-refresh, 85 MB.

## Speeds (px/s at 2640 wide), before → now
| layer | v6c (90 s) | v6d (120 s) |
|---|---|---|
| cloud sea far / mid / near (P 1870, 2/3/5 laps) | 41.6 / 62.3 / 103.9 | 31.2 / 46.8 / 77.9 |
| right far cloud layer (P 1309, 2/2/3 laps) | 29.1 / 29.1 / 43.6 | 21.8 / 21.8 / 32.7 |
| mist banks (P 2640, 1/1/1/2/3/4 laps) | 29 / 29 / 29 / 59 / 88 / 117 | 22 / 22 / 22 / 44 / 66 / 88 |

## QC (full resolution, every frame, lossless parts on the Mac)
- Frames 7200 of 7200.
- Step per frame: mean 0.2445, median 0.244, max 0.290 (frame 0→1), p99/median 1.14, no jumps over 1.5× median.
- Loop step 7199→0: 0.290; neighbours 0.266 / 0.253 / 0.290 / 0.252 → ratio 1.09 (a normal step).
- Max pixel 233; no frame over 236.
- loopqc on the preview: in-loop step 0.129 vs neighbours 0.142 (ratio 0.91). qc.py: 0 dark-hole frames.
- vis.py: 3 s lag mean 5.5, **23 %** > 8 (gate 15 %); 1 s lag 7 %.
- 100 % crops at frames 0, 1800, 3600, 5400, 7199: rock crevice (x 2400-2640, y 800-960) stays painted rock, no cloud showing through; right side (x 1850-2640, y 450-800) clouds move behind rocks and branches with clean edges.
