# Oh Holy Night LED loops — final render package (CONFIRMED 12/5 by 재현)
Picks: 14C = v06 (dust.py strand), 04C/11C/08C/10D = v05 (coloured bokeh). 2640x960, 60fps, N=1952 frames (8 bars @ ~59 BPM, T=32.54 s), frame i rendered at i*T/N.
- Preview: `python s14c.py prev out.mp4` (1320x480 30fps). Lossless chunk: `python rf.py 14c F0 F1 chunk.mkv` (libx264rgb qp0).
- Cloud timing (4-core): full-res s/frame ≈ 14c 6, 04c 4.5, 11c 3.3, 08c 3.9, 10d 2.9; RAM 14c 1.9 GB, others ≤1 GB.
- TODO on resume: write run_pc.py like pastel_final/run_pc.py (branch claude/project-thread-bif2oe): NP chunks per scene → concat → ProRes 422 HQ / HAP Q / H.264 (one GOP, zones q1 at ends) into C:\Users\JAEHYUN\Downloads\연말\OHolyNight; coordinator runs it on PC. Then every-frame QC on the PC.
