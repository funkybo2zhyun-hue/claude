# 07-1 연꽃연못 — FINAL (재현 OK 12/9: "07-1은 일단 오케이 뽑아놔")

- File: `C:\Users\JAEHYUN\Documents\국악\최종_HAPQ\국악_07-1_연꽃연못_2640x960_60fps_HAPQ.mov`
  - HAP Q, 4 chunks, 2640x960, 60 fps, 5400 frames, 90.000 s, 12,330,535,094 bytes, md5 46b388f0e56fee8c942872f45b25b297
  - Built from the exact v2 setup 재현 saw (99 leaves, `code_pc/v03_07_render.py`), rendered lossless (ffv1, 4 parts), encoded once to HAP Q.
- This folder: `07-1_final_check_loop+10s.mp4` = H.264 check copy decoded from the HAP file: full loop + first 10 s again (loop point at 1:30), 1980x720, 6.8 Mbps, 84.8 MB, 6000 frames. Not for playback on site.

## QC
- Lossless, every frame, full resolution (`fullqc.json`): 5400 frames; step mean 1.158, max 1.541 (p99/median 1.30, no jumps over 1.5x median); loop step 5399→0 = 1.376 vs neighbours 1.388 / 1.405 / 1.400 / 1.374 (ratio 0.99); max pixel 235, no frame over 236.
- HAP: 5400 packets, full decode clean; loopqc wrap 0.538 vs step 0.480 (loop_local 1.00), keyframe ratio max 1.03; PSNR vs lossless 40.60 / 40.62 / 40.62 dB at frames 0 / 2700 / 5399.
- qc.py dark-pixel flags: painted dark water (frame = plate at those spots, min 0 / 8 / 9.7 in both), not holes.
- vis.py on HAP: 3 s lag mean 7.6, 23 % > 8 (gate 15 %).
- Check copy loopqc: in-file loop step 0.364 vs neighbours 0.496 (0.73).
- 100 % crops of the 8 former clump areas at frames 5398 / 5399 / 0 / 1 / 2700 (`crops100_*`): continuous across the loop point, leaves bend separately, stems and fireflies clean.
- Lossless parts deleted after the HAP verified.
