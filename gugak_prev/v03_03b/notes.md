# v03 03-2 달빛강 — 03b: panel seam lines removed (재현 12/9 "좀 별론데 없었으면좋겠어"), 10 s test

- The 3 vertical folding-screen seams (x ≈ 670 / 1332 / 1992) are gone. I dropped the static seam overlay, and also cleaned the seams out of every plate-derived layer (water base, boat-free plate, clean sky, the glint/glade cache rebuilt from the clean base).
- How: the seam's dark core is tracked per row (it wobbles ±3 px). A 13 px band around it is refilled: low frequency = row-wise interpolation between the clean columns either side (glints and strokes continue across), plus the plate's own fine grain from 14 px beside the band. Code: `v03_03_seamfix.py`, used by `v03_03_render_b.py`.
- Silk weave layer unchanged (static top layer). Everything else as v03 (glade, glints, swell 80 px/s, 3 mist layers, boat bob, halo breathing).
- Preview: `v03_03b_test10s_1980x720.mp4` (frames 0-599, H.264 crf 16 intra-refresh, 16.4 MB). Not a final.

## QC (lossless 10 s master, every frame)
- 600 frames; max pixel 236; full-res step mean 0.662, max 0.695 (smooth, same as v03).
- Line detector on all 600 frames (column high-pass of a vertical median, at 3 heights per seam), compared with the same test at 4 places nearby:
  - 670: max 4.75 / mean 2.11 vs nearby max 5.38 / mean 2.49
  - 1332: max 7.98 / mean 2.86 vs nearby max 15.77 / mean 3.69
  - 1992: max 3.40 / mean 1.62 vs nearby max 6.31 / mean 2.41
  → the former seam columns are no stronger than ordinary painting texture: no line, no tone step.
- vis.py: 3 s lag mean 8.1, **29 %** > 8 (gate 15 %).
- 100 % crops `seam670_100.png`, `seam1332_100.png`, `seam1992_100.png`: columns = original plate (with the line), frames 0 / 300 / 599; rows = sky, horizon/mist, water. No line, no smear moving with the water.
- Note: a faint lighter patch in the sky just right of x 670 (y 130-190) is in the original painting (plate 30 vs 27.7 beside it); after the fill it is 2 levels brighter than before (32 vs 28). Not visible as a line.
